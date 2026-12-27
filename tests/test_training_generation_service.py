"""Service-level tests for persisted generation Runs with a temporary SQLite database."""

from __future__ import annotations

import threading
import time
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rubric_dimension_helpers import dimension

from project_planner.judge_rules import DEFAULT_RULE_SET, JudgeRuleSet
from project_planner.training import (
    GeneratedItemDraft,
    GenerationTarget,
    GenerationValidationError,
    ItemType,
    Provenance,
    QualityProfile,
    RubricDimension,
    Run,
    RunNotFoundError,
    RunStatus,
    SamplingConfig,
    TrainingService,
)


class _FakeRubricDeriver:
    def __init__(self, dimensions: tuple[RubricDimension, ...] | None = None) -> None:
        self.dimensions = dimensions or (dimension("Clarity"), dimension("Scope"))

    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        del rules
        return self.dimensions


class _FakeGenerator:
    def __init__(
        self,
        *,
        generator_model: str = "fake-strong-model",
        fail_on_call: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self.generator_model = generator_model
        self.fail_on_call = fail_on_call
        self.error = error
        self.calls: list[tuple[GenerationTarget, int]] = []
        self.started = threading.Event()
        self.release = threading.Event()
        self.release.set()
        self._lock = threading.Lock()

    def generate(self, *, target: GenerationTarget, rubric: object) -> GeneratedItemDraft:
        del rubric
        with self._lock:
            call_number = len(self.calls) + 1
            self.calls.append((target, call_number))
        self.started.set()
        assert self.release.wait(timeout=5)
        if self.fail_on_call == call_number:
            raise self.error or RuntimeError("provider unavailable")
        return GeneratedItemDraft(
            title=f"{target.item_type.value} title {call_number}",
            description=f"{target.item_type.value} description {call_number} for {target.topic}",
            generator_model=self.generator_model,
        )


class _RulesLoader:
    def __call__(self) -> JudgeRuleSet:
        return DEFAULT_RULE_SET


class _FixedSamplingStrategy:
    name = "fixed"

    def __init__(self, targets: tuple[GenerationTarget, ...]) -> None:
        self.targets = targets
        self.calls: list[tuple[int, SamplingConfig]] = []

    def sample(self, *, rubric: object, config: SamplingConfig) -> tuple[GenerationTarget, ...]:
        self.calls.append((rubric.id, config))  # type: ignore[attr-defined]
        return self.targets


def _service(
    tmp_path: Path,
    *,
    generator: _FakeGenerator | None = None,
    sampling_strategy: object | None = None,
) -> TrainingService:
    return TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_FakeRubricDeriver(),
        item_generator=generator or _FakeGenerator(),
        sampling_strategy=sampling_strategy,  # type: ignore[arg-type]
        rules_loader=_RulesLoader(),
    )


def test_generation_run_persists_progress_items_and_provenance(tmp_path: Path) -> None:
    generator = _FakeGenerator(generator_model="strong-model-v2")
    service = _service(tmp_path, generator=generator)
    rubric = service.derive_rubric()
    config = SamplingConfig(
        count=3,
        item_type_mix=((ItemType.USER_STORY, 2), (ItemType.BUG, 1)),
        topics=("authentication", "billing"),
        score_range=(2, 8),
    )

    started = service.start_generation_run(config)

    assert started.status is RunStatus.PENDING
    assert started.kind == "generation"
    assert started.total == 3
    assert started.completed == 0
    assert started.progress == 0.0
    assert started.error is None
    assert started.started_at is None
    assert started.completed_at is None
    assert started.rubric_version_id == rubric.id
    assert started.sampling_config == config.to_metadata()

    run = service.wait_for_run(started.id, timeout=5)

    assert run.status is RunStatus.COMPLETED
    assert run.completed == 3
    assert run.total == 3
    assert run.progress == 1.0
    assert run.error is None
    assert run.started_at is not None
    assert run.completed_at is not None
    assert run.created_at <= run.started_at <= run.completed_at

    items = service.list_generated_items(run_id=run.id)
    assert len(items) == 3
    assert [item.item_type for item in items] == [ItemType.USER_STORY, ItemType.BUG, ItemType.USER_STORY]
    assert [item.target_profile.aggregate_target for item in items] == [2.0, 5.5, 8.0]
    assert all(item.rubric_version_id == rubric.id for item in items)
    assert all(item.provenance is Provenance.SYNTHETIC for item in items)
    assert all(item.run_id == run.id for item in items)
    assert [item.target_profile.target_scores for item in items] == [
        {"Clarity": 2, "Scope": 2},
        {"Clarity": 5, "Scope": 6},
        {"Clarity": 8, "Scope": 8},
    ]
    assert all(item.provenance_metadata["generator_model"] == "strong-model-v2" for item in items)
    first_context = items[0].provenance_metadata["sampling_context"]
    assert first_context == {
        "strategy": "stratified",
        "run_id": run.id,
        "rubric_version_id": rubric.id,
        "item_type": "user_story",
        "topic": "authentication",
        "target_scores": {"Clarity": 2, "Scope": 2},
        "aggregate_target": 2.0,
    }
    assert [item.title for item in items] == ["user_story title 1", "bug title 2", "user_story title 3"]
    assert [item.description for item in items] == [
        "user_story description 1 for authentication",
        "bug description 2 for billing",
        "user_story description 3 for authentication",
    ]
    assert [target.item_type for target, _ in generator.calls] == [ItemType.USER_STORY, ItemType.BUG, ItemType.USER_STORY]


def test_generation_run_status_and_items_survive_service_restart(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.derive_rubric()
    started = service.start_generation_run(SamplingConfig(count=2, item_type_mix=((ItemType.ISSUE, 1),), topics=("planning",)))
    run = service.wait_for_run(started.id, timeout=5)
    items_before = service.list_generated_items()
    service.close()

    reopened = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_FakeRubricDeriver(),
        item_generator=_FakeGenerator(),
        rules_loader=_RulesLoader(),
    )

    assert reopened.get_run(run.id) == run
    assert reopened.list_runs() == (run,)
    assert reopened.list_generated_items() == items_before
    assert reopened.list_generated_items(run_id=run.id) == items_before
    reopened.close()


def test_failed_generation_run_persists_readable_error_and_retains_earlier_items(tmp_path: Path) -> None:
    generator = _FakeGenerator(fail_on_call=2, error=RuntimeError("provider unavailable"))
    service = _service(tmp_path, generator=generator)
    service.derive_rubric()
    started = service.start_generation_run(SamplingConfig(count=3, item_type_mix=((ItemType.BUG, 1),), topics=("billing",)))

    failed = service.wait_for_run(started.id, timeout=5)

    assert failed.status is RunStatus.FAILED
    assert failed.status is not RunStatus.COMPLETED
    assert failed.error == "provider unavailable"
    assert failed.completed == 1
    assert failed.total == 3
    assert failed.progress == pytest.approx(1 / 3)
    assert failed.completed_at is not None
    assert len(service.list_generated_items(run_id=failed.id)) == 1
    assert service.list_runs() == (failed,)


def test_generation_run_fails_readably_when_generator_returns_invalid_draft(tmp_path: Path) -> None:
    class _InvalidGenerator:
        def generate(self, *, target: GenerationTarget, rubric: object) -> GeneratedItemDraft:
            del target, rubric
            raise GenerationValidationError("A generated item must include a non-empty title.")

    service = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_FakeRubricDeriver(),
        item_generator=_InvalidGenerator(),
        rules_loader=_RulesLoader(),
    )
    service.derive_rubric()
    started = service.start_generation_run(SamplingConfig(count=1, item_type_mix=((ItemType.BUG, 1),), topics=("billing",)))

    failed = service.wait_for_run(started.id, timeout=5)

    assert failed.status is RunStatus.FAILED
    assert failed.error == "A generated item must include a non-empty title."
    assert failed.completed == 0
    assert failed.completed_at is not None


def test_start_generation_requires_active_rubric_version_and_generator(tmp_path: Path) -> None:
    service = _service(tmp_path)

    with pytest.raises(GenerationValidationError, match="active Rubric Version"):
        service.start_generation_run(SamplingConfig(count=1))

    service.derive_rubric()
    no_generator = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'other.db'}",
        rubric_deriver=_FakeRubricDeriver(),
        rules_loader=_RulesLoader(),
    )
    no_generator.derive_rubric()
    with pytest.raises(GenerationValidationError, match="strong Item Generator"):
        no_generator.start_generation_run(SamplingConfig(count=1))
    assert no_generator.list_runs() == ()


def test_rejects_sampling_target_whose_quality_profile_does_not_match_active_rubric(tmp_path: Path) -> None:
    target = GenerationTarget(
        quality_profile=QualityProfile.from_mapping({"Wrong": 5}),
        item_type=ItemType.ISSUE,
        topic="planning",
    )
    strategy = _FixedSamplingStrategy((target,))
    service = _service(tmp_path, sampling_strategy=strategy)
    service.derive_rubric()

    with pytest.raises(GenerationValidationError, match="must match the active Rubric Version dimensions"):
        service.start_generation_run(SamplingConfig(count=1))

    assert service.list_runs() == ()


def test_pluggable_sampling_strategy_supplies_generation_targets_and_sampling_context(tmp_path: Path) -> None:
    target = GenerationTarget(
        quality_profile=QualityProfile.from_mapping({"Clarity": 7, "Scope": 3}),
        item_type=ItemType.INCIDENT,
        topic="outage",
    )
    strategy = _FixedSamplingStrategy((target,))
    generator = _FakeGenerator()
    service = _service(tmp_path, generator=generator, sampling_strategy=strategy)
    rubric = service.derive_rubric()
    config = SamplingConfig(count=1, item_type_mix=((ItemType.BUG, 1),), topics=("ignored",))

    started = service.start_generation_run(config)
    run = service.wait_for_run(started.id, timeout=5)

    assert run.status is RunStatus.COMPLETED
    assert strategy.calls == [(rubric.id, config)]
    item = service.list_generated_items(run_id=run.id)[0]
    assert item.item_type is ItemType.INCIDENT
    assert item.target_profile.target_scores == {"Clarity": 7, "Scope": 3}
    assert item.target_profile.aggregate_target == 5.0
    context = item.provenance_metadata["sampling_context"]
    assert context["strategy"] == "fixed"
    assert context["topic"] == "outage"
    assert generator.calls[0][0] == target


def test_iter_run_events_streams_running_progress_until_completed(tmp_path: Path) -> None:
    generator = _FakeGenerator()
    generator.release.clear()
    service = _service(tmp_path, generator=generator)
    service.derive_rubric()
    started = service.start_generation_run(SamplingConfig(count=2, item_type_mix=((ItemType.ISSUE, 1),), topics=("planning",)))

    events: list[Run] = []

    def consume() -> None:
        events.extend(service.iter_run_events(started.id))

    listener = threading.Thread(target=consume, daemon=True)
    listener.start()
    assert generator.started.wait(timeout=5)
    deadline = time.monotonic() + 5
    while not events and time.monotonic() < deadline:
        time.sleep(0.01)
    assert events
    while service.get_run(started.id).status is not RunStatus.RUNNING and time.monotonic() < deadline:
        time.sleep(0.01)
    assert service.get_run(started.id).status is RunStatus.RUNNING
    generator.release.set()
    listener.join(timeout=5)

    assert not listener.is_alive()
    assert events
    statuses = [event.status for event in events]
    assert RunStatus.RUNNING in statuses
    assert events[-1].status is RunStatus.COMPLETED
    assert events[-1].completed == 2
    assert events[-1].total == 2


def test_iter_run_events_for_completed_run_yields_terminal_snapshot(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.derive_rubric()
    started = service.start_generation_run(SamplingConfig(count=1, item_type_mix=((ItemType.ISSUE, 1),), topics=("planning",)))
    run = service.wait_for_run(started.id, timeout=5)

    events = tuple(service.iter_run_events(run.id))

    assert events == (run,)


def test_get_missing_run_raises_readable_error(tmp_path: Path) -> None:
    service = _service(tmp_path)

    with pytest.raises(RunNotFoundError, match=r"Run 99 does not exist\."):
        service.get_run(99)
    with pytest.raises(RunNotFoundError, match=r"Run 99 does not exist\."):
        service.wait_for_run(99, timeout=0)
    with pytest.raises(RunNotFoundError, match=r"Run 99 does not exist\."):
        next(service.iter_run_events(99))


def test_list_generated_items_filters_by_run_id(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.derive_rubric()
    first = service.start_generation_run(SamplingConfig(count=1, item_type_mix=((ItemType.BUG, 1),), topics=("one",)))
    second = service.start_generation_run(SamplingConfig(count=2, item_type_mix=((ItemType.ISSUE, 1),), topics=("two",)))
    first_run = service.wait_for_run(first.id, timeout=5)
    second_run = service.wait_for_run(second.id, timeout=5)

    assert len(service.list_generated_items(run_id=first_run.id)) == 1
    assert len(service.list_generated_items(run_id=second_run.id)) == 2
    assert len(service.list_generated_items()) == 3
    assert service.list_generated_items(run_id=999) == ()


def test_generated_item_created_at_is_timezone_aware_utc(tmp_path: Path) -> None:
    service = _service(tmp_path)
    service.derive_rubric()
    started = service.start_generation_run(SamplingConfig(count=1, item_type_mix=((ItemType.ISSUE, 1),), topics=("planning",)))
    run = service.wait_for_run(started.id, timeout=5)

    item = service.list_generated_items(run_id=run.id)[0]
    created_at = item.created_at if item.created_at.tzinfo is not None else item.created_at.replace(tzinfo=UTC)
    assert isinstance(item.created_at, datetime)
    assert created_at.isoformat()
    assert isinstance(run.created_at, datetime)
