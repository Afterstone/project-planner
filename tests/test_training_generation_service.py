"""Service-level tests for generation Runs with a temporary SQLite database."""

from __future__ import annotations

import itertools
import queue
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import pytest
from rubric_dimension_helpers import dimension

from project_planner.judge_rules import JudgeRuleSet
from project_planner.training import (
    GenerationRequest,
    GenerationTarget,
    GenerationValidationError,
    NoActiveRubricVersionError,
    Provenance,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    Run,
    RunNotFoundError,
    RunStatus,
    SamplingConfig,
    StratifiedSamplingStrategy,
    SyntheticItemContent,
    TrainingService,
)
from project_planner.training.db import ProjectBoardItemRow, TrainingDatabase


class _NoopDeriver:
    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        return (dimension("Clarity"), dimension("Scope"))


class _InstantGenerator:
    model_name = "fake-strong-model"

    def __init__(self, error_at: int | None = None, error: Exception | None = None) -> None:
        self.calls: list[GenerationRequest] = []
        self.error_at = error_at
        self.error = error or RuntimeError("generation failed")
        self._lock = threading.Lock()

    def generate(self, request: GenerationRequest) -> SyntheticItemContent:
        with self._lock:
            index = len(self.calls)
            self.calls.append(request)
        if self.error_at is not None and index == self.error_at:
            raise self.error
        return SyntheticItemContent(
            title=f"{request.target.item_type} #{index + 1} on {request.target.topic}",
            description=f"Description #{index + 1} for {request.target.item_type}.",
        )


class _GatedGenerator(_InstantGenerator):
    def __init__(self, count: int, *, error_at: int | None = None) -> None:
        super().__init__(error_at=error_at)
        self.entered = [threading.Event() for _ in range(count)]
        self.gates = [threading.Event() for _ in range(count)]

    def generate(self, request: GenerationRequest) -> SyntheticItemContent:
        with self._lock:
            index = len(self.calls)
        self.entered[index].set()
        assert self.gates[index].wait(5), f"gate {index} was not released"
        return super().generate(request)


class _BoundedStream:
    """Consume a stream on a daemon thread so an infinite poll fails a test instead of hanging it."""

    def __init__(self, stream: Iterator[Run], *, timeout: float = 2.0) -> None:
        self._timeout = timeout
        self._events: queue.Queue[tuple[str, object]] = queue.Queue()

        def consume() -> None:
            try:
                for snapshot in stream:
                    self._events.put(("snapshot", snapshot))
            except BaseException as exc:  # pragma: no cover - defensive propagation
                self._events.put(("error", exc))
            else:
                self._events.put(("stop", None))

        threading.Thread(target=consume, name="test-run-stream-consumer", daemon=True).start()

    def __iter__(self) -> _BoundedStream:
        return self

    def __next__(self) -> Run:
        try:
            kind, value = self._events.get(timeout=self._timeout)
        except queue.Empty:
            raise AssertionError(f"Generation run stream did not produce a snapshot within {self._timeout}s.") from None
        if kind == "stop":
            raise StopIteration
        if kind == "error":
            assert isinstance(value, BaseException)
            raise value
        assert isinstance(value, Run)
        return value


def _release_all(generator: _GatedGenerator) -> None:
    for gate in generator.gates:
        gate.set()


def _service(
    tmp_path: Path,
    *,
    generator: object | None = None,
    sampling_strategy: object | None = None,
) -> TrainingService:
    return TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_NoopDeriver(),
        generator=generator,  # type: ignore[arg-type]
        sampling_strategy=sampling_strategy,  # type: ignore[arg-type]
    )


def _activate_rubric(service: TrainingService) -> None:
    version = service.create_rubric_version((dimension("Clarity"), dimension("Scope")))
    service.activate_rubric_version(version.id)


def _config(count: int = 2, *, item_types: dict[str, int] | None = None) -> SamplingConfig:
    return SamplingConfig(
        count=count,
        item_types=item_types or {"user_story": 1, "bug": 1},
        topics=("onboarding", "billing"),
        quality_profiles=(
            QualityProfile(targets={"Clarity": 3, "Scope": 4}),
            QualityProfile(targets={"Clarity": 8, "Scope": 9}),
        ),
    )


def test_start_generation_runs_in_background_and_persists_items_with_provenance_and_targets(tmp_path: Path) -> None:
    generator = _InstantGenerator()
    service = _service(tmp_path, generator=generator)
    _activate_rubric(service)
    rubric_version = service.get_active_rubric_version()
    assert rubric_version is not None

    started = service.start_generation(_config(count=4))
    finished = service.wait_for_generation_run(started.id, timeout=5)

    assert finished.status == RunStatus.COMPLETED
    assert finished.kind == "generation"
    assert finished.completed == finished.total == 4
    assert finished.error is None
    assert finished.created_at is not None
    assert finished.started_at is not None
    assert finished.finished_at is not None
    assert finished.started_at >= finished.created_at
    assert finished.finished_at >= finished.started_at
    assert finished.rubric_version_id == rubric_version.id
    assert finished.config["count"] == 4
    assert len(generator.calls) == 4

    items = service.list_project_board_items(run_id=finished.id)
    assert len(items) == 4
    assert [item.target_quality_profile.targets["Clarity"] for item in items] == [3, 8, 3, 8]
    assert [item.target_quality_profile.targets["Scope"] for item in items] == [4, 9, 4, 9]
    assert [item.target_quality_profile.aggregate_target for item in items] == [3.5, 8.5, 3.5, 8.5]
    assert [item.item_type for item in items] == ["user_story", "user_story", "bug", "bug"]
    assert [item.generation_run_id for item in items] == [finished.id] * 4
    assert [item.id for item in items] == sorted(item.id for item in items)
    assert len({item.id for item in items}) == 4
    assert all(isinstance(item.id, int) and item.id > 0 for item in items)
    assert all(isinstance(item.created_at, datetime) for item in items)
    assert all(item.created_at.isoformat() for item in items)
    for index, item in enumerate(items):
        assert item.provenance.value == "synthetic"
        assert item.rubric_version_id == rubric_version.id
        assert item.title.startswith(item.item_type)
        assert item.description.startswith(f"Description #{index + 1}")
        assert item.provenance_metadata["generator_model"] == "fake-strong-model"
        context = item.provenance_metadata["sampling_context"]
        assert context["strategy"] == "stratified"
        assert context["run_id"] == finished.id
        assert context["config"]["count"] == 4
        assert context["target"]["item_type"] == item.item_type
        assert context["target"]["topic"] in {"onboarding", "billing"}
        assert context["target"]["quality_profile"]["targets"] == dict(item.target_quality_profile.targets)
        assert context["target"]["quality_profile"]["aggregate_target"] == item.target_quality_profile.aggregate_target
    assert [item.provenance_metadata["sampling_context"]["target"]["topic"] for item in items] == [
        "onboarding",
        "billing",
        "onboarding",
        "billing",
    ]


def test_generation_persists_raw_item_id_created_at_and_target_aggregate_score(tmp_path: Path) -> None:
    service = _service(tmp_path, generator=_InstantGenerator())
    _activate_rubric(service)
    run = service.start_generation(_config(count=2, item_types={"user_story": 1}))
    finished = service.wait_for_generation_run(run.id, timeout=5)
    items = service.list_project_board_items(run_id=finished.id)

    assert all(isinstance(item.id, int) and item.id > 0 for item in items)
    assert all(isinstance(item.created_at, datetime) and item.created_at.isoformat() for item in items)
    with TrainingDatabase(f"sqlite:///{tmp_path / 'training.db'}", migrate=False) as database, database.session() as session:
        rows = [session.get(ProjectBoardItemRow, item.id) for item in items]
    assert all(row is not None for row in rows)
    stored_aggregates = [row.target_aggregate_score for row in rows if row is not None]
    assert stored_aggregates == pytest.approx([3.5, 8.5])


def test_generation_run_status_and_items_survive_service_reopen(tmp_path: Path) -> None:
    service = _service(tmp_path, generator=_InstantGenerator())
    _activate_rubric(service)
    run = service.start_generation(_config(count=2))
    finished = service.wait_for_generation_run(run.id, timeout=5)
    items_before = service.list_project_board_items()
    service.close()

    reopened = _service(tmp_path, generator=_InstantGenerator())

    assert reopened.get_generation_run(run.id) == finished
    assert reopened.list_generation_runs() == (finished,)
    assert reopened.list_project_board_items() == items_before
    reopened.close()


def test_generation_stream_reports_live_progress_until_completed(tmp_path: Path) -> None:
    generator = _GatedGenerator(count=2)
    service = _service(tmp_path, generator=generator)
    _activate_rubric(service)

    run = service.start_generation(_config(count=2, item_types={"user_story": 1}))
    assert generator.entered[0].wait(5)
    stream = _BoundedStream(service.stream_generation_run(run.id))
    try:
        first = next(stream)
        assert first.status == RunStatus.RUNNING
        assert first.completed == 0
        assert first.total == 2

        generator.gates[0].set()
        assert generator.entered[1].wait(5)
        second = next(stream)
        assert second.status == RunStatus.RUNNING
        assert second.completed == 1
        assert second.total == 2

        generator.gates[1].set()
        rest = list(stream)
    finally:
        _release_all(generator)
    snapshots = [first, second, *rest]
    final = snapshots[-1]
    assert final.status == RunStatus.COMPLETED
    assert final.completed == 2
    assert final.total == 2
    assert final.fraction_complete == 1.0
    assert final.is_terminal is True
    assert [snapshot.completed for snapshot in snapshots] == [0, 1, 2]
    assert all(left != right for left, right in itertools.pairwise(snapshots))


def test_generation_stream_reports_progress_for_each_item_of_a_three_item_run(tmp_path: Path) -> None:
    generator = _GatedGenerator(count=3)
    service = _service(tmp_path, generator=generator)
    _activate_rubric(service)

    run = service.start_generation(_config(count=3, item_types={"user_story": 1}))
    assert generator.entered[0].wait(5)
    stream = _BoundedStream(service.stream_generation_run(run.id))
    snapshots: list[Run] = []
    try:
        snapshots.append(next(stream))
        assert snapshots[-1].status == RunStatus.RUNNING
        assert snapshots[-1].completed == 0
        assert snapshots[-1].total == 3

        generator.gates[0].set()
        assert generator.entered[1].wait(5)
        snapshots.append(next(stream))
        assert snapshots[-1].completed == 1

        generator.gates[1].set()
        assert generator.entered[2].wait(5)
        snapshots.append(next(stream))
        assert snapshots[-1].completed == 2

        generator.gates[2].set()
        snapshots.extend(stream)
    finally:
        _release_all(generator)
    assert [snapshot.completed for snapshot in snapshots[:3]] == [0, 1, 2]
    assert snapshots[-1].status == RunStatus.COMPLETED
    assert snapshots[-1].completed == snapshots[-1].total == 3
    assert all(left != right for left, right in itertools.pairwise(snapshots))


def test_generation_stream_reports_failed_terminal_snapshot_after_progress(tmp_path: Path) -> None:
    generator = _GatedGenerator(count=3, error_at=2)
    service = _service(tmp_path, generator=generator)
    _activate_rubric(service)

    run = service.start_generation(_config(count=3, item_types={"user_story": 1}))
    assert generator.entered[0].wait(5)
    stream = _BoundedStream(service.stream_generation_run(run.id))
    snapshots: list[Run] = []
    try:
        snapshots.append(next(stream))
        assert snapshots[-1].status == RunStatus.RUNNING
        assert snapshots[-1].completed == 0

        generator.gates[0].set()
        assert generator.entered[1].wait(5)
        snapshots.append(next(stream))
        assert snapshots[-1].completed == 1

        generator.gates[1].set()
        assert generator.entered[2].wait(5)
        snapshots.append(next(stream))
        assert snapshots[-1].completed == 2

        generator.gates[2].set()
        snapshots.extend(stream)
    finally:
        _release_all(generator)
    assert [snapshot.completed for snapshot in snapshots[:3]] == [0, 1, 2]
    final = snapshots[-1]
    assert final.status == RunStatus.FAILED
    assert final.completed == 2
    assert final.total == 3
    assert final.error == "generation failed"
    assert final.is_terminal is True
    assert all(left != right for left, right in itertools.pairwise(snapshots))


def test_failed_generation_run_persists_readable_error_and_does_not_appear_complete(tmp_path: Path) -> None:
    generator = _InstantGenerator(error_at=1, error=RuntimeError("provider unavailable during generation"))
    service = _service(tmp_path, generator=generator)
    _activate_rubric(service)

    run = service.start_generation(_config(count=3, item_types={"user_story": 1}))
    failed = service.wait_for_generation_run(run.id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert failed.status != RunStatus.COMPLETED
    assert failed.error == "provider unavailable during generation"
    assert failed.completed == 1
    assert failed.total == 3
    assert failed.finished_at is not None
    assert failed.is_terminal is True
    items = service.list_project_board_items(run_id=failed.id)
    assert len(items) == 1
    assert len(generator.calls) == 2


def test_failed_generation_run_after_multiple_items_reports_true_completed_count(tmp_path: Path) -> None:
    generator = _InstantGenerator(error_at=2, error=RuntimeError("provider unavailable during generation"))
    service = _service(tmp_path, generator=generator)
    _activate_rubric(service)

    run = service.start_generation(_config(count=3, item_types={"user_story": 1}))
    failed = service.wait_for_generation_run(run.id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert failed.completed == 2
    assert failed.total == 3
    assert len(service.list_project_board_items(run_id=failed.id)) == 2


def test_unconfigured_generation_collaborator_fails_run_with_readable_config_error(tmp_path: Path) -> None:
    service = _service(tmp_path)
    _activate_rubric(service)

    run = service.start_generation(_config(count=1, item_types={"user_story": 1}))
    failed = service.wait_for_generation_run(run.id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert "LLM_STRONG_MODEL is not set" in (failed.error or "")
    assert failed.completed == 0
    assert service.list_project_board_items() == ()


def test_start_generation_requires_active_rubric_and_valid_profiles_without_creating_run(tmp_path: Path) -> None:
    service = _service(tmp_path, generator=_InstantGenerator())

    with pytest.raises(NoActiveRubricVersionError):
        service.start_generation(_config(count=1))

    _activate_rubric(service)
    bad_config = SamplingConfig(
        count=1,
        item_types={"user_story": 1},
        topics=("onboarding",),
        quality_profiles=(QualityProfile(targets={"Other": 5}),),
    )
    with pytest.raises(GenerationValidationError, match="match the active Rubric Version dimensions"):
        service.start_generation(bad_config)

    assert service.list_generation_runs() == ()


def test_generation_uses_injected_sampling_strategy_seam(tmp_path: Path) -> None:
    received: list[tuple[object, SamplingConfig]] = []

    class _CustomStrategy:
        def sample(self, rubric_version: RubricVersion, config: SamplingConfig) -> tuple[GenerationTarget, ...]:
            received.append((rubric_version, config))
            profile = config.quality_profiles[0]
            return (
                GenerationTarget(quality_profile=profile, item_type="incident", topic="outage"),
                GenerationTarget(quality_profile=profile, item_type="issue", topic="docs"),
            )

    generator = _InstantGenerator()
    service = _service(tmp_path, generator=generator, sampling_strategy=_CustomStrategy())
    _activate_rubric(service)
    config = _config(count=2)

    run = service.start_generation(config)
    finished = service.wait_for_generation_run(run.id, timeout=5)

    assert finished.status == RunStatus.COMPLETED
    assert len(received) == 1
    assert isinstance(received[0][1], SamplingConfig)
    assert [call.target.item_type for call in generator.calls] == ["incident", "issue"]
    assert [call.target.topic for call in generator.calls] == ["outage", "docs"]


def test_get_unknown_generation_run_raises_readable_error(tmp_path: Path) -> None:
    service = _service(tmp_path, generator=_InstantGenerator())

    with pytest.raises(RunNotFoundError, match=r"Run 99 does not exist\."):
        service.get_generation_run(99)
    with pytest.raises(RunNotFoundError, match=r"Run 99 does not exist\."):
        service.stream_generation_run(99)


def test_streaming_completed_run_yields_final_snapshot_immediately(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    service = _service(tmp_path, generator=_InstantGenerator())
    _activate_rubric(service)
    run = service.start_generation(_config(count=1, item_types={"user_story": 1}))
    finished = service.wait_for_generation_run(run.id, timeout=5)
    calls: list[int] = []
    original_get_generation_run = service.get_generation_run

    def counting_get_generation_run(run_id: int) -> Run:
        calls.append(run_id)
        if len(calls) > 1:
            raise AssertionError("A terminal generation run must not be polled again.")
        return original_get_generation_run(run_id)

    monkeypatch.setattr(service, "get_generation_run", counting_get_generation_run)
    snapshots = list(_BoundedStream(service.stream_generation_run(run.id)))

    assert snapshots == [finished]
    assert calls == [run.id]


def test_streaming_failed_run_yields_final_snapshot_immediately(tmp_path: Path) -> None:
    generator = _InstantGenerator(error_at=0, error=RuntimeError("generation failed"))
    service = _service(tmp_path, generator=generator)
    _activate_rubric(service)
    run = service.start_generation(_config(count=1, item_types={"user_story": 1}))
    failed = service.wait_for_generation_run(run.id, timeout=5)

    snapshots = list(_BoundedStream(service.stream_generation_run(run.id)))

    assert snapshots == [failed]
    assert failed.status == RunStatus.FAILED


def test_list_project_board_items_filters_by_synthetic_provenance(tmp_path: Path) -> None:
    service = _service(tmp_path, generator=_InstantGenerator())
    _activate_rubric(service)
    run = service.start_generation(_config(count=1, item_types={"user_story": 1}))
    service.wait_for_generation_run(run.id, timeout=5)
    with TrainingDatabase(f"sqlite:///{tmp_path / 'training.db'}", migrate=False) as database, database.session() as session:
        session.add(
            ProjectBoardItemRow(
                item_type="issue",
                title="Real item",
                description="From GitHub.",
                provenance=Provenance.REAL,
                provenance_metadata={},
            )
        )
        session.commit()

    assert len(service.list_project_board_items()) == 2
    assert [item.provenance for item in service.list_project_board_items(provenance=Provenance.SYNTHETIC)] == [Provenance.SYNTHETIC]
    assert [item.provenance for item in service.list_project_board_items(provenance=Provenance.REAL)] == [Provenance.REAL]
    assert service.list_project_board_items(run_id=run.id, provenance=Provenance.SYNTHETIC)[0].generation_run_id == run.id


def test_default_sampling_strategy_is_stratified(tmp_path: Path) -> None:
    service = _service(tmp_path, generator=_InstantGenerator())

    assert isinstance(service._sampling_strategy, StratifiedSamplingStrategy)  # type: ignore[attr-defined]
