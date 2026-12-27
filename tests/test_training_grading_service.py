"""Service-level tests for Grading Runs and shared Dataset browsing with temporary SQLite."""

from __future__ import annotations

import threading
from pathlib import Path

import pytest
from rubric_dimension_helpers import dimension

from project_planner.judge_rules import JudgeRuleSet
from project_planner.training import (
    GenerationRequest,
    GradingDimensionResult,
    GradingEvaluation,
    NoActiveRubricVersionError,
    ProjectBoardItem,
    Provenance,
    QualityBand,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    RunStatus,
    SamplingConfig,
    SyntheticItemContent,
    TrainingExample,
    TrainingService,
)
from project_planner.training.db import TrainingDatabase


class _NoopDeriver:
    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        return (dimension("Clarity"), dimension("Scope"))


class _InstantGenerator:
    model_name = "fake-strong-model"

    def __init__(self) -> None:
        self.calls: list[GenerationRequest] = []
        self._lock = threading.Lock()

    def generate(self, request: GenerationRequest) -> SyntheticItemContent:
        with self._lock:
            index = len(self.calls) + 1
            self.calls.append(request)
        if request.target.item_type == "user_story":
            description = "As a user, I want this so that I benefit."
        else:
            description = f"Description #{index} for {request.target.item_type}."
        return SyntheticItemContent(
            title=f"{request.target.item_type} item #{index}",
            description=description,
        )


class _FakeGrader:
    def __init__(
        self,
        *,
        scores: dict[str, tuple[int, int]] | None = None,
        error_at: int | None = None,
        error: Exception | None = None,
    ) -> None:
        self.calls: list[tuple[ProjectBoardItem, RubricVersion]] = []
        self.scores = scores or {}
        self.error_at = error_at
        self.error = error or RuntimeError("grading failed")
        self._lock = threading.Lock()

    def evaluate(self, item: ProjectBoardItem, rubric_version: RubricVersion) -> GradingEvaluation:
        with self._lock:
            index = len(self.calls)
            self.calls.append((item, rubric_version))
        if self.error_at is not None and index == self.error_at:
            raise self.error
        clarity, scope = self.scores.get(item.title, (7, 7))
        format_adherence = True if item.item_type == "user_story" else None
        return GradingEvaluation(
            dimensions=(
                GradingDimensionResult(name="Scope", score=scope, feedback="Scope feedback."),
                GradingDimensionResult(name="Clarity", score=clarity, feedback="Clarity feedback."),
            ),
            format_adherence=format_adherence,
        )


class _GatedGrader(_FakeGrader):
    def __init__(self, count: int) -> None:
        super().__init__()
        self.entered = [threading.Event() for _ in range(count)]
        self.gates = [threading.Event() for _ in range(count)]

    def evaluate(self, item: ProjectBoardItem, rubric_version: RubricVersion) -> GradingEvaluation:
        with self._lock:
            index = len(self.calls)
        self.entered[index].set()
        assert self.gates[index].wait(5), f"gate {index} was not released"
        return super().evaluate(item, rubric_version)


def _service(
    tmp_path: Path,
    *,
    generator: object | None = None,
    grader: object | None = None,
) -> TrainingService:
    return TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_NoopDeriver(),
        generator=generator or _InstantGenerator(),  # type: ignore[arg-type]
        grader=grader,  # type: ignore[arg-type]
    )


def _activate_rubric(service: TrainingService) -> RubricVersion:
    version = service.create_rubric_version((dimension("Clarity"), dimension("Scope")))
    return service.activate_rubric_version(version.id)


def _sampling_config(
    count: int,
    *,
    item_types: dict[str, int] | None = None,
    quality_profiles: tuple[QualityProfile, ...] | None = None,
) -> SamplingConfig:
    return SamplingConfig(
        count=count,
        item_types=item_types or {"user_story": 1, "bug": 1},
        topics=("onboarding",),
        quality_profiles=quality_profiles
        or (
            QualityProfile(targets={"Clarity": 8, "Scope": 4}),
        ),
    )


def _generate_items(service: TrainingService, config: SamplingConfig) -> tuple[ProjectBoardItem, ...]:
    run = service.start_generation(config)
    finished = service.wait_for_generation_run(run.id, timeout=5)
    assert finished.status == RunStatus.COMPLETED
    return service.list_project_board_items(run_id=finished.id)


def test_grading_run_processes_ungraded_items_against_each_item_rubric_and_persists(tmp_path: Path) -> None:
    grader = _FakeGrader()
    service = _service(tmp_path, grader=grader)
    first_rubric = _activate_rubric(service)
    items = _generate_items(service, _sampling_config(2, item_types={"user_story": 1, "bug": 1}))
    second_rubric = service.create_rubric_version((dimension("Clarity"), dimension("Scope")))
    service.activate_rubric_version(second_rubric.id)

    started = service.start_grading()
    finished = service.wait_for_grading_run(started.id, timeout=5)

    assert finished.status == RunStatus.COMPLETED
    assert finished.kind == "grading"
    assert finished.completed == finished.total == 2
    assert finished.error is None
    assert finished.created_at is not None
    assert finished.started_at is not None
    assert finished.finished_at is not None
    assert finished.started_at >= finished.created_at
    assert finished.finished_at >= finished.started_at
    assert finished.rubric_version_id == second_rubric.id
    assert finished.config["item_ids"] == [item.id for item in items]
    assert [call[0].id for call in grader.calls] == [item.id for item in items]
    assert [call[1].id for call in grader.calls] == [first_rubric.id, first_rubric.id]

    results = service.list_grading_results()
    assert len(results) == 2
    user_story_item = next(item for item in items if item.item_type == "user_story")
    bug_item = next(item for item in items if item.item_type == "bug")
    by_item = {result.item_id: result for result in results}
    user_story_result = by_item[user_story_item.id]
    bug_result = by_item[bug_item.id]
    assert user_story_result.grading_run_id == finished.id
    assert user_story_result.rubric_version_id == first_rubric.id
    assert user_story_result.dimensions == (
        GradingDimensionResult(name="Clarity", score=7, feedback="Clarity feedback."),
        GradingDimensionResult(name="Scope", score=7, feedback="Scope feedback."),
    )
    assert user_story_result.format_adherence is True
    assert user_story_result.aggregate_score == 7.0
    assert bug_result.format_adherence is None
    assert service.get_grading_run(finished.id) == finished
    assert service.list_grading_results(run_id=finished.id) == results
    assert service.list_ungraded_synthetic_items() == ()
    service.close()

    reopened = _service(tmp_path, grader=_FakeGrader())
    assert reopened.get_grading_run(finished.id) == finished
    assert reopened.list_grading_results() == results
    reopened.close()


def test_grading_stream_reports_live_progress_until_completed(tmp_path: Path) -> None:
    grader = _GatedGrader(2)
    service = _service(tmp_path, grader=grader)
    _activate_rubric(service)
    _generate_items(service, _sampling_config(2, item_types={"user_story": 1}))

    run = service.start_grading()
    assert grader.entered[0].wait(5)
    stream = service.stream_grading_run(run.id)
    first = next(stream)
    assert first.status == RunStatus.RUNNING
    assert first.completed == 0
    assert first.total == 2

    grader.gates[0].set()
    assert grader.entered[1].wait(5)
    second = next(stream)
    assert second.status == RunStatus.RUNNING
    assert second.completed == 1
    assert second.total == 2

    grader.gates[1].set()
    rest = list(stream)
    final = rest[-1]
    assert final.status == RunStatus.COMPLETED
    assert final.completed == 2
    assert final.total == 2
    assert final.fraction_complete == 1.0
    assert final.is_terminal is True


def test_failed_grading_run_persists_readable_error_without_marking_complete_and_keeps_finished_grades(tmp_path: Path) -> None:
    grader = _FakeGrader(error_at=1, error=RuntimeError("strong grading model unavailable"))
    service = _service(tmp_path, grader=grader)
    rubric = _activate_rubric(service)
    _generate_items(service, _sampling_config(3, item_types={"user_story": 1}))

    run = service.start_grading()
    failed = service.wait_for_grading_run(run.id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert failed.status != RunStatus.COMPLETED
    assert failed.error == "strong grading model unavailable"
    assert failed.completed == 1
    assert failed.total == 3
    assert failed.finished_at is not None
    assert failed.is_terminal is True
    results = service.list_grading_results(run_id=failed.id)
    assert len(results) == 1
    assert results[0].rubric_version_id == rubric.id
    assert len(service.list_dataset()) == 1
    assert len(service.list_ungraded_synthetic_items()) == 2


def test_grading_run_skips_already_graded_items_and_only_processes_ungraded(tmp_path: Path) -> None:
    grader = _FakeGrader(error_at=1)
    service = _service(tmp_path, grader=grader)
    _activate_rubric(service)
    items = _generate_items(service, _sampling_config(2, item_types={"user_story": 1}))
    failed = service.wait_for_grading_run(service.start_grading().id, timeout=5)
    assert failed.status == RunStatus.FAILED
    assert [item.id for item in service.list_ungraded_synthetic_items()] == [items[1].id]

    grader.error_at = None
    calls_before = len(grader.calls)
    second = service.wait_for_grading_run(service.start_grading().id, timeout=5)

    assert second.status == RunStatus.COMPLETED
    assert second.completed == second.total == 1
    assert second.config["item_ids"] == [items[1].id]
    assert [call[0].id for call in grader.calls[calls_before:]] == [items[1].id]
    assert [example.item.id for example in service.list_dataset()] == [items[0].id, items[1].id]


def test_grading_rejects_mismatched_evaluation_and_persists_readable_llm_error(tmp_path: Path) -> None:
    class _WrongDimensionsGrader:
        def evaluate(self, item: ProjectBoardItem, rubric_version: RubricVersion) -> GradingEvaluation:
            return GradingEvaluation(dimensions=(GradingDimensionResult(name="Other", score=5, feedback="Wrong."),))

    service = _service(tmp_path, grader=_WrongDimensionsGrader())
    _activate_rubric(service)
    _generate_items(service, _sampling_config(1, item_types={"user_story": 1}))

    failed = service.wait_for_grading_run(service.start_grading().id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert "one result for each Rubric Version dimension" in (failed.error or "")
    assert failed.completed == 0
    assert failed.total == 1
    assert service.list_grading_results() == ()
    assert service.list_dataset() == ()


def test_unconfigured_grading_collaborator_fails_run_with_readable_config_error(tmp_path: Path) -> None:
    service = _service(tmp_path)
    _activate_rubric(service)
    _generate_items(service, _sampling_config(1, item_types={"user_story": 1}))

    failed = service.wait_for_grading_run(service.start_grading().id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert "LLM_STRONG_MODEL is not set" in (failed.error or "")
    assert failed.completed == 0
    assert service.list_grading_results() == ()


def test_start_grading_requires_a_rubric_version_without_creating_a_run(tmp_path: Path) -> None:
    service = _service(tmp_path, grader=_FakeGrader())

    with pytest.raises(NoActiveRubricVersionError, match="No active Rubric Version is available for Grading"):
        service.start_grading()

    assert service.list_grading_runs() == ()


def test_dataset_browses_graded_synthetic_items_with_filters_and_target_grade_disagreement(tmp_path: Path) -> None:
    grader = _FakeGrader()
    service = _service(tmp_path, grader=grader)
    first_rubric = _activate_rubric(service)
    first_items = list(
        _generate_items(
            service,
            _sampling_config(
                3,
                item_types={"user_story": 1, "bug": 1},
                quality_profiles=(
                    QualityProfile(targets={"Clarity": 3, "Scope": 4}),
                    QualityProfile(targets={"Clarity": 6, "Scope": 6}),
                    QualityProfile(targets={"Clarity": 8, "Scope": 9}),
                ),
            ),
        )
    )
    second_rubric = service.create_rubric_version((dimension("Clarity"), dimension("Scope")))
    service.activate_rubric_version(second_rubric.id)
    second_items = list(
        _generate_items(
            service,
            _sampling_config(
                3,
                item_types={"issue": 1},
                quality_profiles=(QualityProfile(targets={"Clarity": 5, "Scope": 5}),),
            ),
        )
    )
    all_items = first_items + second_items
    grader.scores = {
        all_items[0].title: (3, 3),
        all_items[1].title: (5, 5),
        all_items[2].title: (9, 9),
        all_items[3].title: (2, 2),
        all_items[4].title: (8, 9),
        all_items[5].title: (4, 5),
    }
    finished = service.wait_for_grading_run(service.start_grading().id, timeout=5)
    assert finished.status == RunStatus.COMPLETED

    dataset = service.list_dataset()

    assert len(dataset) == 6
    assert all(isinstance(example, TrainingExample) for example in dataset)
    assert all(example.item.provenance is Provenance.SYNTHETIC for example in dataset)
    by_id = {example.item.id: example for example in dataset}
    low_agreement = by_id[all_items[0].id]
    assert low_agreement.item.target_quality_profile is not None
    assert low_agreement.item.target_quality_profile.targets == {"Clarity": 3, "Scope": 4}
    assert low_agreement.aggregate_target == 3.5
    assert low_agreement.aggregate_grade == 3.0
    assert low_agreement.quality_band is QualityBand.LOW
    assert low_agreement.target_grade_delta == pytest.approx(-0.5)
    assert low_agreement.has_target_grade_disagreement() is False
    high_disagreement = by_id[all_items[2].id]
    assert high_disagreement.quality_band is QualityBand.HIGH
    assert high_disagreement.target_grade_delta == pytest.approx(0.5)
    assert high_disagreement.has_target_grade_disagreement() is False
    missed_high = by_id[all_items[3].id]
    assert missed_high.aggregate_target == 5.0
    assert missed_high.aggregate_grade == 2.0
    assert missed_high.quality_band is QualityBand.LOW
    assert missed_high.has_target_grade_disagreement() is True

    assert [example.aggregate_grade for example in service.list_dataset(item_type="issue")] == [2.0, 8.5, 4.5]
    assert len(service.list_dataset(rubric_version_id=first_rubric.id)) == 3
    assert len(service.list_dataset(rubric_version_id=second_rubric.id)) == 3
    assert [example.aggregate_grade for example in service.list_dataset(quality_band=QualityBand.LOW)] == [3.0, 2.0]
    assert [example.aggregate_grade for example in service.list_dataset(quality_band=QualityBand.MEDIUM)] == [5.0, 4.5]
    assert [example.aggregate_grade for example in service.list_dataset(quality_band=QualityBand.HIGH)] == [9.0, 8.5]
    assert [example.aggregate_grade for example in service.list_dataset(disagreement=True)] == [2.0, 8.5]
    assert len(service.list_dataset(disagreement=False)) == 4
    assert [example.aggregate_grade for example in service.list_dataset(disagreement=True, tolerance=0.5)] == [5.0, 2.0, 8.5]
    assert [example.aggregate_grade for example in service.list_dataset(item_type="issue", disagreement=True)] == [2.0, 8.5]
    with pytest.raises(Exception, match="Unknown quality band"):
        service.list_dataset(quality_band="excellent")  # type: ignore[arg-type]
    with pytest.raises(Exception, match="tolerance"):
        service.list_dataset(tolerance=-1.0)


def test_list_dataset_only_returns_graded_synthetic_items_and_orders_by_item_id(tmp_path: Path) -> None:
    service = _service(tmp_path, grader=_FakeGrader())
    _activate_rubric(service)
    items = _generate_items(service, _sampling_config(2, item_types={"user_story": 1}))
    with TrainingDatabase(f"sqlite:///{tmp_path / 'training.db'}", migrate=False) as database, database.session() as session:
        from project_planner.training.db import ProjectBoardItemRow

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
    assert service.list_dataset() == ()
    assert len(service.list_ungraded_synthetic_items()) == 2
    assert [item.id for item in service.list_ungraded_synthetic_items()] == [item.id for item in items]

    service.wait_for_grading_run(service.start_grading().id, timeout=5)
    assert [example.item.id for example in service.list_dataset()] == sorted(item.id for item in items)

