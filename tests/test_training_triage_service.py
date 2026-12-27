"""Service-level tests for the baseline Triage workbench with temporary SQLite."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest
from rubric_dimension_helpers import dimension

from project_planner.judge_rules import JudgeRuleSet
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    BaselineTriager,
    DimensionPredictorFactory,
    NoActiveRubricVersionError,
    RubricDimension,
    RubricVersion,
    TrainingService,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    TriageResultNotFoundError,
    TriageValidationError,
)


class _UnusedRubricDeriver:
    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        raise AssertionError("Rubric derivation is not expected in these tests.")


class _RecordingPredictor:
    def __init__(self, result: object, calls: list[dict[str, str]] | None = None) -> None:
        self.result = result
        self.calls = calls if calls is not None else []

    def __call__(self, **kwargs: str) -> object:
        self.calls.append(kwargs)
        return self.result


def _service(tmp_path: Path, *, triager: object | None = None) -> TrainingService:
    return TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_UnusedRubricDeriver(),
        triager=triager,  # type: ignore[arg-type]
    )


def _active_rubric(service: TrainingService, *dimensions: RubricDimension) -> RubricVersion:
    created = service.create_rubric_version(dimensions or (dimension("Clarity"), dimension("Scope")))
    return service.activate_rubric_version(created.id)


def _predictors_for(scores: dict[str, tuple[int, str]]) -> DimensionPredictorFactory:
    def factory(rubric_dimension: RubricDimension) -> _RecordingPredictor:
        score, feedback = scores[rubric_dimension.name]
        return _RecordingPredictor(SimpleNamespace(score=score, feedback=feedback))

    return factory


def test_triage_requires_an_active_rubric_version_and_persists_nothing(tmp_path: Path) -> None:
    triager = BaselineTriager(predictor_factory=_predictors_for({"Clarity": (7, "Good.")}))
    service = _service(tmp_path, triager=triager)

    with pytest.raises(NoActiveRubricVersionError, match="No active Rubric Version"):
        service.triage_item(TriageItem(title="Add login", description="Users need to log in.", item_type="issue"))

    assert service.list_triage_results() == ()


def test_triage_persists_scores_format_adherence_and_baseline_reference_and_reloads(tmp_path: Path) -> None:
    format_calls: list[dict[str, str]] = []
    triager = BaselineTriager(
        predictor_factory=_predictors_for({"Clarity": (8, " Clear enough. "), "Scope": (6, "Scope is vague.")}),
        format_predictor=_RecordingPredictor(SimpleNamespace(passes_format=True), format_calls),
    )
    service = _service(tmp_path, triager=triager)
    rubric_version = _active_rubric(service)
    before = datetime.now(UTC)
    result = service.triage_item(
        TriageItem(
            title="  Add login  ",
            description="  As a user, I want to log in so that I can see my account.  ",
            item_type="User Story",
        )
    )
    after = datetime.now(UTC)

    assert result.id >= 1
    assert result.title == "Add login"
    assert result.description == "As a user, I want to log in so that I can see my account."
    assert result.item_type == "user_story"
    assert result.rubric_version_id == rubric_version.id
    assert result.artifact_ref == BASELINE_TRIAGER_ARTIFACT == "baseline"
    assert result.dimensions == (
        TriageDimensionResult(name="Clarity", score=8, feedback="Clear enough."),
        TriageDimensionResult(name="Scope", score=6, feedback="Scope is vague."),
    )
    assert result.format_adherence is True
    assert result.aggregate_score == pytest.approx(7.0)
    assert format_calls == [
        {
            "title": "Add login",
            "description": "As a user, I want to log in so that I can see my account.",
            "item_type": "user_story",
            "expected_form": "User Story",
        }
    ]
    created_at = result.created_at
    persisted_timestamp = created_at if created_at.tzinfo is not None else created_at.replace(tzinfo=UTC)
    assert before <= persisted_timestamp <= after
    assert service.get_triage_result(result.id) == result
    assert service.list_triage_results() == (result,)

    reopened = _service(tmp_path)
    reloaded = reopened.get_triage_result(result.id)
    assert reloaded == result
    assert reloaded.dimensions == result.dimensions
    assert reopened.list_triage_results() == (result,)


def test_triage_without_expected_writing_form_omits_format_adherence_and_keeps_old_rubric_reference(tmp_path: Path) -> None:
    triager = BaselineTriager(predictor_factory=_predictors_for({"Clarity": (5, "Needs detail.")}))
    service = _service(tmp_path, triager=triager)
    first_rubric = _active_rubric(service, dimension("Clarity"))

    result = service.triage_item(TriageItem(title="Crash on save", description="Saving crashes the editor.", item_type="bug"))

    assert result.format_adherence is None
    assert result.rubric_version_id == first_rubric.id

    second_rubric = service.create_rubric_version((dimension("Clarity"), dimension("Scope")))
    service.activate_rubric_version(second_rubric.id)
    assert service.get_triage_result(result.id).rubric_version_id == first_rubric.id


def test_triage_reorders_results_to_match_active_rubric_and_rejects_mismatched_evaluations(tmp_path: Path) -> None:
    class _ReorderingTriager:
        def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
            return TriageEvaluation(
                dimensions=(
                    TriageDimensionResult(name="Scope", score=4, feedback="Scope feedback."),
                    TriageDimensionResult(name="Clarity", score=9, feedback="Clarity feedback."),
                )
            )

    class _MismatchedTriager:
        def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
            return TriageEvaluation(dimensions=(TriageDimensionResult(name="Other", score=4, feedback="Wrong dimension."),))

    class _MissingFormatTriager:
        def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
            return TriageEvaluation(
                dimensions=(TriageDimensionResult(name="Clarity", score=4, feedback="Good."),),
                format_adherence=None,
            )

    service = _service(tmp_path, triager=_ReorderingTriager())
    rubric = _active_rubric(service, dimension("Clarity"), dimension("Scope"))

    result = service.triage_item(TriageItem(title="Title", description="Body", item_type="issue"))

    assert [dimension_result.name for dimension_result in result.dimensions] == ["Clarity", "Scope"]
    assert result.rubric_version_id == rubric.id

    for invalid_triager in (_MismatchedTriager(), _MissingFormatTriager()):
        failure_dir = tmp_path / type(invalid_triager).__name__
        failure_dir.mkdir()
        failing_service = _service(failure_dir, triager=invalid_triager)
        _active_rubric(failing_service, dimension("Clarity"))
        item_type = "user_story" if isinstance(invalid_triager, _MissingFormatTriager) else "issue"
        with pytest.raises(LLMResponseError):
            failing_service.triage_item(TriageItem(title="Title", description="Body", item_type=item_type))
        assert failing_service.list_triage_results() == ()


def test_triage_configuration_or_predictor_failure_does_not_persist_a_result(tmp_path: Path) -> None:
    def failing_lm_factory() -> object:
        raise LLMConfigError("Triager LLM role: LLM_TRIAGER_MODEL is not set.")

    service = _service(tmp_path, triager=BaselineTriager(lm_factory=failing_lm_factory))  # type: ignore[arg-type]
    _active_rubric(service, dimension("Clarity"))

    with pytest.raises(LLMConfigError, match="LLM_TRIAGER_MODEL is not set"):
        service.triage_item(TriageItem(title="Title", description="Body", item_type="issue"))

    assert service.list_triage_results() == ()


def test_direct_service_without_configured_triager_reports_readable_config_error(tmp_path: Path) -> None:
    service = TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_UnusedRubricDeriver(),
    )
    _active_rubric(service, dimension("Clarity"))

    with pytest.raises(LLMConfigError, match="LLM_TRIAGER_MODEL is not set"):
        service.triage_item(TriageItem(title="Title", description="Body", item_type="issue"))

    assert service.list_triage_results() == ()


def test_get_unknown_triage_result_reports_readable_not_found_error(tmp_path: Path) -> None:
    service = _service(tmp_path)

    with pytest.raises(TriageResultNotFoundError, match=r"Triage result 42 does not exist\."):
        service.get_triage_result(42)


@pytest.mark.parametrize(
    ("kwargs", "expected_message"),
    [
        ({"title": " ", "description": "Body", "item_type": "issue"}, "Triage title must not be empty"),
        ({"title": "Title", "description": "", "item_type": "issue"}, "Triage description must not be empty"),
        ({"title": "Title", "description": "Body", "item_type": " "}, "Item Type must not be empty"),
    ],
)
def test_triage_item_rejects_missing_fields_with_readable_errors(kwargs: dict[str, str], expected_message: str) -> None:
    with pytest.raises(TriageValidationError, match=expected_message):
        TriageItem(**kwargs)
