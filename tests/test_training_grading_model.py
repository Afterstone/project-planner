"""Domain tests for Grading results and the shared Dataset Training Examples."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from rubric_dimension_helpers import dimension

from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    DEFAULT_TARGET_GRADE_TOLERANCE,
    GradingDimensionResult,
    GradingEvaluation,
    GradingResult,
    GradingValidationError,
    ProjectBoardItem,
    Provenance,
    QualityBand,
    QualityProfile,
    RubricVersion,
    TrainingExample,
    validate_grading_evaluation_against_rubric,
)
from project_planner.training.models import quality_band_for

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


def _rubric(*names: str) -> RubricVersion:
    return RubricVersion(
        id=1,
        version_number=1,
        dimensions=tuple(dimension(name) for name in (names or ("Clarity", "Scope"))),
        is_active=True,
        created_at=_CREATED_AT,
    )


def _item(targets: dict[str, int] | None = None, *, item_type: str = "issue") -> ProjectBoardItem:
    return ProjectBoardItem(
        id=11,
        item_type=item_type,
        title="Add login",
        description="Users need to log in.",
        provenance=Provenance.SYNTHETIC,
        provenance_metadata={},
        rubric_version_id=1,
        target_quality_profile=None if targets is None else QualityProfile(targets=targets),
        generation_run_id=1,
        created_at=_CREATED_AT,
    )


def _grading(scores: tuple[int, ...] = (8, 6), *, format_adherence: bool | None = None) -> GradingResult:
    names = ("Clarity", "Scope") if len(scores) == 2 else ("Clarity",)
    return GradingResult(
        id=1,
        item_id=11,
        rubric_version_id=1,
        grading_run_id=2,
        dimensions=tuple(GradingDimensionResult(name=name, score=score, feedback=f"{name} feedback.") for name, score in zip(names, scores, strict=True)),
        format_adherence=format_adherence,
        created_at=_CREATED_AT,
    )


def test_grading_dimension_and_evaluation_validate_scores_and_format_adherence() -> None:
    result = GradingDimensionResult(name=" Clarity ", score=8, feedback=" Clear. ")

    assert result == GradingDimensionResult(name="Clarity", score=8, feedback="Clear.")
    assert GradingEvaluation(dimensions=(result,), format_adherence=None).format_adherence is None
    assert GradingEvaluation(dimensions=(result,), format_adherence=True).format_adherence is True
    for bad_score in (0, 11, True, "8"):
        with pytest.raises(GradingValidationError, match="must be"):
            GradingDimensionResult(name="Clarity", score=bad_score, feedback="Clear.")  # type: ignore[arg-type]
    with pytest.raises(GradingValidationError, match="at least one dimension result"):
        GradingEvaluation(dimensions=())
    with pytest.raises(GradingValidationError, match="duplicates"):
        GradingEvaluation(dimensions=(result, GradingDimensionResult(name="clarity", score=5, feedback="Again.")))
    with pytest.raises(GradingValidationError, match="Format Adherence"):
        GradingEvaluation(dimensions=(result,), format_adherence="yes")  # type: ignore[arg-type]


def test_grading_result_derives_unweighted_aggregate_score() -> None:
    grading = _grading((8, 5))

    assert grading.aggregate_score == 6.5


def test_validate_grading_evaluation_requires_every_rubric_dimension_and_format_adherence_when_expected() -> None:
    rubric = _rubric("Clarity", "Scope")
    evaluation = GradingEvaluation(
        dimensions=(
            GradingDimensionResult(name="Scope", score=4, feedback="Scope feedback."),
            GradingDimensionResult(name="Clarity", score=9, feedback="Clarity feedback."),
        ),
        format_adherence=False,
    )

    validated = validate_grading_evaluation_against_rubric(evaluation, item_type="User Story", rubric_version=rubric)

    assert [result.name for result in validated.dimensions] == ["Clarity", "Scope"]
    assert validated.format_adherence is False

    with pytest.raises(LLMResponseError, match="one result for each"):
        validate_grading_evaluation_against_rubric(
            GradingEvaluation(dimensions=(GradingDimensionResult(name="Other", score=5, feedback="Wrong."),)),
            item_type="issue",
            rubric_version=rubric,
        )
    with pytest.raises(LLMResponseError, match="Format Adherence"):
        validate_grading_evaluation_against_rubric(
            GradingEvaluation(
                dimensions=(GradingDimensionResult(name="Clarity", score=5, feedback="Okay."),),
                format_adherence=None,
            ),
            item_type="user_story",
            rubric_version=_rubric("Clarity"),
        )
    with pytest.raises(LLMResponseError, match="no expected writing form"):
        validate_grading_evaluation_against_rubric(
            GradingEvaluation(
                dimensions=(GradingDimensionResult(name="Clarity", score=5, feedback="Okay."),),
                format_adherence=True,
            ),
            item_type="bug",
            rubric_version=_rubric("Clarity"),
        )


@pytest.mark.parametrize(
    ("score", "band"),
    [
        (1.0, QualityBand.LOW),
        (3.5, QualityBand.LOW),
        (4.0, QualityBand.MEDIUM),
        (7.5, QualityBand.MEDIUM),
        (8.0, QualityBand.HIGH),
        (10.0, QualityBand.HIGH),
    ],
)
def test_quality_band_for_maps_aggregate_scores_to_bands(score: float, band: QualityBand) -> None:
    assert quality_band_for(score) == band


def test_training_example_exposes_target_grade_delta_quality_band_and_disagreement() -> None:
    example = TrainingExample(item=_item({"Clarity": 8, "Scope": 4}), grading=_grading((8, 6)))

    assert example.aggregate_target == 6.0
    assert example.aggregate_grade == 7.0
    assert example.quality_band is QualityBand.MEDIUM
    assert example.target_grade_delta == pytest.approx(1.0)
    assert example.has_target_grade_disagreement() is False
    assert example.has_target_grade_disagreement(tolerance=0.5) is True

    without_target = TrainingExample(item=_item(None), grading=_grading((8, 6)))
    assert without_target.aggregate_target is None
    assert without_target.target_grade_delta is None
    assert without_target.has_target_grade_disagreement() is None
    assert DEFAULT_TARGET_GRADE_TOLERANCE == 1.0
