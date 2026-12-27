"""Tests for the training vertical's web JSON serialization and request payloads."""

from __future__ import annotations

from datetime import UTC, datetime

from rubric_dimension_helpers import dimension, dimension_payload

from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    GradingDimensionResult,
    GradingResult,
    ProjectBoardItem,
    Provenance,
    QualityProfile,
    RubricVersion,
    TrainingExample,
    TriageDimensionResult,
    TriageItem,
    TriageResult,
)
from project_planner.web.training_serialization import (
    CreateRubricVersionRequest,
    TriageItemRequest,
    serialize_grading_result,
    serialize_rubric_version,
    serialize_training_example,
    serialize_triage_result,
)

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


def test_serialize_rubric_version_emits_version_metadata_and_dimensions() -> None:
    version = RubricVersion(
        id=2,
        version_number=2,
        dimensions=(dimension("Clarity"), dimension("Scope")),
        is_active=True,
        created_at=_CREATED_AT,
    )

    assert serialize_rubric_version(version) == {
        "id": 2,
        "version_number": 2,
        "is_active": True,
        "created_at": "2026-12-27T10:30:00+00:00",
        "dimensions": [dimension_payload("Clarity"), dimension_payload("Scope")],
    }


def test_create_rubric_version_request_converts_payload_to_rubric_dimensions() -> None:
    request = CreateRubricVersionRequest.model_validate({"dimensions": [dimension_payload("Clarity", descriptor="Clear wording")]})

    assert [payload.to_dimension() for payload in request.dimensions] == [dimension("Clarity", descriptor="Clear wording")]


def test_serialize_triage_result_emits_dimensions_format_adherence_and_aggregate() -> None:
    result = TriageResult(
        id=3,
        title="Add login",
        description="Users need to log in.",
        item_type="user_story",
        rubric_version_id=2,
        artifact_ref=BASELINE_TRIAGER_ARTIFACT,
        dimensions=(
            TriageDimensionResult(name="Clarity", score=8, feedback="Clear."),
            TriageDimensionResult(name="Scope", score=6, feedback="Narrow scope."),
        ),
        format_adherence=True,
        created_at=_CREATED_AT,
    )

    assert serialize_triage_result(result) == {
        "id": 3,
        "title": "Add login",
        "description": "Users need to log in.",
        "item_type": "user_story",
        "rubric_version_id": 2,
        "artifact_ref": "baseline",
        "format_adherence": True,
        "aggregate_score": 7.0,
        "created_at": "2026-12-27T10:30:00+00:00",
        "dimensions": [
            {"name": "Clarity", "score": 8, "feedback": "Clear."},
            {"name": "Scope", "score": 6, "feedback": "Narrow scope."},
        ],
    }


def test_triage_item_request_converts_payload_to_triage_item() -> None:
    request = TriageItemRequest.model_validate({"title": " Fix crash ", "description": " Saving crashes. ", "item_type": "Change Request"})

    assert request.to_item() == TriageItem(title="Fix crash", description="Saving crashes.", item_type="change_request")


def test_serialize_grading_result_emits_dimensions_format_adherence_and_aggregate() -> None:
    result = GradingResult(
        id=4,
        item_id=11,
        rubric_version_id=2,
        grading_run_id=9,
        dimensions=(
            GradingDimensionResult(name="Clarity", score=8, feedback="Clear."),
            GradingDimensionResult(name="Scope", score=6, feedback="Narrow scope."),
        ),
        format_adherence=True,
        created_at=_CREATED_AT,
    )

    assert serialize_grading_result(result) == {
        "id": 4,
        "item_id": 11,
        "rubric_version_id": 2,
        "grading_run_id": 9,
        "format_adherence": True,
        "aggregate_score": 7.0,
        "created_at": "2026-12-27T10:30:00+00:00",
        "dimensions": [
            {"name": "Clarity", "score": 8, "feedback": "Clear."},
            {"name": "Scope", "score": 6, "feedback": "Narrow scope."},
        ],
    }


def test_serialize_training_example_includes_item_grading_band_and_disagreement() -> None:
    item = ProjectBoardItem(
        id=11,
        item_type="user_story",
        title="Add login",
        description="Users need to log in.",
        provenance=Provenance.SYNTHETIC,
        provenance_metadata={},
        rubric_version_id=2,
        target_quality_profile=QualityProfile(targets={"Clarity": 8, "Scope": 4}),
        generation_run_id=1,
        created_at=_CREATED_AT,
    )
    grading = GradingResult(
        id=4,
        item_id=11,
        rubric_version_id=2,
        grading_run_id=9,
        dimensions=(
            GradingDimensionResult(name="Clarity", score=8, feedback="Clear."),
            GradingDimensionResult(name="Scope", score=6, feedback="Narrow scope."),
        ),
        format_adherence=True,
        created_at=_CREATED_AT,
    )

    serialized = serialize_training_example(TrainingExample(item=item, grading=grading))

    assert serialized["aggregate_target"] == 6.0
    assert serialized["aggregate_grade"] == 7.0
    assert serialized["quality_band"] == "medium"
    assert serialized["target_grade_delta"] == 1.0
    assert serialized["target_grade_disagreement"] is False
    assert serialized["item"]["id"] == 11
    assert serialized["item"]["target_quality_profile"] == {"targets": {"Clarity": 8, "Scope": 4}, "aggregate_target": 6.0}
    assert serialized["grading"] == serialize_grading_result(grading)
