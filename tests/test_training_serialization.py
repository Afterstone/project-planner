"""Tests for the training vertical's web JSON serialization and request payloads."""

from __future__ import annotations

from datetime import UTC, datetime

from rubric_dimension_helpers import dimension, dimension_payload

from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    RubricVersion,
    TriageDimensionResult,
    TriageItem,
    TriageResult,
)
from project_planner.web.training_serialization import (
    CreateRubricVersionRequest,
    TriageItemRequest,
    serialize_rubric_version,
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
