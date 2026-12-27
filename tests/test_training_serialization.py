"""Tests for the training vertical's web JSON serialization and request payloads."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from rubric_dimension_helpers import dimension, dimension_payload

from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    GenerationValidationError,
    ItemType,
    Provenance,
    QualityProfile,
    RubricVersion,
    Run,
    RunKind,
    RunStatus,
    SyntheticProjectBoardItem,
    TriageDimensionResult,
    TriageItem,
    TriageResult,
)
from project_planner.web.training_serialization import (
    CreateRubricVersionRequest,
    StartGenerationRunRequest,
    TriageItemRequest,
    serialize_generated_item,
    serialize_item_types,
    serialize_rubric_version,
    serialize_run,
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


def test_serialize_run_emits_status_progress_timestamps_and_errors() -> None:
    run = Run(
        id=7,
        kind=RunKind.GENERATION,
        status=RunStatus.FAILED,
        total=4,
        completed=1,
        error="provider unavailable",
        rubric_version_id=3,
        sampling_config={"count": 4, "item_types": ["bug"]},
        created_at=_CREATED_AT,
        started_at=_CREATED_AT,
        completed_at=_CREATED_AT,
    )

    assert serialize_run(run) == {
        "id": 7,
        "kind": "generation",
        "status": "failed",
        "total": 4,
        "completed": 1,
        "progress": 0.25,
        "error": "provider unavailable",
        "rubric_version_id": 3,
        "sampling_config": {"count": 4, "item_types": ["bug"]},
        "created_at": "2026-12-27T10:30:00+00:00",
        "started_at": "2026-12-27T10:30:00+00:00",
        "completed_at": "2026-12-27T10:30:00+00:00",
    }


def test_serialize_generated_item_emits_target_profile_and_provenance() -> None:
    item = SyntheticProjectBoardItem(
        id=11,
        item_type=ItemType.USER_STORY,
        title="Add audit log",
        description="As an admin, I want an audit log so that I can trace changes.",
        rubric_version_id=3,
        target_profile=QualityProfile.from_mapping({"Clarity": 8, "Scope": 4}),
        provenance=Provenance.SYNTHETIC,
        provenance_metadata={
            "generator_model": "strong-model-v1",
            "sampling_context": {"strategy": "stratified", "topic": "auditing"},
        },
        run_id=7,
        created_at=_CREATED_AT,
    )

    assert serialize_generated_item(item) == {
        "id": 11,
        "item_type": "user_story",
        "title": "Add audit log",
        "description": "As an admin, I want an audit log so that I can trace changes.",
        "rubric_version_id": 3,
        "target_profile": {"scores": {"Clarity": 8, "Scope": 4}, "aggregate_target": 6.0},
        "provenance": "synthetic",
        "provenance_metadata": {
            "generator_model": "strong-model-v1",
            "sampling_context": {"strategy": "stratified", "topic": "auditing"},
        },
        "run_id": 7,
        "created_at": "2026-12-27T10:30:00+00:00",
    }


def test_start_generation_run_request_converts_payload_to_sampling_config() -> None:
    request = StartGenerationRunRequest.model_validate(
        {
            "count": 4,
            "item_type_mix": {"user_story": 2, "bug": 1},
            "topics": ["authentication", "billing"],
            "min_score": 2,
            "max_score": 9,
        }
    )

    config = request.to_config()

    assert config.count == 4
    assert config.item_type_mix == ((ItemType.USER_STORY, 2), (ItemType.BUG, 1))
    assert config.topics == ("authentication", "billing")
    assert config.score_range == (2, 9)


def test_start_generation_run_request_rejects_unknown_item_type_and_invalid_config() -> None:
    with pytest.raises(GenerationValidationError, match="Unknown Item Type"):
        StartGenerationRunRequest.model_validate({"item_type_mix": {"epic": 1}}).to_config()
    with pytest.raises(GenerationValidationError, match="count must be greater than 0"):
        StartGenerationRunRequest.model_validate({"count": 0}).to_config()


def test_serialize_item_types_lists_labels_for_every_item_type_in_order() -> None:
    assert serialize_item_types() == [
        {"value": "user_story", "label": "User story"},
        {"value": "bug", "label": "Bug"},
        {"value": "incident", "label": "Incident"},
        {"value": "change_request", "label": "Change request"},
        {"value": "issue", "label": "Issue"},
    ]
