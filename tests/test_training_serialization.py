"""Tests for the training vertical's web JSON serialization and request payloads."""

from __future__ import annotations

from datetime import UTC, datetime

from rubric_dimension_helpers import dimension, dimension_payload

from project_planner.training import RubricVersion
from project_planner.web.training_serialization import (
    CreateRubricVersionRequest,
    serialize_rubric_version,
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
