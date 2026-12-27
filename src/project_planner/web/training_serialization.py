"""JSON serialization and request payloads for the training vertical's web API."""

from __future__ import annotations

from pydantic import BaseModel

from project_planner.training import RubricDimension, RubricVersion, TriageDimensionResult, TriageItem, TriageResult

__all__ = [
    "CreateRubricVersionRequest",
    "RubricDimensionPayload",
    "TriageItemRequest",
    "serialize_rubric_version",
    "serialize_triage_dimension_result",
    "serialize_triage_result",
]


def serialize_rubric_version(version: RubricVersion) -> dict[str, object]:
    """Serialize a **Rubric Version** for the training web API."""
    return {
        "id": version.id,
        "version_number": version.version_number,
        "is_active": version.is_active,
        "created_at": version.created_at.isoformat(),
        "dimensions": [
            {
                "name": dimension.name,
                "descriptor": dimension.descriptor,
                "anchors": list(dimension.anchors),
            }
            for dimension in version.dimensions
        ],
    }


class RubricDimensionPayload(BaseModel):
    """One edited quality dimension submitted from the Rubric view."""

    name: str
    descriptor: str
    anchors: list[str]

    def to_dimension(self) -> RubricDimension:
        return RubricDimension(name=self.name, descriptor=self.descriptor, anchors=tuple(self.anchors))


class CreateRubricVersionRequest(BaseModel):
    """Payload for saving edited dimensions as a new immutable version."""

    dimensions: list[RubricDimensionPayload]


def serialize_triage_dimension_result(result: TriageDimensionResult) -> dict[str, object]:
    """Serialize one **Rubric** dimension's **Triage** score and feedback."""
    return {"name": result.name, "score": result.score, "feedback": result.feedback}


def serialize_triage_result(result: TriageResult) -> dict[str, object]:
    """Serialize a persisted **Triage** result for the training web API."""
    return {
        "id": result.id,
        "title": result.title,
        "description": result.description,
        "item_type": result.item_type,
        "rubric_version_id": result.rubric_version_id,
        "artifact_ref": result.artifact_ref,
        "format_adherence": result.format_adherence,
        "aggregate_score": result.aggregate_score,
        "created_at": result.created_at.isoformat(),
        "dimensions": [serialize_triage_dimension_result(dimension) for dimension in result.dimensions],
    }


class TriageItemRequest(BaseModel):
    """Payload for submitting a **Project Board Item** to **Triage**."""

    title: str = ""
    description: str = ""
    item_type: str = ""

    def to_item(self) -> TriageItem:
        return TriageItem(title=self.title, description=self.description, item_type=self.item_type)
