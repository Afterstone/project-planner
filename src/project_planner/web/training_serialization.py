"""JSON serialization and request payloads for the training vertical's web API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from project_planner.training import (
    ITEM_TYPE_DEFINITIONS,
    ItemType,
    RubricDimension,
    RubricVersion,
    Run,
    SamplingConfig,
    SyntheticProjectBoardItem,
    TriageDimensionResult,
    TriageItem,
    TriageResult,
)

__all__ = [
    "CreateRubricVersionRequest",
    "RubricDimensionPayload",
    "StartGenerationRunRequest",
    "TriageItemRequest",
    "serialize_generated_item",
    "serialize_item_types",
    "serialize_rubric_version",
    "serialize_run",
    "serialize_triage_dimension_result",
    "serialize_triage_result",
]

_DEFAULT_SAMPLING_CONFIG = SamplingConfig()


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


def serialize_run(run: Run) -> dict[str, object]:
    """Serialize a persisted **Run** for JSON responses and SSE progress events."""
    return {
        "id": run.id,
        "kind": run.kind.value,
        "status": run.status.value,
        "total": run.total,
        "completed": run.completed,
        "progress": run.progress,
        "error": run.error,
        "rubric_version_id": run.rubric_version_id,
        "sampling_config": run.sampling_config,
        "created_at": run.created_at.isoformat(),
        "started_at": None if run.started_at is None else run.started_at.isoformat(),
        "completed_at": None if run.completed_at is None else run.completed_at.isoformat(),
    }


def serialize_item_types() -> list[dict[str, str]]:
    """Serialize available **Item Types** with their display labels."""
    return [{"value": item_type.value, "label": ITEM_TYPE_DEFINITIONS[item_type].label} for item_type in ItemType]


def serialize_generated_item(item: SyntheticProjectBoardItem) -> dict[str, object]:
    """Serialize a generated **Synthetic Project Board Item** with target and **Provenance**."""
    profile = item.target_profile
    return {
        "id": item.id,
        "item_type": item.item_type.value,
        "title": item.title,
        "description": item.description,
        "rubric_version_id": item.rubric_version_id,
        "target_profile": {
            "scores": profile.target_scores,
            "aggregate_target": profile.aggregate_target,
        },
        "provenance": item.provenance.value,
        "provenance_metadata": item.provenance_metadata,
        "run_id": item.run_id,
        "created_at": item.created_at.isoformat(),
    }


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


class StartGenerationRunRequest(BaseModel):
    """Payload for configuring sampling and starting a generation **Run**."""

    count: int = _DEFAULT_SAMPLING_CONFIG.count
    item_type_mix: dict[str, int] = Field(default_factory=lambda: {item_type.value: weight for item_type, weight in _DEFAULT_SAMPLING_CONFIG.item_type_mix})
    topics: list[str] = Field(default_factory=lambda: list(_DEFAULT_SAMPLING_CONFIG.topics))
    min_score: int = _DEFAULT_SAMPLING_CONFIG.score_range[0]
    max_score: int = _DEFAULT_SAMPLING_CONFIG.score_range[1]

    def to_config(self) -> SamplingConfig:
        mix: list[tuple[ItemType, int]] = []
        for raw_type, weight in self.item_type_mix.items():
            mix.append((ItemType.parse(raw_type), weight))
        return SamplingConfig(
            count=self.count,
            item_type_mix=tuple(mix),
            topics=tuple(self.topics),
            score_range=(self.min_score, self.max_score),
        )


class TriageItemRequest(BaseModel):
    """Payload for submitting a **Project Board Item** to **Triage**."""

    title: str = ""
    description: str = ""
    item_type: str = ""

    def to_item(self) -> TriageItem:
        return TriageItem(title=self.title, description=self.description, item_type=self.item_type)
