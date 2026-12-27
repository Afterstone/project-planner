"""JSON serialization and request payloads for the training vertical's web API."""

from __future__ import annotations

from pydantic import BaseModel

from project_planner.training import (
    GradingDimensionResult,
    GradingResult,
    ProjectBoardItem,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    Run,
    SamplingConfig,
    TrainingExample,
    TriageDimensionResult,
    TriageItem,
    TriageResult,
)

__all__ = [
    "CreateRubricVersionRequest",
    "QualityProfileRequest",
    "RubricDimensionPayload",
    "SamplingConfigRequest",
    "TriageItemRequest",
    "serialize_grading_dimension_result",
    "serialize_grading_result",
    "serialize_project_board_item",
    "serialize_quality_profile",
    "serialize_rubric_version",
    "serialize_run",
    "serialize_training_example",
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


def serialize_quality_profile(profile: QualityProfile) -> dict[str, object]:
    """Serialize a **Quality Profile** with its derived aggregate target."""
    return profile.to_dict()


def serialize_project_board_item(item: ProjectBoardItem) -> dict[str, object]:
    """Serialize a persisted **Project Board Item** for the training web API."""
    profile = item.target_quality_profile
    return {
        "id": item.id,
        "item_type": item.item_type,
        "title": item.title,
        "description": item.description,
        "provenance": item.provenance.value,
        "provenance_metadata": dict(item.provenance_metadata),
        "rubric_version_id": item.rubric_version_id,
        "target_quality_profile": None if profile is None else serialize_quality_profile(profile),
        "generation_run_id": item.generation_run_id,
        "created_at": item.created_at.isoformat(),
    }


def serialize_grading_dimension_result(result: GradingDimensionResult) -> dict[str, object]:
    """Serialize one **Rubric** dimension's **Grading** score and feedback."""
    return {"name": result.name, "score": result.score, "feedback": result.feedback}


def serialize_grading_result(result: GradingResult) -> dict[str, object]:
    """Serialize a persisted **Grading** result for the training web API."""
    return {
        "id": result.id,
        "item_id": result.item_id,
        "rubric_version_id": result.rubric_version_id,
        "grading_run_id": result.grading_run_id,
        "format_adherence": result.format_adherence,
        "aggregate_score": result.aggregate_score,
        "created_at": result.created_at.isoformat(),
        "dimensions": [serialize_grading_dimension_result(dimension) for dimension in result.dimensions],
    }


def serialize_training_example(example: TrainingExample) -> dict[str, object]:
    """Serialize a graded **Training Example** in the shared **Dataset**."""
    return {
        "item": serialize_project_board_item(example.item),
        "grading": serialize_grading_result(example.grading),
        "aggregate_target": example.aggregate_target,
        "aggregate_grade": example.aggregate_grade,
        "quality_band": example.quality_band.value,
        "target_grade_delta": example.target_grade_delta,
        "target_grade_disagreement": example.has_target_grade_disagreement(),
    }


def serialize_run(run: Run) -> dict[str, object]:
    """Serialize a persisted **Run** with status, progress, timestamps, and errors."""
    return {
        "id": run.id,
        "kind": run.kind,
        "status": run.status.value,
        "progress": {"completed": run.completed, "total": run.total},
        "error": run.error,
        "config": dict(run.config),
        "rubric_version_id": run.rubric_version_id,
        "created_at": run.created_at.isoformat(),
        "started_at": None if run.started_at is None else run.started_at.isoformat(),
        "finished_at": None if run.finished_at is None else run.finished_at.isoformat(),
    }


class QualityProfileRequest(BaseModel):
    """One **Quality Profile** submitted from the Generate/grade view."""

    targets: dict[str, int]

    def to_profile(self) -> QualityProfile:
        return QualityProfile(targets=self.targets)


class SamplingConfigRequest(BaseModel):
    """Payload for configuring a generation **Run**."""

    count: int
    item_types: dict[str, int]
    topics: list[str]
    quality_profiles: list[QualityProfileRequest]

    def to_config(self) -> SamplingConfig:
        return SamplingConfig(
            count=self.count,
            item_types=self.item_types,
            topics=tuple(self.topics),
            quality_profiles=tuple(profile.to_profile() for profile in self.quality_profiles),
        )
