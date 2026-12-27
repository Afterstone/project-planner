"""JSON serialization and request payloads for the training vertical's web API."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from project_planner.training import (
    DEFAULT_MAX_PER_CELL,
    DEFAULT_SELECTION_SEED,
    DEFAULT_SPLIT_SEED,
    DEFAULT_STRATIFY_BY,
    DEFAULT_TARGET_GRADE_TOLERANCE,
    DEFAULT_TEST_RATIO,
    DEFAULT_TRAIN_RATIO,
    DEFAULT_VALIDATION_RATIO,
    Experiment,
    ExperimentConfig,
    GradingDimensionResult,
    GradingResult,
    ProjectBoardItem,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    Run,
    SamplingConfig,
    SelectionConfig,
    SelectionRun,
    SplitConfig,
    TrainingExample,
    TriageDimensionResult,
    TriageItem,
    TriagerArtifact,
    TriagerArtifactOption,
    TriageResult,
)

__all__ = [
    "CreateRubricVersionRequest",
    "ExperimentRequest",
    "QualityProfileRequest",
    "RubricDimensionPayload",
    "SamplingConfigRequest",
    "SelectionConfigRequest",
    "SplitConfigRequest",
    "TriageItemRequest",
    "serialize_artifact_metadata",
    "serialize_experiment",
    "serialize_grading_dimension_result",
    "serialize_grading_result",
    "serialize_project_board_item",
    "serialize_quality_profile",
    "serialize_rubric_version",
    "serialize_run",
    "serialize_selection_run",
    "serialize_training_example",
    "serialize_triage_dimension_result",
    "serialize_triage_result",
    "serialize_triager_artifact_option",
]


def _jsonable(value: object) -> object:
    """Convert immutable mapping/tuple structures into JSON-serializable containers."""
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_jsonable(item) for item in value]
    return value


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
    artifact_ref: str = "baseline"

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


def serialize_training_example(example: TrainingExample, *, split: str | None = None) -> dict[str, object]:
    """Serialize a graded **Training Example** in the shared **Dataset**."""
    payload: dict[str, object] = {
        "item": serialize_project_board_item(example.item),
        "grading": serialize_grading_result(example.grading),
        "aggregate_target": example.aggregate_target,
        "aggregate_grade": example.aggregate_grade,
        "quality_band": example.quality_band.value,
        "target_grade_delta": example.target_grade_delta,
        "target_grade_disagreement": example.has_target_grade_disagreement(),
    }
    if split is not None:
        payload["split"] = split
    return payload


def serialize_run(run: Run) -> dict[str, object]:
    """Serialize a persisted **Run** with status, progress, timestamps, and errors."""
    payload: dict[str, object] = {
        "id": run.id,
        "kind": run.kind,
        "status": run.status.value,
        "progress": {"completed": run.completed, "total": run.total},
        "error": run.error,
        "config": _jsonable(run.config),
        "rubric_version_id": run.rubric_version_id,
        "created_at": run.created_at.isoformat(),
        "started_at": None if run.started_at is None else run.started_at.isoformat(),
        "finished_at": None if run.finished_at is None else run.finished_at.isoformat(),
    }
    if run.result is not None:
        payload["result"] = _jsonable(run.result)
    return payload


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


class SelectionConfigRequest(BaseModel):
    """Payload for configuring a **Selection Strategy** run."""

    model_config = ConfigDict(extra="forbid")

    tolerance: float = DEFAULT_TARGET_GRADE_TOLERANCE
    max_per_cell: int | None = DEFAULT_MAX_PER_CELL
    max_per_item_type: int | None = None
    max_per_quality_band: int | None = None
    max_total: int | None = None
    seed: int = DEFAULT_SELECTION_SEED
    balance: bool = True
    exclude_format_failures: bool = True
    item_types: list[str] | None = None
    quality_bands: list[str] | None = None
    strategy: str | None = None

    def to_config(self) -> SelectionConfig:
        return SelectionConfig(
            tolerance=self.tolerance,
            max_per_cell=self.max_per_cell,
            max_per_item_type=self.max_per_item_type,
            max_per_quality_band=self.max_per_quality_band,
            max_total=self.max_total,
            seed=self.seed,
            balance=self.balance,
            exclude_format_failures=self.exclude_format_failures,
            item_types=self.item_types,
            quality_bands=self.quality_bands,
            strategy=self.strategy,
        )


class SplitConfigRequest(BaseModel):
    """Payload for configuring an **Experiment** split."""

    model_config = ConfigDict(extra="forbid")

    train_ratio: float = DEFAULT_TRAIN_RATIO
    validation_ratio: float = DEFAULT_VALIDATION_RATIO
    test_ratio: float = DEFAULT_TEST_RATIO
    stratify_by: list[str] = Field(default_factory=lambda: [criterion.value for criterion in DEFAULT_STRATIFY_BY])

    def to_config(self) -> SplitConfig:
        return SplitConfig(
            train_ratio=self.train_ratio,
            validation_ratio=self.validation_ratio,
            test_ratio=self.test_ratio,
            stratify_by=self.stratify_by,
        )


class ExperimentRequest(BaseModel):
    """Payload for creating an **Experiment**."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    selection: SelectionConfigRequest | None = None
    split: SplitConfigRequest | None = None
    seed: int = DEFAULT_SPLIT_SEED
    optimizer_settings: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    triager_artifact: str | None = None

    def to_config(self) -> ExperimentConfig:
        selection = self.selection or SelectionConfigRequest()
        split = self.split or SplitConfigRequest()
        return ExperimentConfig(
            name=self.name,
            selection=selection.to_config(),
            split=split.to_config(),
            seed=self.seed,
            optimizer_settings=self.optimizer_settings,
            metrics=self.metrics,
            triager_artifact=self.triager_artifact,
        )


def serialize_selection_run(selection_run: SelectionRun) -> dict[str, object]:
    """Serialize a persisted selection run for the training web API."""
    return {
        "id": selection_run.id,
        "strategy": selection_run.strategy,
        "criteria": _jsonable(selection_run.criteria),
        "seed": selection_run.seed,
        "considered_item_ids": list(selection_run.considered_item_ids),
        "selected_item_ids": list(selection_run.selected_item_ids),
        "created_at": selection_run.created_at.isoformat(),
    }


def serialize_artifact_metadata(artifact: TriagerArtifact, *, ref: str | None = None) -> dict[str, object]:
    """Serialize optimized **Triager** artifact metadata for comparison and selection."""
    metadata: dict[str, object] = {
        "ref": ref,
        "schema_version": artifact.schema_version,
        "optimizer": artifact.optimizer,
        "rubric_version_id": artifact.rubric_version_id,
        "dimension_count": len(artifact.dimensions),
        "dimensions": [{"name": name, "demo_count": len(state.demos), "instructions": state.instructions} for name, state in artifact.dimensions.items()],
        "format_predictor": {
            "demo_count": len(artifact.format_predictor.demos),
            "instructions": artifact.format_predictor.instructions,
        },
        "metadata": _jsonable(artifact.metadata),
    }
    return metadata


def serialize_triager_artifact_option(option: TriagerArtifactOption) -> dict[str, object]:
    """Serialize one selectable **Triager** artifact option."""
    return {
        "ref": option.ref,
        "kind": option.kind,
        "label": option.label,
        "experiment_id": option.experiment_id,
        "rubric_version_id": option.rubric_version_id,
        "optimizer": option.optimizer,
        "created_at": None if option.created_at is None else option.created_at.isoformat(),
    }


def serialize_experiment(experiment: Experiment) -> dict[str, object]:
    """Serialize an immutable **Experiment** with its resolved split membership."""
    payload: dict[str, object] = {
        "id": experiment.id,
        "name": experiment.name,
        "selection_run_id": experiment.selection_run_id,
        "selection_criteria": _jsonable(experiment.selection_criteria),
        "split_criteria": _jsonable(experiment.split_criteria),
        "seed": experiment.seed,
        "optimizer_settings": _jsonable(experiment.optimizer_settings),
        "train_item_ids": list(experiment.train_item_ids),
        "validation_item_ids": list(experiment.validation_item_ids),
        "test_item_ids": list(experiment.test_item_ids),
        "split_signature": experiment.split_signature,
        "metrics": _jsonable(experiment.metrics),
        "triager_artifact": experiment.triager_artifact,
        "created_at": experiment.created_at.isoformat(),
    }
    if experiment.triager_program is not None:
        try:
            artifact = TriagerArtifact.from_dict(dict(experiment.triager_program))
        except Exception:  # pragma: no cover - stored artifacts are validated on write
            payload["artifact_metadata"] = {"ref": experiment.triager_artifact}
        else:
            payload["artifact_metadata"] = serialize_artifact_metadata(artifact, ref=experiment.triager_artifact)
    return payload
