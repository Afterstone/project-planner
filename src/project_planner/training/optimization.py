"""Pluggable **Triager** optimization seam, built-in DSPy optimizers, and artifact serialization."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Protocol, cast

import dspy

from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training.containers import freeze_containers, to_jsonable
from project_planner.training.errors import OptimizationValidationError, TriageValidationError
from project_planner.training.evaluation import (
    DimensionPredictor,
    FormatAdherencePredictor,
    dimension_instructions,
    evaluate_dimensions_in_parallel,
)
from project_planner.training.lazy import LazyValue
from project_planner.training.models import (
    MAX_SCORE,
    MIN_SCORE,
    RubricDimension,
    RubricVersion,
    TrainingExample,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    expected_writing_form,
    normalize_item_type,
    validate_evaluation_against_rubric,
)
from project_planner.training.triager import (
    FormatAdherenceSignature,
    TriageDimensionSignature,
    Triager,
)

__all__ = [
    "BOOTSTRAP_FEW_SHOT_OPTIMIZER",
    "DEFAULT_OPTIMIZER",
    "EXPERIMENT_ARTIFACT_PREFIX",
    "ArtifactTriager",
    "BootstrapFewShotOptimizer",
    "GEPAOptimizer",
    "OptimizationRequest",
    "OptimizationResult",
    "Optimizer",
    "PredictorState",
    "TriagerArtifact",
    "TriagerArtifactKind",
    "TriagerArtifactOption",
    "evaluate_triager_split",
    "experiment_triager_artifact_ref",
    "normalize_optimizer_name",
    "parse_experiment_triager_artifact_ref",
    "rank_correlation",
    "resolve_builtin_optimizer",
    "supported_optimizer_names",
    "triager_artifact_metadata",
]

DEFAULT_OPTIMIZER = "gepa"
BOOTSTRAP_FEW_SHOT_OPTIMIZER = "bootstrap_few_shot"
EXPERIMENT_ARTIFACT_PREFIX = "experiment:"
_ARTIFACT_SCHEMA_VERSION = 1
_MIN_CORRELATION_SAMPLES = 2
_OPTIMIZER_ALIASES = {
    "gepa": DEFAULT_OPTIMIZER,
    "bootstrap": BOOTSTRAP_FEW_SHOT_OPTIMIZER,
    "bootstrap_few_shot": BOOTSTRAP_FEW_SHOT_OPTIMIZER,
    "bootstrap_fewshot": BOOTSTRAP_FEW_SHOT_OPTIMIZER,
    "bootstrap_few_shot_optimizer": BOOTSTRAP_FEW_SHOT_OPTIMIZER,
}
_DIMENSION_DEMO_FIELDS = ("title", "description", "item_type", "score", "feedback")
_DIMENSION_INPUT_FIELDS = ("title", "description", "item_type")
_FORMAT_DEMO_FIELDS = ("title", "description", "item_type", "expected_form", "passes_format")
_FORMAT_INPUT_FIELDS = ("title", "description", "item_type", "expected_form")


def experiment_triager_artifact_ref(experiment_id: int) -> str:
    """Return the persisted artifact reference for one optimized **Experiment**."""
    if isinstance(experiment_id, bool) or not isinstance(experiment_id, int) or experiment_id <= 0:
        raise OptimizationValidationError("Experiment id for a Triager artifact must be a positive whole number.")
    return f"{EXPERIMENT_ARTIFACT_PREFIX}{experiment_id}"


def parse_experiment_triager_artifact_ref(artifact_ref: str) -> int | None:
    """Parse an optimized artifact reference, returning the Experiment id or ``None``."""
    if not isinstance(artifact_ref, str):
        return None
    normalized = artifact_ref.strip()
    if not normalized.startswith(EXPERIMENT_ARTIFACT_PREFIX):
        return None
    raw_id = normalized.removeprefix(EXPERIMENT_ARTIFACT_PREFIX)
    if not raw_id.isdigit():
        return None
    experiment_id = int(raw_id)
    return experiment_id if experiment_id > 0 else None


@dataclass(frozen=True, slots=True)
class PredictorState:
    """Serializable instructions and demonstrations for one DSPy predictor."""

    instructions: str
    demos: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.instructions, str):
            raise OptimizationValidationError("Predictor instructions must be a string.")
        raw_demos = self.demos
        if isinstance(raw_demos, str | bytes) or not isinstance(raw_demos, Iterable):
            raise OptimizationValidationError("Predictor demos must be a sequence of mappings.")
        demos: list[Mapping[str, Any]] = []
        for demo in cast("Iterable[object]", raw_demos):
            if not isinstance(demo, Mapping):
                raise OptimizationValidationError("Predictor demos must be mappings.")
            frozen = freeze_containers(dict(cast("Mapping[str, Any]", demo)))
            demos.append(cast("Mapping[str, Any]", frozen))
        object.__setattr__(self, "demos", tuple(demos))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable predictor state."""
        return {
            "instructions": self.instructions,
            "demos": [to_jsonable(demo) for demo in self.demos],
        }

    @classmethod
    def from_dict(cls, data: object) -> PredictorState:
        """Validate and decode a predictor state mapping."""
        if not isinstance(data, Mapping):
            raise OptimizationValidationError("Serialized Triager predictor state must be a mapping.")
        instructions = data.get("instructions", "")
        demos = data.get("demos", [])
        if not isinstance(demos, Iterable) or isinstance(demos, str | bytes):
            raise OptimizationValidationError("Serialized Triager predictor demos must be a list.")
        return cls(instructions=instructions if isinstance(instructions, str) else "", demos=tuple(cast("Iterable[Mapping[str, Any]]", demos)))


def _validate_artifact_scalar_fields(schema_version: object, rubric_version_id: object, optimizer: object) -> None:
    if isinstance(schema_version, bool) or not isinstance(schema_version, int) or schema_version <= 0:
        raise OptimizationValidationError("Triager artifact schema version must be a positive whole number.")
    if schema_version != _ARTIFACT_SCHEMA_VERSION:
        raise OptimizationValidationError(f"Unsupported Triager artifact schema version {schema_version}.")
    if isinstance(rubric_version_id, bool) or not isinstance(rubric_version_id, int) or rubric_version_id <= 0:
        raise OptimizationValidationError("Triager artifact Rubric Version id must be a positive whole number.")
    if not isinstance(optimizer, str) or not optimizer.strip():
        raise OptimizationValidationError("Triager artifact optimizer must be a non-empty string.")


def _validated_dimensions(dimensions: object) -> dict[str, PredictorState]:
    if not isinstance(dimensions, Mapping) or not dimensions:
        raise OptimizationValidationError("Triager artifact must define at least one dimension predictor.")
    cleaned: dict[str, PredictorState] = {}
    for raw_name, state in cast("Mapping[object, object]", dimensions).items():
        if not isinstance(raw_name, str) or not raw_name.strip():
            raise OptimizationValidationError("Triager artifact dimension names must be non-empty strings.")
        if not isinstance(state, PredictorState):
            raise OptimizationValidationError("Triager artifact dimension entries must be PredictorState instances.")
        cleaned[raw_name] = state
    return cleaned


@dataclass(frozen=True, slots=True)
class TriagerArtifact:
    """Serialized optimized **Triager** program stored in SQLite with an **Experiment**."""

    rubric_version_id: int
    optimizer: str
    dimensions: Mapping[str, PredictorState]
    format_predictor: PredictorState
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    schema_version: int = _ARTIFACT_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _validate_artifact_scalar_fields(self.schema_version, self.rubric_version_id, self.optimizer)
        object.__setattr__(self, "optimizer", self.optimizer.strip())
        object.__setattr__(self, "dimensions", MappingProxyType(_validated_dimensions(self.dimensions)))
        if not isinstance(self.format_predictor, PredictorState):
            raise OptimizationValidationError("Triager artifact Format Adherence predictor must be a PredictorState.")
        if not isinstance(self.metadata, Mapping):
            raise OptimizationValidationError("Triager artifact metadata must be a mapping.")
        object.__setattr__(self, "metadata", cast("Mapping[str, Any]", freeze_containers(dict(self.metadata))))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation of the program."""
        return {
            "schema_version": self.schema_version,
            "rubric_version_id": self.rubric_version_id,
            "optimizer": self.optimizer,
            "dimensions": [{"name": name, "predictor": state.to_dict()} for name, state in self.dimensions.items()],
            "format_predictor": self.format_predictor.to_dict(),
            "metadata": to_jsonable(self.metadata),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TriagerArtifact:
        """Validate and decode a serialized **Triager** program."""
        if not isinstance(data, Mapping):
            raise OptimizationValidationError("Serialized Triager artifact must be a mapping.")
        raw_dimensions = data.get("dimensions")
        if not isinstance(raw_dimensions, Sequence) or isinstance(raw_dimensions, str | bytes) or not raw_dimensions:
            raise OptimizationValidationError("Serialized Triager artifact must include a dimension list.")
        dimensions: dict[str, PredictorState] = {}
        for entry in raw_dimensions:
            if not isinstance(entry, Mapping):
                raise OptimizationValidationError("Serialized Triager artifact dimension entries must be mappings.")
            name = entry.get("name")
            if not isinstance(name, str) or not name.strip():
                raise OptimizationValidationError("Serialized Triager artifact dimension entries need a name.")
            if name in dimensions:
                raise OptimizationValidationError(f"Serialized Triager artifact duplicates dimension {name!r}.")
            dimensions[name] = PredictorState.from_dict(entry.get("predictor"))
        schema_version = data.get("schema_version", _ARTIFACT_SCHEMA_VERSION)
        return cls(
            rubric_version_id=cast("int", data.get("rubric_version_id")),
            optimizer=cast("str", data.get("optimizer")),
            dimensions=dimensions,
            format_predictor=PredictorState.from_dict(data.get("format_predictor")),
            metadata=cast("Mapping[str, Any]", data.get("metadata", {})),
            schema_version=cast("int", schema_version),
        )

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize the artifact as JSON."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> TriagerArtifact:
        """Decode an artifact from JSON."""
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise OptimizationValidationError(f"Triager artifact is not valid JSON: {exc.msg}.") from exc
        if not isinstance(data, Mapping):
            raise OptimizationValidationError("Serialized Triager artifact must be a JSON object.")
        return cls.from_dict(cast("Mapping[str, Any]", data))

    def with_metadata(self, updates: Mapping[str, Any]) -> TriagerArtifact:
        """Return a copy of the artifact with additional metadata."""
        merged = dict(self.metadata)
        merged.update(updates)
        return replace(self, metadata=merged)

    def build_triager(
        self,
        *,
        lm_factory: Callable[[], dspy.LM] | None = None,
        predictor_factory: ArtifactDimensionPredictorFactory | None = None,
        format_predictor_factory: ArtifactFormatPredictorFactory | None = None,
    ) -> ArtifactTriager:
        """Build a runnable **Triager** from this artifact."""
        return ArtifactTriager(
            self,
            lm_factory=lm_factory,
            predictor_factory=predictor_factory,
            format_predictor_factory=format_predictor_factory,
        )


def triager_artifact_metadata(artifact: TriagerArtifact, *, ref: str | None = None) -> dict[str, Any]:
    """Return the shared JSON metadata summary for an optimized **Triager** artifact."""
    payload: dict[str, Any] = {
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
        "metadata": to_jsonable(artifact.metadata),
    }
    return payload


ArtifactDimensionPredictorFactory = Callable[[RubricDimension, PredictorState], DimensionPredictor]
ArtifactFormatPredictorFactory = Callable[[PredictorState], FormatAdherencePredictor]


def _apply_demos(
    predictor: object,
    demos: Sequence[Mapping[str, Any]],
    *,
    input_fields: tuple[str, ...],
    valid_fields: Sequence[str],
) -> None:
    valid = set(valid_fields)
    hydrated: list[dspy.Example] = []
    for demo in demos:
        filtered = {key: cast("object", value) for key, value in demo.items() if key in valid}
        hydrated.append(dspy.Example(**filtered).with_inputs(*input_fields))
    cast("Any", predictor).demos = hydrated


def _build_state_dimension_predictor(dimension: RubricDimension, state: PredictorState) -> DimensionPredictor:
    instructions = state.instructions.strip() or dimension_instructions(dimension)
    signature = TriageDimensionSignature.with_instructions(instructions)
    predictor = cast("Any", dspy.Predict(signature))
    _apply_demos(predictor, state.demos, input_fields=_DIMENSION_INPUT_FIELDS, valid_fields=_DIMENSION_DEMO_FIELDS)
    return cast("DimensionPredictor", predictor)


def _build_state_format_predictor(state: PredictorState) -> FormatAdherencePredictor:
    instructions = state.instructions.strip() or str(FormatAdherenceSignature.instructions or "")
    signature = FormatAdherenceSignature.with_instructions(instructions)
    predictor = cast("Any", dspy.Predict(signature))
    _apply_demos(predictor, state.demos, input_fields=_FORMAT_INPUT_FIELDS, valid_fields=_FORMAT_DEMO_FIELDS)
    return cast("FormatAdherencePredictor", predictor)


class ArtifactTriager:
    """**Triager** backed by a serialized optimized program."""

    def __init__(
        self,
        artifact: TriagerArtifact,
        *,
        lm_factory: Callable[[], dspy.LM] | None = None,
        predictor_factory: ArtifactDimensionPredictorFactory | None = None,
        format_predictor_factory: ArtifactFormatPredictorFactory | None = None,
    ) -> None:
        self._artifact = artifact
        self._predictor_factory: ArtifactDimensionPredictorFactory = predictor_factory or _build_state_dimension_predictor
        self._format_predictor_factory: ArtifactFormatPredictorFactory = format_predictor_factory or _build_state_format_predictor
        self._lm = LazyValue(lm_factory) if lm_factory is not None else None

    def _ensure_lm(self) -> dspy.LM | None:
        return None if self._lm is None else self._lm.get()

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
        """Evaluate ``item`` using the serialized optimized predictors."""
        expected_names = tuple(dimension.name for dimension in rubric_version.dimensions)
        if self._artifact.rubric_version_id != rubric_version.id:
            raise TriageValidationError(
                f"Optimized Triager artifact was trained for Rubric Version {self._artifact.rubric_version_id}, not {rubric_version.id}."
            )
        if tuple(self._artifact.dimensions.keys()) != expected_names:
            raise TriageValidationError("Optimized Triager artifact dimensions do not match the active Rubric Version.")
        states = self._artifact.dimensions

        def dimension_factory(dimension: RubricDimension) -> DimensionPredictor:
            return self._predictor_factory(dimension, states[dimension.name])

        format_state = self._artifact.format_predictor

        def format_factory() -> FormatAdherencePredictor:
            return self._format_predictor_factory(format_state)

        scores, format_adherence = evaluate_dimensions_in_parallel(
            title=item.title,
            description=item.description,
            item_type=item.item_type,
            rubric_version=rubric_version,
            predictor_factory=dimension_factory,
            format_predictor_factory=format_factory,
            lm=self._ensure_lm(),
            thread_prefix="project-planner-optimized-triage",
        )
        dimensions = tuple(TriageDimensionResult(name=score.name, score=score.score, feedback=score.feedback) for score in scores)
        return TriageEvaluation(dimensions=dimensions, format_adherence=format_adherence)


class TriagerArtifactKind(StrEnum):
    """Whether a selectable **Triager** artifact is the baseline or an optimized program."""

    BASELINE = "baseline"
    OPTIMIZED = "optimized"


@dataclass(frozen=True, slots=True)
class TriagerArtifactOption:
    """Selectable **Triager** artifact shown in the **Triage** workbench."""

    ref: str
    kind: TriagerArtifactKind
    label: str
    experiment_id: int | None
    rubric_version_id: int | None
    optimizer: str | None
    created_at: datetime | None

    def __post_init__(self) -> None:
        if not isinstance(self.kind, TriagerArtifactKind):
            object.__setattr__(self, "kind", TriagerArtifactKind(self.kind))


@dataclass(frozen=True, slots=True)
class OptimizationRequest:
    """Inputs handed to a pluggable **Optimizer**."""

    rubric_version: RubricVersion
    train_examples: tuple[TrainingExample, ...]
    validation_examples: tuple[TrainingExample, ...]
    test_examples: tuple[TrainingExample, ...]
    optimizer_settings: Mapping[str, Any]
    seed: int
    on_progress: Callable[[int, int], None] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "train_examples", tuple(self.train_examples))
        object.__setattr__(self, "validation_examples", tuple(self.validation_examples))
        object.__setattr__(self, "test_examples", tuple(self.test_examples))
        object.__setattr__(self, "optimizer_settings", MappingProxyType(dict(self.optimizer_settings)))
        if self.on_progress is not None and not callable(self.on_progress):
            raise OptimizationValidationError("Optimizer progress callback must be callable.")


@dataclass(frozen=True, slots=True)
class OptimizationResult:
    """Output of one pluggable **Optimizer** pass."""

    artifact: TriagerArtifact
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        if not isinstance(self.artifact, TriagerArtifact):
            raise OptimizationValidationError("Optimizer must return a TriagerArtifact.")
        if not isinstance(self.diagnostics, Mapping):
            raise OptimizationValidationError("Optimizer diagnostics must be a mapping.")
        object.__setattr__(self, "diagnostics", cast("Mapping[str, Any]", freeze_containers(dict(self.diagnostics))))


class Optimizer(Protocol):
    """Pluggable seam that trains one **Triager** program from an **Experiment**'s train split."""

    name: str

    def optimize(self, request: OptimizationRequest) -> OptimizationResult: ...


def normalize_optimizer_name(name: object) -> str:
    """Normalize an optimizer setting name and reject non-strings or blanks."""
    if not isinstance(name, str):
        raise OptimizationValidationError("Optimizer name must be a string.")
    normalized = name.strip().casefold().replace("-", "_").replace(" ", "_")
    if not normalized:
        raise OptimizationValidationError("Optimizer name must not be empty.")
    return _OPTIMIZER_ALIASES.get(normalized, normalized)


def _setting_or_error(settings: Mapping[str, Any], *, allowed: set[str], optimizer_name: str) -> dict[str, Any]:
    resolved = dict(settings)
    resolved.pop("optimizer", None)
    unknown = sorted(key for key in resolved if key not in allowed)
    if unknown:
        joined = ", ".join(unknown)
        raise OptimizationValidationError(f"Unknown {optimizer_name} optimizer setting(s): {joined}.")
    return resolved


def _require_lm(lm_factory: Callable[[], dspy.LM] | None, *, optimizer_name: str) -> dspy.LM:
    if lm_factory is None:
        raise LLMConfigError(f"Triager LLM role: LLM_TRIAGER_MODEL is not set. Configure the Triager role before running {optimizer_name}.")
    return lm_factory()


def _dimension_trainset(examples: Sequence[TrainingExample], dimension: RubricDimension) -> list[dspy.Example]:
    trainset: list[dspy.Example] = []
    for example in examples:
        grade = next((item for item in example.grading.dimensions if item.name == dimension.name), None)
        if grade is None:
            raise OptimizationValidationError(f"Training Example {example.item_id} has no Grading result for Rubric dimension {dimension.name!r}.")
        trainset.append(
            dspy.Example(
                title=example.item.title,
                description=example.item.description,
                item_type=normalize_item_type(example.item.item_type),
                score=grade.score,
                feedback=grade.feedback,
            ).with_inputs(*_DIMENSION_INPUT_FIELDS)
        )
    return trainset


def _format_trainset(examples: Sequence[TrainingExample]) -> list[dspy.Example]:
    trainset: list[dspy.Example] = []
    for example in examples:
        item_type = normalize_item_type(example.item.item_type)
        expected_form = expected_writing_form(item_type)
        if expected_form is None or example.grading.format_adherence is None:
            continue
        trainset.append(
            dspy.Example(
                title=example.item.title,
                description=example.item.description,
                item_type=item_type,
                expected_form=expected_form,
                passes_format=example.grading.format_adherence,
            ).with_inputs(*_FORMAT_INPUT_FIELDS)
        )
    return trainset


def _demo_mapping(demo: object) -> dict[str, object]:
    if hasattr(demo, "toDict"):
        to_dict = cast("Any", demo).toDict
        if callable(to_dict):
            raw = to_dict()
            if isinstance(raw, Mapping):
                return {str(key): value for key, value in raw.items()}
    if isinstance(demo, Mapping):
        return {str(key): value for key, value in demo.items()}
    raw_dict = getattr(demo, "__dict__", None)
    if isinstance(raw_dict, Mapping):
        return {str(key): value for key, value in raw_dict.items()}
    return {}


def _state_from_predictor(predictor: object, *, input_fields: Sequence[str], valid_fields: Sequence[str]) -> PredictorState:
    signature = getattr(predictor, "signature", None)
    instructions = getattr(signature, "instructions", "") if signature is not None else ""
    valid = set(valid_fields) | set(input_fields)
    demos: list[dict[str, object]] = []
    for raw_demo in getattr(predictor, "demos", ()) or ():
        mapping = _demo_mapping(raw_demo)
        demos.append({key: to_jsonable(value) for key, value in mapping.items() if key in valid})
    return PredictorState(instructions=instructions if isinstance(instructions, str) else "", demos=tuple(demos))


def _default_dimension_state(dimension: RubricDimension) -> PredictorState:
    return PredictorState(instructions=dimension_instructions(dimension))


def _default_format_state() -> PredictorState:
    return PredictorState(instructions=str(FormatAdherenceSignature.instructions or ""))


def _score_error(gold_score: object, pred_score: object) -> tuple[float, int, int] | None:
    if gold_score is None or pred_score is None:
        return None
    try:
        numeric_pred = int(cast("Any", pred_score))
        numeric_gold = int(cast("Any", gold_score))
    except TypeError, ValueError:
        return None
    delta = abs(numeric_pred - numeric_gold)
    return max(0.0, 1.0 - delta / (MAX_SCORE - MIN_SCORE)), numeric_pred, numeric_gold


def _gepa_dimension_metric(  # noqa: PLR0913, PLR0917 - DSPy GEPA metric protocol accepts six positional arguments
    gold: object,
    pred: object,
    trace: object = None,
    pred_name: object = None,
    pred_trace: object = None,
    program_trace: object = None,
) -> dspy.Prediction:
    del trace, pred_name, pred_trace, program_trace
    pred_score = getattr(pred, "score", None)
    pred_feedback = getattr(pred, "feedback", "")
    similarity = _score_error(getattr(gold, "score", None), pred_score)
    if similarity is None:
        return dspy.Prediction(score=0.0, feedback=f"Expected an integer score, got {pred_score!r}.")
    score, numeric_pred, numeric_gold = similarity
    delta = abs(numeric_pred - numeric_gold)
    feedback = (
        f"Predicted score {numeric_pred}, target score {numeric_gold} (absolute error {delta}). "
        f"Predicted textual feedback: {str(pred_feedback).strip() or '(none)'}"
    )
    return dspy.Prediction(score=score, feedback=feedback)


def _gepa_format_metric(  # noqa: PLR0913, PLR0917 - DSPy GEPA metric protocol accepts six positional arguments
    gold: object,
    pred: object,
    trace: object = None,
    pred_name: object = None,
    pred_trace: object = None,
    program_trace: object = None,
) -> dspy.Prediction:
    del trace, pred_name, pred_trace, program_trace
    predicted = getattr(pred, "passes_format", None)
    expected = getattr(gold, "passes_format", None)
    matched = predicted == expected
    feedback = f"Predicted Format Adherence {predicted!r}, target {expected!r}."
    return dspy.Prediction(score=1.0 if matched else 0.0, feedback=feedback)


def _bootstrap_dimension_metric(gold: object, pred: object, trace: object = None) -> float:
    del trace
    similarity = _score_error(getattr(gold, "score", None), getattr(pred, "score", None))
    return 0.0 if similarity is None else similarity[0]


def _bootstrap_format_metric(gold: object, pred: object, trace: object = None) -> float:
    del trace
    return 1.0 if getattr(pred, "passes_format", None) == getattr(gold, "passes_format", None) else 0.0


_GEPA_ALLOWED_SETTINGS = {
    "auto",
    "max_full_evals",
    "max_metric_calls",
    "reflection_minibatch_size",
    "candidate_selection_strategy",
    "skip_perfect_score",
    "num_threads",
    "seed",
}
_BOOTSTRAP_ALLOWED_SETTINGS = {
    "max_bootstrapped_demos",
    "max_labeled_demos",
    "max_rounds",
    "max_errors",
    "metric_threshold",
}


def _compile_triager_states(
    request: OptimizationRequest,
    lm: dspy.LM,
    *,
    optimizer_factory: Callable[[object], object],
    dimension_metric: object,
    format_metric: object,
) -> tuple[dict[str, PredictorState], PredictorState]:
    total_steps = len(request.rubric_version.dimensions) + 1
    completed_steps = 0

    def report_step() -> None:
        nonlocal completed_steps
        completed_steps += 1
        if request.on_progress is not None:
            request.on_progress(completed_steps, total_steps)

    states: dict[str, PredictorState] = {}
    with dspy.context(lm=lm):
        for dimension in request.rubric_version.dimensions:
            trainset = _dimension_trainset(request.train_examples, dimension)
            if not trainset:
                states[dimension.name] = _default_dimension_state(dimension)
            else:
                predictor = dspy.Predict(TriageDimensionSignature.with_instructions(dimension_instructions(dimension)))
                optimizer = cast("Any", optimizer_factory(dimension_metric))
                compiled = optimizer.compile(predictor, trainset=trainset)
                states[dimension.name] = _state_from_predictor(
                    compiled,
                    input_fields=_DIMENSION_INPUT_FIELDS,
                    valid_fields=_DIMENSION_DEMO_FIELDS,
                )
            report_step()
        format_trainset = _format_trainset(request.train_examples)
        if not format_trainset:
            format_state = _default_format_state()
        else:
            format_predictor = dspy.Predict(FormatAdherenceSignature.with_instructions(str(FormatAdherenceSignature.instructions or "")))
            format_optimizer = cast("Any", optimizer_factory(format_metric))
            compiled_format = format_optimizer.compile(format_predictor, trainset=format_trainset)
            format_state = _state_from_predictor(
                compiled_format,
                input_fields=_FORMAT_INPUT_FIELDS,
                valid_fields=_FORMAT_DEMO_FIELDS,
            )
        report_step()
    return states, format_state


class GEPAOptimizer:
    """Default **Optimizer** backed by DSPy GEPA."""

    name = DEFAULT_OPTIMIZER

    def __init__(self, *, lm_factory: Callable[[], dspy.LM] | None = None) -> None:
        self._lm_factory = lm_factory

    def optimize(self, request: OptimizationRequest) -> OptimizationResult:
        """Optimize per-dimension Triager predictors with GEPA and return a serializable artifact."""
        lm = _require_lm(self._lm_factory, optimizer_name="GEPA")
        settings = _setting_or_error(request.optimizer_settings, allowed=_GEPA_ALLOWED_SETTINGS, optimizer_name="GEPA")
        budget_keys = [key for key in ("auto", "max_full_evals", "max_metric_calls") if settings.get(key) is not None]
        if len(budget_keys) > 1:
            raise OptimizationValidationError("GEPA accepts only one of auto, max_full_evals, or max_metric_calls.")
        if not budget_keys:
            settings["auto"] = "light"
        settings.setdefault("seed", request.seed)
        states, format_state = _compile_triager_states(
            request,
            lm,
            optimizer_factory=lambda metric: dspy.GEPA(metric=cast("Any", metric), reflection_lm=lm, **settings),
            dimension_metric=_gepa_dimension_metric,
            format_metric=_gepa_format_metric,
        )
        artifact = TriagerArtifact(
            rubric_version_id=request.rubric_version.id,
            optimizer=self.name,
            dimensions=states,
            format_predictor=format_state,
        )
        return OptimizationResult(artifact=artifact)


class BootstrapFewShotOptimizer:
    """Baseline **Optimizer** backed by DSPy BootstrapFewShot."""

    name = BOOTSTRAP_FEW_SHOT_OPTIMIZER

    def __init__(self, *, lm_factory: Callable[[], dspy.LM] | None = None) -> None:
        self._lm_factory = lm_factory

    def optimize(self, request: OptimizationRequest) -> OptimizationResult:
        """Optimize per-dimension Triager predictors with BootstrapFewShot and return an artifact."""
        lm = _require_lm(self._lm_factory, optimizer_name="BootstrapFewShot")
        settings = _setting_or_error(request.optimizer_settings, allowed=_BOOTSTRAP_ALLOWED_SETTINGS, optimizer_name="BootstrapFewShot")
        states, format_state = _compile_triager_states(
            request,
            lm,
            optimizer_factory=lambda metric: dspy.BootstrapFewShot(metric=metric, **settings),
            dimension_metric=_bootstrap_dimension_metric,
            format_metric=_bootstrap_format_metric,
        )
        artifact = TriagerArtifact(
            rubric_version_id=request.rubric_version.id,
            optimizer=self.name,
            dimensions=states,
            format_predictor=format_state,
        )
        return OptimizationResult(artifact=artifact)


_BUILTIN_OPTIMIZER_TYPES: dict[str, type[GEPAOptimizer] | type[BootstrapFewShotOptimizer]] = {
    DEFAULT_OPTIMIZER: GEPAOptimizer,
    BOOTSTRAP_FEW_SHOT_OPTIMIZER: BootstrapFewShotOptimizer,
}


def supported_optimizer_names() -> tuple[str, ...]:
    """Return the built-in **Optimizer** names in stable order."""
    return tuple(_BUILTIN_OPTIMIZER_TYPES)


def resolve_builtin_optimizer(name: object, *, lm_factory: Callable[[], dspy.LM] | None = None) -> Optimizer:
    """Resolve a built-in **Optimizer** by configured name."""
    normalized = normalize_optimizer_name(name)
    optimizer_type = _BUILTIN_OPTIMIZER_TYPES.get(normalized)
    if optimizer_type is None:
        expected = ", ".join(supported_optimizer_names())
        raise OptimizationValidationError(f"Unknown Optimizer {name!r}. Expected one of: {expected}.")
    return optimizer_type(lm_factory=lm_factory)


def _average_ranks(values: Sequence[float]) -> list[float]:
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * len(values)
    index = 0
    while index < len(indexed):
        end = index
        while end + 1 < len(indexed) and math.isclose(indexed[end + 1][1], indexed[index][1], rel_tol=0.0, abs_tol=1e-12):
            end += 1
        average_rank = (index + end) / 2.0 + 1.0
        for position in range(index, end + 1):
            ranks[indexed[position][0]] = average_rank
        index = end + 1
    return ranks


def rank_correlation(predicted: Sequence[float], targets: Sequence[float]) -> float | None:
    """Return Spearman rank correlation, or ``None`` when it is undefined."""
    if len(predicted) != len(targets):
        raise ValueError("Rank correlation inputs must have equal length.")
    if len(predicted) < _MIN_CORRELATION_SAMPLES:
        return None
    predicted_ranks = _average_ranks(predicted)
    target_ranks = _average_ranks(targets)
    mean_predicted = sum(predicted_ranks) / len(predicted_ranks)
    mean_target = sum(target_ranks) / len(target_ranks)
    numerator = sum((a - mean_predicted) * (b - mean_target) for a, b in zip(predicted_ranks, target_ranks, strict=True))
    predicted_var = sum((a - mean_predicted) ** 2 for a in predicted_ranks)
    target_var = sum((b - mean_target) ** 2 for b in target_ranks)
    if predicted_var <= 0 or target_var <= 0:
        return None
    return numerator / math.sqrt(predicted_var * target_var)


def evaluate_triager_split(
    *,
    triager: Triager,
    examples: Sequence[TrainingExample],
    rubric_version: RubricVersion,
    on_example: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Evaluate a **Triager** on one split and compute primary metrics, diagnostics, and feedback."""
    dimension_names = tuple(dimension.name for dimension in rubric_version.dimensions)
    absolute_errors: dict[str, list[float]] = {name: [] for name in dimension_names}
    predicted_aggregates: list[float] = []
    graded_aggregates: list[float] = []
    format_matches: list[bool] = []
    feedback: list[dict[str, Any]] = []
    for example in examples:
        item = TriageItem(title=example.item.title, description=example.item.description, item_type=example.item.item_type)
        evaluation = triager.evaluate(item, rubric_version)
        if not isinstance(evaluation, TriageEvaluation):
            raise LLMResponseError(f"The Triager returned an invalid Triage evaluation: {type(evaluation).__name__}.")
        validated = validate_evaluation_against_rubric(evaluation, item=item, rubric_version=rubric_version)
        predicted_by_name = {result.name: result for result in validated.dimensions}
        grade_by_name = {result.name: result for result in example.grading.dimensions}
        feedback_dimensions: list[dict[str, Any]] = []
        for name in dimension_names:
            grade = grade_by_name.get(name)
            if grade is None:
                raise OptimizationValidationError(f"Training Example {example.item_id} has no Grading score for Rubric dimension {name!r}.")
            predicted = predicted_by_name[name]
            absolute_errors[name].append(abs(float(predicted.score) - float(grade.score)))
            feedback_dimensions.append(
                {
                    "name": name,
                    "score": predicted.score,
                    "grade_score": grade.score,
                    "feedback": predicted.feedback,
                }
            )
        predicted_aggregate = sum(result.score for result in validated.dimensions) / len(validated.dimensions)
        graded_aggregate = example.grading.aggregate_score
        predicted_aggregates.append(predicted_aggregate)
        graded_aggregates.append(graded_aggregate)
        if validated.format_adherence is not None and example.grading.format_adherence is not None:
            format_matches.append(validated.format_adherence == example.grading.format_adherence)
        feedback.append(
            {
                "item_id": example.item_id,
                "title": example.item.title,
                "item_type": example.item.item_type,
                "aggregate_score": predicted_aggregate,
                "aggregate_grade": graded_aggregate,
                "format_adherence": validated.format_adherence,
                "format_adherence_grade": example.grading.format_adherence,
                "dimensions": feedback_dimensions,
            }
        )
        if on_example is not None:
            on_example()
    per_dimension_mae: dict[str, float | None] = {name: (round(sum(errors) / len(errors), 6) if errors else None) for name, errors in absolute_errors.items()}
    present_mae = [value for value in per_dimension_mae.values() if value is not None]
    correlation = rank_correlation(predicted_aggregates, graded_aggregates)
    return {
        "example_count": len(examples),
        "per_dimension_mae": per_dimension_mae,
        "mean_mae": round(sum(present_mae) / len(present_mae), 6) if present_mae else None,
        "rank_correlation": None if correlation is None else round(correlation, 6),
        "format_adherence_accuracy": round(sum(format_matches) / len(format_matches), 6) if format_matches else None,
        "feedback": feedback,
    }
