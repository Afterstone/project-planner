"""Domain models for the synthetic training vertical."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, cast

from project_planner.llm_response import LLMResponseError
from project_planner.training.errors import (
    GenerationValidationError,
    GradingValidationError,
    RubricValidationError,
    TrainingError,
    TriageValidationError,
)

__all__ = [
    "ANCHOR_COUNT",
    "BASELINE_TRIAGER_ARTIFACT",
    "DEFAULT_TARGET_GRADE_TOLERANCE",
    "EXPECTED_WRITING_FORMS",
    "GENERATION_RUN_KIND",
    "GRADING_RUN_KIND",
    "MAX_SCORE",
    "MIN_SCORE",
    "OPTIMIZATION_RUN_KIND",
    "Experiment",
    "GradingDimensionResult",
    "GradingEvaluation",
    "GradingResult",
    "ProjectBoardItem",
    "Provenance",
    "QualityBand",
    "QualityProfile",
    "RubricDimension",
    "RubricVersion",
    "Run",
    "RunStatus",
    "SelectionRun",
    "SplitMembership",
    "TrainingExample",
    "TriageDimensionResult",
    "TriageEvaluation",
    "TriageItem",
    "TriageResult",
    "clean_text",
    "ensure_unique_names",
    "expected_writing_form",
    "normalize_item_type",
    "quality_band_for",
    "validate_dimensions",
    "validate_evaluation_against_rubric",
    "validate_grading_evaluation_against_rubric",
]

ANCHOR_COUNT = 10
MIN_SCORE = 1
MAX_SCORE = 10
BASELINE_TRIAGER_ARTIFACT = "baseline"
GENERATION_RUN_KIND = "generation"
GRADING_RUN_KIND = "grading"
OPTIMIZATION_RUN_KIND = "optimization"
DEFAULT_TARGET_GRADE_TOLERANCE = 1.0
LOW_BAND_EXCLUSIVE_UPPER_BOUND = 4.0
MEDIUM_BAND_EXCLUSIVE_UPPER_BOUND = 8.0
EXPECTED_WRITING_FORMS: Mapping[str, str] = MappingProxyType({"user_story": "User Story"})


class Provenance(StrEnum):
    """Whether a **Project Board Item** came from GitHub or was model-generated."""

    REAL = "real"
    SYNTHETIC = "synthetic"


class RunStatus(StrEnum):
    """Lifecycle status persisted for a background **Run**."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


@dataclass(frozen=True, slots=True)
class QualityProfile:
    """Generation target: a 1-10 score per **Rubric** dimension plus a derived aggregate target."""

    targets: Mapping[str, int]

    def __post_init__(self) -> None:
        if not isinstance(self.targets, Mapping):
            raise GenerationValidationError("A Quality Profile must map dimension names to target scores.")
        if not self.targets:
            raise GenerationValidationError("A Quality Profile must define at least one target score per dimension.")
        cleaned: dict[str, int] = {}
        seen: dict[str, str] = {}
        for raw_name, raw_score in self.targets.items():
            name = clean_text(raw_name, field="Quality Profile dimension name", error=GenerationValidationError)
            key = name.casefold()
            previous = seen.get(key)
            if previous is not None:
                raise GenerationValidationError(f"Quality Profile dimension {name!r} duplicates {previous!r}.")
            if isinstance(raw_score, bool) or not isinstance(raw_score, int):
                raise GenerationValidationError(f"Quality Profile target for {name!r} must be an integer from {MIN_SCORE} to {MAX_SCORE}.")
            if not MIN_SCORE <= raw_score <= MAX_SCORE:
                raise GenerationValidationError(f"Quality Profile target for {name!r} must be between {MIN_SCORE} and {MAX_SCORE}, got {raw_score}.")
            seen[key] = name
            cleaned[name] = raw_score
        object.__setattr__(self, "targets", MappingProxyType(cleaned))

    @property
    def aggregate_target(self) -> float:
        """Return the unweighted mean of the dimension target scores."""
        return sum(self.targets.values()) / len(self.targets)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable representation with derived aggregate target."""
        return {
            "targets": dict(self.targets),
            "aggregate_target": self.aggregate_target,
        }


@dataclass(frozen=True, slots=True)
class ProjectBoardItem:
    """Persisted **Project Board Item** in the shared training store."""

    id: int
    item_type: str
    title: str
    description: str
    provenance: Provenance
    provenance_metadata: Mapping[str, Any]
    rubric_version_id: int | None
    target_quality_profile: QualityProfile | None
    generation_run_id: int | None
    created_at: datetime


@dataclass(frozen=True, slots=True)
class Run:
    """Persisted background **Run** with status, progress, timestamps, and errors."""

    id: int
    kind: str
    status: RunStatus
    completed: int
    total: int
    error: str | None
    config: Mapping[str, Any]
    rubric_version_id: int | None
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    result: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if self.result is not None:
            object.__setattr__(self, "result", _freeze(self.result))

    @property
    def fraction_complete(self) -> float:
        """Return completed work as a fraction from 0 to 1."""
        if self.total <= 0:
            return 1.0 if self.status == RunStatus.COMPLETED else 0.0
        return self.completed / self.total

    @property
    def is_terminal(self) -> bool:
        """Return whether the Run has finished, successfully or not."""
        return self.status in (RunStatus.COMPLETED, RunStatus.FAILED)


def clean_text(value: object, *, field: str, error: type[TrainingError]) -> str:
    if not isinstance(value, str):
        raise error(f"{field} must be a string, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise error(f"{field} must not be empty.")
    return cleaned


def _clean_rubric_text(value: object, *, field: str) -> str:
    return clean_text(value, field=f"Rubric dimension {field}", error=RubricValidationError)


def _clean_triage_text(value: object, *, field: str) -> str:
    return clean_text(value, field=field, error=TriageValidationError)


@dataclass(frozen=True, slots=True)
class _DimensionSequenceMessages:
    missing: str
    empty: str
    wrong_type: str


def _validate_dimension_sequence[T](
    dimensions: object,
    *,
    item_type: type[T],
    error: type[TrainingError],
    messages: _DimensionSequenceMessages,
) -> tuple[T, ...]:
    if isinstance(dimensions, str | bytes) or not isinstance(dimensions, Iterable):
        raise error(messages.missing)
    items = tuple(cast("Iterable[object]", dimensions))
    if not items:
        raise error(messages.empty)
    if any(not isinstance(item, item_type) for item in items):
        raise error(messages.wrong_type)
    return cast("tuple[T, ...]", items)


def ensure_unique_names(names: Iterable[str], *, label: str, error: type[TrainingError]) -> None:
    seen: dict[str, str] = {}
    for name in names:
        key = name.casefold()
        previous = seen.get(key)
        if previous is not None:
            raise error(f"{label} {name!r} duplicates {previous!r}.")
        seen[key] = name


@dataclass(frozen=True, slots=True)
class RubricDimension:
    """One named quality dimension with a descriptor and 1-10 anchors.

    ``anchors`` is ordered from score 1 to score 10 and always contains exactly
    :data:`ANCHOR_COUNT` non-empty strings.
    """

    name: str
    descriptor: str
    anchors: tuple[str, ...]

    def __post_init__(self) -> None:
        name = _clean_rubric_text(self.name, field="name")
        descriptor = _clean_rubric_text(self.descriptor, field="descriptor")
        raw_anchors = tuple(self.anchors)
        if len(raw_anchors) != ANCHOR_COUNT:
            raise RubricValidationError(
                f"Rubric dimension {name!r} must define exactly {ANCHOR_COUNT} anchors (scores {MIN_SCORE}-{MAX_SCORE}); got {len(raw_anchors)}."
            )
        anchors = tuple(_clean_rubric_text(anchor, field=f"anchor {score}") for score, anchor in enumerate(raw_anchors, start=MIN_SCORE))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "descriptor", descriptor)
        object.__setattr__(self, "anchors", anchors)


def validate_dimensions(dimensions: object) -> tuple[RubricDimension, ...]:
    """Validate a complete Rubric dimension list and return an immutable tuple."""
    items = _validate_dimension_sequence(
        dimensions,
        item_type=RubricDimension,
        error=RubricValidationError,
        messages=_DimensionSequenceMessages(
            missing="A Rubric Version must provide a list of quality dimensions.",
            empty="A Rubric Version must define at least one quality dimension.",
            wrong_type="Rubric dimensions must be RubricDimension instances.",
        ),
    )
    ensure_unique_names(
        (dimension.name for dimension in items),
        label="Rubric dimension name",
        error=RubricValidationError,
    )
    return items


@dataclass(frozen=True, slots=True)
class RubricVersion:
    """An immutable snapshot of a **Rubric** and its quality dimensions."""

    id: int
    version_number: int
    dimensions: tuple[RubricDimension, ...]
    is_active: bool
    created_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "dimensions", validate_dimensions(self.dimensions))


def normalize_item_type(value: object) -> str:
    """Normalize an **Item Type** label to lowercase snake_case."""
    if not isinstance(value, str):
        raise TriageValidationError(f"Item Type must be a string, got {type(value).__name__}.")
    normalized = "_".join(value.strip().casefold().replace("-", " ").replace("_", " ").split())
    if not normalized:
        raise TriageValidationError("Item Type must not be empty.")
    return normalized


def expected_writing_form(item_type: str) -> str | None:
    """Return the expected writing form for an **Item Type**, or ``None`` when none is defined."""
    return EXPECTED_WRITING_FORMS.get(normalize_item_type(item_type))


@dataclass(frozen=True, slots=True)
class TriageItem:
    """A **Project Board Item** submitted to the **Triage** workbench."""

    title: str
    description: str
    item_type: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "title", _clean_triage_text(self.title, field="Triage title"))
        object.__setattr__(self, "description", _clean_triage_text(self.description, field="Triage description"))
        object.__setattr__(self, "item_type", normalize_item_type(self.item_type))


def _clean_scored_dimension_fields(
    *,
    name: object,
    score: object,
    feedback: object,
    label: str,
    error: type[TrainingError],
) -> tuple[str, str]:
    cleaned_name = clean_text(name, field=f"{label} dimension name", error=error)
    if isinstance(score, bool) or not isinstance(score, int):
        raise error(f"{label} score for {cleaned_name!r} must be an integer from {MIN_SCORE} to {MAX_SCORE}.")
    if not MIN_SCORE <= score <= MAX_SCORE:
        raise error(f"{label} score for {cleaned_name!r} must be between {MIN_SCORE} and {MAX_SCORE}, got {score}.")
    if not isinstance(feedback, str):
        raise error(f"{label} feedback for {cleaned_name!r} must be a string, got {type(feedback).__name__}.")
    return cleaned_name, feedback.strip()


def _validate_dimension_results[T](
    dimensions: object,
    *,
    result_type: type[T],
    label: str,
    error: type[TrainingError],
) -> tuple[T, ...]:
    results = _validate_dimension_sequence(
        dimensions,
        item_type=result_type,
        error=error,
        messages=_DimensionSequenceMessages(
            missing=f"A {label} result must provide a list of dimension results.",
            empty=f"A {label} result must include at least one dimension result.",
            wrong_type=f"{label} dimension results must be {result_type.__name__} instances.",
        ),
    )
    ensure_unique_names(
        (cast("Any", result).name for result in results),
        label=f"{label} dimension result",
        error=error,
    )
    return results


@dataclass(frozen=True, slots=True)
class TriageDimensionResult:
    """One **Rubric** dimension's **Triage** score and feedback."""

    name: str
    score: int
    feedback: str

    def __post_init__(self) -> None:
        name, feedback = _clean_scored_dimension_fields(
            name=self.name,
            score=self.score,
            feedback=self.feedback,
            label="Triage",
            error=TriageValidationError,
        )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "feedback", feedback)


def _validate_triage_dimensions(dimensions: object) -> tuple[TriageDimensionResult, ...]:
    return _validate_dimension_results(
        dimensions,
        result_type=TriageDimensionResult,
        label="Triage",
        error=TriageValidationError,
    )


class QualityBand(StrEnum):
    """Aggregate quality band derived from a **Grading** aggregate score."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


def quality_band_for(score: float) -> QualityBand:
    """Map an aggregate 1-10 score into a low, medium, or high quality band."""
    if score < LOW_BAND_EXCLUSIVE_UPPER_BOUND:
        return QualityBand.LOW
    if score < MEDIUM_BAND_EXCLUSIVE_UPPER_BOUND:
        return QualityBand.MEDIUM
    return QualityBand.HIGH


def _validate_format_adherence(value: object, *, error: type[TrainingError] = TriageValidationError) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise error(f"Format Adherence must be true, false, or null, got {type(value).__name__}.")
    return value


@dataclass(frozen=True, slots=True)
class TriageEvaluation:
    """A **Triager**'s evaluation of a **Project Board Item** before it is persisted."""

    dimensions: tuple[TriageDimensionResult, ...]
    format_adherence: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dimensions", _validate_triage_dimensions(self.dimensions))
        object.__setattr__(self, "format_adherence", _validate_format_adherence(self.format_adherence))


@dataclass(frozen=True, slots=True)
class TriageResult:
    """Persisted result of a **Triager** evaluating a **Project Board Item**."""

    id: int
    title: str
    description: str
    item_type: str
    rubric_version_id: int
    artifact_ref: str
    dimensions: tuple[TriageDimensionResult, ...]
    format_adherence: bool | None
    created_at: datetime

    def __post_init__(self) -> None:
        item = TriageItem(title=self.title, description=self.description, item_type=self.item_type)
        evaluation = TriageEvaluation(dimensions=self.dimensions, format_adherence=self.format_adherence)
        object.__setattr__(self, "title", item.title)
        object.__setattr__(self, "description", item.description)
        object.__setattr__(self, "item_type", item.item_type)
        object.__setattr__(self, "artifact_ref", _clean_triage_text(self.artifact_ref, field="Triage artifact reference"))
        object.__setattr__(self, "dimensions", evaluation.dimensions)
        object.__setattr__(self, "format_adherence", evaluation.format_adherence)

    @property
    def aggregate_score(self) -> float:
        """Return the temporary unweighted mean of the dimension scores."""
        return sum(result.score for result in self.dimensions) / len(self.dimensions)


def _align_evaluation_to_rubric[T](  # noqa: PLR0913 - alignment needs the dimensions, item type, rubric, and wording inputs
    dimensions: tuple[T, ...],
    format_adherence: bool | None,
    *,
    item_type: str,
    rubric_version: RubricVersion,
    subject: str,
    rubric_phrase: str,
) -> tuple[tuple[T, ...], bool | None]:
    expected_names = tuple(dimension.name for dimension in rubric_version.dimensions)
    by_name = {cast("Any", result).name: result for result in dimensions}
    if len(by_name) != len(dimensions) or set(by_name) != set(expected_names):
        raise LLMResponseError(f"{subject} must return one result for each {rubric_phrase} dimension.")
    has_expected_form = expected_writing_form(item_type) is not None
    if has_expected_form and format_adherence is None:
        raise LLMResponseError(f"{subject} did not return a Format Adherence diagnostic for Item Type {item_type!r}.")
    if not has_expected_form and format_adherence is not None:
        raise LLMResponseError(f"{subject} returned a Format Adherence diagnostic for Item Type {item_type!r}, which has no expected writing form.")
    return tuple(by_name[name] for name in expected_names), format_adherence


def validate_evaluation_against_rubric(
    evaluation: TriageEvaluation,
    *,
    item: TriageItem,
    rubric_version: RubricVersion,
) -> TriageEvaluation:
    """Align and validate a **Triager** evaluation against a **Rubric Version** and item."""
    dimensions, format_adherence = _align_evaluation_to_rubric(
        evaluation.dimensions,
        evaluation.format_adherence,
        item_type=item.item_type,
        rubric_version=rubric_version,
        subject="The Triager",
        rubric_phrase="active Rubric Version",
    )
    return TriageEvaluation(dimensions=dimensions, format_adherence=format_adherence)


@dataclass(frozen=True, slots=True)
class GradingDimensionResult:
    """One **Rubric** dimension's **Grading** score and feedback."""

    name: str
    score: int
    feedback: str

    def __post_init__(self) -> None:
        name, feedback = _clean_scored_dimension_fields(
            name=self.name,
            score=self.score,
            feedback=self.feedback,
            label="Grading",
            error=GradingValidationError,
        )
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "feedback", feedback)


def _validate_grading_dimensions(dimensions: object) -> tuple[GradingDimensionResult, ...]:
    return _validate_dimension_results(
        dimensions,
        result_type=GradingDimensionResult,
        label="Grading",
        error=GradingValidationError,
    )


@dataclass(frozen=True, slots=True)
class GradingEvaluation:
    """The strong model's **Grading** evaluation of a **Project Board Item** before it is persisted."""

    dimensions: tuple[GradingDimensionResult, ...]
    format_adherence: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "dimensions", _validate_grading_dimensions(self.dimensions))
        object.__setattr__(self, "format_adherence", _validate_format_adherence(self.format_adherence, error=GradingValidationError))


@dataclass(frozen=True, slots=True)
class GradingResult:
    """Persisted independent **Grading** result for one **Project Board Item**."""

    id: int
    item_id: int
    rubric_version_id: int
    grading_run_id: int | None
    dimensions: tuple[GradingDimensionResult, ...]
    format_adherence: bool | None
    created_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "dimensions", _validate_grading_dimensions(self.dimensions))
        object.__setattr__(self, "format_adherence", _validate_format_adherence(self.format_adherence, error=GradingValidationError))

    @property
    def aggregate_score(self) -> float:
        """Return the unweighted mean of the dimension scores."""
        return sum(result.score for result in self.dimensions) / len(self.dimensions)


def validate_grading_evaluation_against_rubric(
    evaluation: GradingEvaluation,
    *,
    item_type: str,
    rubric_version: RubricVersion,
) -> GradingEvaluation:
    """Align and validate a **Grading** evaluation against a **Rubric Version** and **Item Type**."""
    dimensions, format_adherence = _align_evaluation_to_rubric(
        evaluation.dimensions,
        evaluation.format_adherence,
        item_type=item_type,
        rubric_version=rubric_version,
        subject="The strong Grading model",
        rubric_phrase="Rubric Version",
    )
    return GradingEvaluation(dimensions=dimensions, format_adherence=format_adherence)


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """A graded **Synthetic Project Board Item** in the shared **Dataset**."""

    item: ProjectBoardItem
    grading: GradingResult

    @property
    def item_id(self) -> int:
        """Return the persisted **Project Board Item** id."""
        return self.item.id

    @property
    def item_type(self) -> str:
        """Return the **Item Type** of the underlying **Project Board Item**."""
        return self.item.item_type

    @property
    def is_format_adherence_failure(self) -> bool:
        """Return whether the independent **Grading** failed its **Format Adherence** diagnostic."""
        return self.grading.format_adherence is False

    @property
    def aggregate_target(self) -> float | None:
        """Return the requested aggregate target, when the item has a **Quality Profile**."""
        profile = self.item.target_quality_profile
        return None if profile is None else profile.aggregate_target

    @property
    def aggregate_grade(self) -> float:
        """Return the independent **Grading** aggregate score."""
        return self.grading.aggregate_score

    @property
    def quality_band(self) -> QualityBand:
        """Return the aggregate quality band derived from the independent grade."""
        return quality_band_for(self.aggregate_grade)

    @property
    def target_grade_delta(self) -> float | None:
        """Return the independent grade aggregate minus the requested aggregate target."""
        target = self.aggregate_target
        return None if target is None else self.aggregate_grade - target

    def has_target_grade_disagreement(self, *, tolerance: float = DEFAULT_TARGET_GRADE_TOLERANCE) -> bool | None:
        """Return whether the grade differs from the requested target by more than ``tolerance``."""
        delta = self.target_grade_delta
        return None if delta is None else abs(delta) > tolerance


def _freeze(value: object) -> object:
    """Recursively convert mutable containers into immutable equivalents."""
    if isinstance(value, Mapping):
        return MappingProxyType({key: _freeze(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(_freeze(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(_freeze(item) for item in value)
    return value


@dataclass(frozen=True, slots=True)
class SplitMembership:
    """Resolved train, validation, and test item IDs for one **Experiment**."""

    train_item_ids: tuple[int, ...] = ()
    validation_item_ids: tuple[int, ...] = ()
    test_item_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "train_item_ids", tuple(self.train_item_ids))
        object.__setattr__(self, "validation_item_ids", tuple(self.validation_item_ids))
        object.__setattr__(self, "test_item_ids", tuple(self.test_item_ids))

    @property
    def all_item_ids(self) -> tuple[int, ...]:
        """Return all resolved item IDs across the three splits."""
        return self.train_item_ids + self.validation_item_ids + self.test_item_ids

    @property
    def signature(self) -> str:
        """Return a canonical representation of the resolved split membership."""
        return "|".join(
            f"{name}:{','.join(str(item_id) for item_id in ids)}"
            for name, ids in (
                ("train", self.train_item_ids),
                ("validation", self.validation_item_ids),
                ("test", self.test_item_ids),
            )
        )

    def has_same_split(self, other: SplitMembership) -> bool:
        """Return whether two split memberships are identical."""
        return self.signature == other.signature


@dataclass(frozen=True, slots=True)
class SelectionRun:
    """Persisted result of one **Selection Strategy** run over the shared **Dataset**."""

    id: int
    strategy: str
    criteria: Mapping[str, Any]
    seed: int
    considered_item_ids: tuple[int, ...]
    selected_item_ids: tuple[int, ...]
    created_at: datetime

    def __post_init__(self) -> None:
        object.__setattr__(self, "criteria", _freeze(self.criteria))
        object.__setattr__(self, "considered_item_ids", tuple(self.considered_item_ids))
        object.__setattr__(self, "selected_item_ids", tuple(self.selected_item_ids))


@dataclass(frozen=True, slots=True)
class Experiment:
    """Immutable **Experiment** with resolved selection criteria and split membership."""

    id: int
    name: str | None
    selection_run_id: int | None
    selection_criteria: Mapping[str, Any]
    split_criteria: Mapping[str, Any]
    seed: int
    optimizer_settings: Mapping[str, Any]
    split: SplitMembership
    metrics: Mapping[str, Any]
    triager_artifact: str | None
    created_at: datetime
    triager_program: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "selection_criteria", _freeze(self.selection_criteria))
        object.__setattr__(self, "split_criteria", _freeze(self.split_criteria))
        object.__setattr__(self, "optimizer_settings", _freeze(self.optimizer_settings))
        object.__setattr__(self, "metrics", _freeze(self.metrics))
        if self.triager_program is not None:
            object.__setattr__(self, "triager_program", _freeze(self.triager_program))
        if not isinstance(self.split, SplitMembership):
            raise TypeError("Experiment split must be a SplitMembership.")

    @property
    def train_item_ids(self) -> tuple[int, ...]:
        """Return the resolved train item IDs."""
        return self.split.train_item_ids

    @property
    def validation_item_ids(self) -> tuple[int, ...]:
        """Return the resolved validation item IDs."""
        return self.split.validation_item_ids

    @property
    def test_item_ids(self) -> tuple[int, ...]:
        """Return the resolved test item IDs."""
        return self.split.test_item_ids

    @property
    def all_item_ids(self) -> tuple[int, ...]:
        """Return all resolved item IDs across the three splits."""
        return self.split.all_item_ids

    @property
    def split_signature(self) -> str:
        """Return a canonical representation of the resolved split membership."""
        return self.split.signature

    def has_same_split(self, other: Experiment) -> bool:
        """Return whether two **Experiments** resolve the exact same split membership."""
        return self.split.has_same_split(other.split)


def utc_now() -> datetime:
    """Return the current UTC timestamp used by persisted records."""
    return datetime.now(UTC)
