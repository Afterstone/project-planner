"""Domain models for the synthetic training vertical."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from types import MappingProxyType
from typing import cast

from project_planner.training.errors import RubricValidationError, TriageValidationError

__all__ = [
    "ANCHOR_COUNT",
    "BASELINE_TRIAGER_ARTIFACT",
    "EXPECTED_WRITING_FORMS",
    "ITEM_TYPES",
    "MAX_SCORE",
    "MIN_SCORE",
    "Provenance",
    "RubricDimension",
    "RubricVersion",
    "TriageDimensionResult",
    "TriageEvaluation",
    "TriageItem",
    "TriageResult",
    "expected_writing_form",
    "normalize_item_type",
    "validate_dimensions",
]

ANCHOR_COUNT = 10
MIN_SCORE = 1
MAX_SCORE = 10
BASELINE_TRIAGER_ARTIFACT = "baseline"
ITEM_TYPES: tuple[str, ...] = ("user_story", "bug", "incident", "change_request", "issue")
EXPECTED_WRITING_FORMS: Mapping[str, str] = MappingProxyType({"user_story": "User Story"})


class Provenance(StrEnum):
    """Whether a **Project Board Item** came from GitHub or was model-generated."""

    REAL = "real"
    SYNTHETIC = "synthetic"


def _clean_text(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise RubricValidationError(f"Rubric dimension {field} must be a string, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise RubricValidationError(f"Rubric dimension {field} must not be empty.")
    return cleaned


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
        name = _clean_text(self.name, field="name")
        descriptor = _clean_text(self.descriptor, field="descriptor")
        raw_anchors = tuple(self.anchors)
        if len(raw_anchors) != ANCHOR_COUNT:
            raise RubricValidationError(
                f"Rubric dimension {name!r} must define exactly {ANCHOR_COUNT} anchors (scores {MIN_SCORE}-{MAX_SCORE}); got {len(raw_anchors)}."
            )
        anchors = tuple(_clean_text(anchor, field=f"anchor {score}") for score, anchor in enumerate(raw_anchors, start=MIN_SCORE))
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "descriptor", descriptor)
        object.__setattr__(self, "anchors", anchors)


def validate_dimensions(dimensions: object) -> tuple[RubricDimension, ...]:
    """Validate a complete Rubric dimension list and return an immutable tuple."""
    if isinstance(dimensions, str | bytes) or not isinstance(dimensions, Iterable):
        raise RubricValidationError("A Rubric Version must provide a list of quality dimensions.")
    items = tuple(cast("Iterable[object]", dimensions))
    if not items:
        raise RubricValidationError("A Rubric Version must define at least one quality dimension.")
    if any(not isinstance(item, RubricDimension) for item in items):
        raise RubricValidationError("Rubric dimensions must be RubricDimension instances.")
    dimensions_tuple = cast("tuple[RubricDimension, ...]", items)
    seen: dict[str, str] = {}
    for dimension in dimensions_tuple:
        key = dimension.name.casefold()
        previous = seen.get(key)
        if previous is not None:
            raise RubricValidationError(f"Rubric dimension name {dimension.name!r} duplicates {previous!r}.")
        seen[key] = dimension.name
    return dimensions_tuple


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


def _clean_required_text(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise TriageValidationError(f"{field} must be a string, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise TriageValidationError(f"{field} must not be empty.")
    return cleaned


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
        object.__setattr__(self, "title", _clean_required_text(self.title, field="Triage title"))
        object.__setattr__(self, "description", _clean_required_text(self.description, field="Triage description"))
        object.__setattr__(self, "item_type", normalize_item_type(self.item_type))


@dataclass(frozen=True, slots=True)
class TriageDimensionResult:
    """One **Rubric** dimension's **Triage** score and feedback."""

    name: str
    score: int
    feedback: str

    def __post_init__(self) -> None:
        name = _clean_required_text(self.name, field="Triage dimension name")
        if isinstance(self.score, bool) or not isinstance(self.score, int):
            raise TriageValidationError(f"Triage score for {name!r} must be an integer from {MIN_SCORE} to {MAX_SCORE}.")
        if not MIN_SCORE <= self.score <= MAX_SCORE:
            raise TriageValidationError(f"Triage score for {name!r} must be between {MIN_SCORE} and {MAX_SCORE}, got {self.score}.")
        if not isinstance(self.feedback, str):
            raise TriageValidationError(f"Triage feedback for {name!r} must be a string, got {type(self.feedback).__name__}.")
        object.__setattr__(self, "name", name)
        object.__setattr__(self, "feedback", self.feedback.strip())


def _validate_triage_dimensions(dimensions: object) -> tuple[TriageDimensionResult, ...]:
    if isinstance(dimensions, str | bytes) or not isinstance(dimensions, Iterable):
        raise TriageValidationError("A Triage result must provide a list of dimension results.")
    items = tuple(cast("Iterable[object]", dimensions))
    if not items:
        raise TriageValidationError("A Triage result must include at least one dimension result.")
    if any(not isinstance(item, TriageDimensionResult) for item in items):
        raise TriageValidationError("Triage dimension results must be TriageDimensionResult instances.")
    results = cast("tuple[TriageDimensionResult, ...]", items)
    seen: dict[str, str] = {}
    for result in results:
        key = result.name.casefold()
        previous = seen.get(key)
        if previous is not None:
            raise TriageValidationError(f"Triage dimension result {result.name!r} duplicates {previous!r}.")
        seen[key] = result.name
    return results


def _validate_format_adherence(value: object) -> bool | None:
    if value is not None and not isinstance(value, bool):
        raise TriageValidationError(f"Format Adherence must be true, false, or null, got {type(value).__name__}.")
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
        object.__setattr__(self, "title", _clean_required_text(self.title, field="Triage title"))
        object.__setattr__(self, "description", _clean_required_text(self.description, field="Triage description"))
        object.__setattr__(self, "item_type", normalize_item_type(self.item_type))
        object.__setattr__(self, "artifact_ref", _clean_required_text(self.artifact_ref, field="Triage artifact reference"))
        object.__setattr__(self, "dimensions", _validate_triage_dimensions(self.dimensions))
        object.__setattr__(self, "format_adherence", _validate_format_adherence(self.format_adherence))

    @property
    def aggregate_score(self) -> float:
        """Return the temporary unweighted mean of the dimension scores."""
        return sum(result.score for result in self.dimensions) / len(self.dimensions)


def utc_now() -> datetime:
    """Return the current UTC timestamp used by persisted records."""
    return datetime.now(UTC)
