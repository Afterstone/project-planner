"""Domain models for the synthetic training vertical."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, cast

from project_planner.training.errors import GenerationValidationError, RubricValidationError

__all__ = [
    "ANCHOR_COUNT",
    "ITEM_TYPE_DEFINITIONS",
    "MAX_SCORE",
    "MIN_SCORE",
    "GenerationTarget",
    "ItemType",
    "ItemTypeDefinition",
    "Provenance",
    "QualityProfile",
    "RubricDimension",
    "RubricVersion",
    "Run",
    "RunKind",
    "RunStatus",
    "SyntheticProjectBoardItem",
    "unpack_pair",
    "validate_dimensions",
]

ANCHOR_COUNT = 10
MIN_SCORE = 1
MAX_SCORE = 10
_PAIR_LENGTH = 2


class Provenance(StrEnum):
    """Whether a **Project Board Item** came from GitHub or was model-generated."""

    REAL = "real"
    SYNTHETIC = "synthetic"


class ItemType(StrEnum):
    """The kind of **Project Board Item** a generation target asks for."""

    USER_STORY = "user_story"
    BUG = "bug"
    INCIDENT = "incident"
    CHANGE_REQUEST = "change_request"
    ISSUE = "issue"

    @classmethod
    def parse(cls, value: object) -> ItemType:
        """Return the matching **Item Type**, raising a readable error for unknown values."""
        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            try:
                return cls(value)
            except ValueError:
                pass
        supported = ", ".join(member.value for member in cls)
        raise GenerationValidationError(f"Unknown Item Type {value!r}. Expected one of: {supported}.")


@dataclass(frozen=True, slots=True)
class ItemTypeDefinition:
    """Display label and expected writing form for one **Item Type**."""

    label: str
    writing_form: str


ITEM_TYPE_DEFINITIONS: dict[ItemType, ItemTypeDefinition] = {
    ItemType.USER_STORY: ItemTypeDefinition(
        label="User story",
        writing_form='User Story: write the description as "As a [user], I want [goal] so that [reason]", optionally followed by additional information.',
    ),
    ItemType.BUG: ItemTypeDefinition(
        label="Bug",
        writing_form="Bug report: describe the observed behaviour, expected behaviour, and steps to reproduce.",
    ),
    ItemType.INCIDENT: ItemTypeDefinition(
        label="Incident",
        writing_form="Incident report: describe the impact, timeline, and current status.",
    ),
    ItemType.CHANGE_REQUEST: ItemTypeDefinition(
        label="Change request",
        writing_form="Change request: describe the requested change, rationale, and scope.",
    ),
    ItemType.ISSUE: ItemTypeDefinition(
        label="Issue",
        writing_form="Issue: describe the problem, context, and expected outcome.",
    ),
}
if set(ITEM_TYPE_DEFINITIONS) != set(ItemType):
    raise RuntimeError("ITEM_TYPE_DEFINITIONS must define every ItemType exactly once.")


class RunStatus(StrEnum):
    """Lifecycle status of a persisted background **Run**."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"


class RunKind(StrEnum):
    """Kind of pipeline operation a persisted background **Run** executes."""

    GENERATION = "generation"


TERMINAL_RUN_STATUSES = frozenset({RunStatus.COMPLETED, RunStatus.FAILED})


def unpack_pair(value: object, *, message: str) -> tuple[Any, Any]:
    """Unpack a two-element tuple or list, raising ``message`` for any other shape."""
    if not isinstance(value, tuple | list) or len(value) != _PAIR_LENGTH:
        raise GenerationValidationError(message)
    first, second = value
    return first, second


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


@dataclass(frozen=True, slots=True)
class QualityProfile:
    """A generation target with a 1-10 score per **Rubric** dimension."""

    scores: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        if isinstance(self.scores, str | bytes) or not isinstance(self.scores, Iterable):
            raise GenerationValidationError("A Quality Profile must provide target scores for at least one quality dimension.")
        raw_scores = tuple(cast("Iterable[object]", self.scores))
        if not raw_scores:
            raise GenerationValidationError("A Quality Profile must define target scores for at least one quality dimension.")
        normalized: list[tuple[str, int]] = []
        seen: dict[str, str] = {}
        for item in raw_scores:
            name, score = unpack_pair(item, message="Quality Profile target scores must be (dimension name, score) pairs.")
            if not isinstance(name, str) or not name.strip():
                raise GenerationValidationError("Quality Profile dimension name must not be empty.")
            cleaned_name = name.strip()
            key = cleaned_name.casefold()
            previous = seen.get(key)
            if previous is not None:
                raise GenerationValidationError(f"Quality Profile dimension name {cleaned_name!r} duplicates {previous!r}.")
            if isinstance(score, bool) or not isinstance(score, int) or not MIN_SCORE <= score <= MAX_SCORE:
                raise GenerationValidationError(f"Quality Profile target score for {cleaned_name!r} must be an integer between {MIN_SCORE} and {MAX_SCORE}.")
            seen[key] = cleaned_name
            normalized.append((cleaned_name, score))
        object.__setattr__(self, "scores", tuple(normalized))

    @classmethod
    def from_mapping(cls, scores: Mapping[str, int]) -> QualityProfile:
        """Build a Quality Profile from a dimension-to-score mapping."""
        return cls(tuple(scores.items()))

    @property
    def target_scores(self) -> dict[str, int]:
        """Return the per-dimension target scores in rubric order."""
        return dict(self.scores)

    @property
    def aggregate_target(self) -> float:
        """Return the unweighted mean of the per-dimension target scores."""
        return sum(score for _, score in self.scores) / len(self.scores)


@dataclass(frozen=True, slots=True)
class GenerationTarget:
    """One sampled target for generating a **Synthetic Project Board Item**."""

    quality_profile: QualityProfile
    item_type: ItemType
    topic: str

    def __post_init__(self) -> None:
        if not isinstance(self.quality_profile, QualityProfile):
            raise GenerationValidationError("A generation target requires a Quality Profile.")
        if not isinstance(self.item_type, ItemType):
            raise GenerationValidationError("A generation target requires an Item Type.")
        if not isinstance(self.topic, str) or not self.topic.strip():
            raise GenerationValidationError("A generation target requires a non-empty topic.")
        object.__setattr__(self, "topic", self.topic.strip())


@dataclass(frozen=True, slots=True)
class Run:
    """A persisted background **Run** with progress, timestamps, and readable errors."""

    id: int
    kind: RunKind
    status: RunStatus
    total: int
    completed: int
    error: str | None
    rubric_version_id: int
    sampling_config: dict[str, Any]
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @property
    def progress(self) -> float:
        """Return completed work as a fraction of the total work."""
        return 0.0 if self.total <= 0 else self.completed / self.total


@dataclass(frozen=True, slots=True)
class SyntheticProjectBoardItem:
    """A model-generated **Project Board Item** with its target profile and **Provenance**."""

    id: int
    item_type: ItemType
    title: str
    description: str
    rubric_version_id: int
    target_profile: QualityProfile
    provenance: Provenance
    provenance_metadata: dict[str, Any]
    run_id: int | None
    created_at: datetime


def utc_now() -> datetime:
    """Return the current UTC timestamp used by persisted records."""
    return datetime.now(UTC)
