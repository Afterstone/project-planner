"""Domain models for the synthetic training vertical."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any, cast

from project_planner.training.errors import RubricValidationError

__all__ = [
    "ANCHOR_COUNT",
    "MAX_SCORE",
    "MIN_SCORE",
    "ProjectBoardItem",
    "Provenance",
    "RubricDimension",
    "RubricVersion",
    "validate_dimensions",
]

ANCHOR_COUNT = 10
MIN_SCORE = 1
MAX_SCORE = 10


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


@dataclass(frozen=True, slots=True)
class ProjectBoardItem:
    """A persisted **Project Board Item** with its **Provenance**."""

    id: int
    item_type: str
    title: str
    description: str
    provenance: Provenance
    provenance_metadata: dict[str, Any]
    rubric_version_id: int | None
    created_at: datetime


def utc_now() -> datetime:
    """Return the current UTC timestamp used by persisted records."""
    return datetime.now(UTC)
