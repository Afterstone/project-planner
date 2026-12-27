"""Shared builders for Rubric Dimension test data."""

from __future__ import annotations

from project_planner.training import ANCHOR_COUNT, MIN_SCORE, RubricDimension


def anchors(prefix: str) -> tuple[str, ...]:
    """Return the ten ordered anchor texts for a Rubric Dimension."""
    return tuple(f"{prefix} anchor {score}" for score in range(MIN_SCORE, MIN_SCORE + ANCHOR_COUNT))


def dimension(name: str = "Clarity", *, descriptor: str | None = None, prefix: str | None = None) -> RubricDimension:
    """Build a valid Rubric Dimension with ten anchors."""
    return RubricDimension(
        name=name,
        descriptor=descriptor or f"{name} descriptor",
        anchors=anchors(prefix or name),
    )


def dimension_payload(name: str = "Clarity", *, descriptor: str | None = None, prefix: str | None = None) -> dict[str, object]:
    """Build a JSON-compatible payload for a valid Rubric Dimension."""
    value = dimension(name, descriptor=descriptor, prefix=prefix)
    return {"name": value.name, "descriptor": value.descriptor, "anchors": list(value.anchors)}
