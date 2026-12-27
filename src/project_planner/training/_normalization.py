"""Shared iterable normalization helpers for training configuration."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from typing import cast

__all__ = ["normalize_iterable"]


def normalize_iterable[T](  # noqa: PLR0913 - shared validation helper exposes independent options
    raw: object,
    *,
    error_type: type[Exception],
    not_iterable_message: str,
    normalize: Callable[[object], T],
    dedupe: bool = True,
    empty_message: str | None = None,
) -> tuple[T, ...] | None:
    """Validate and normalize an optional iterable into an immutable tuple."""
    if raw is None:
        return None
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise error_type(not_iterable_message)
    values: list[T] = []
    for value in cast("Iterable[object]", raw):
        normalized = normalize(value)
        if not dedupe or normalized not in values:
            values.append(normalized)
    if not values and empty_message is not None:
        raise error_type(empty_message)
    return tuple(values)
