"""Shared decoding helpers for LLM predictions returned to quality review and refinement."""

from __future__ import annotations

from collections.abc import Mapping

__all__ = [
    "LLMResponseError",
    "coerce_bool",
    "coerce_score",
    "require_fields",
]


class LLMResponseError(RuntimeError):
    """Raised when the LLM returns output that cannot be decoded into a usable result."""


def _field(prediction: object, name: str) -> object:
    if isinstance(prediction, Mapping):
        return prediction.get(name)
    return getattr(prediction, name, None)


def require_fields(prediction: object, *names: str) -> tuple[object, ...]:
    """Return the requested prediction fields, raising if any are missing or ``None``."""
    values = tuple(_field(prediction, name) for name in names)
    missing = [name for name, value in zip(names, values, strict=True) if value is None]
    if missing:
        raise LLMResponseError(f"The LLM returned an incomplete response; missing: {', '.join(missing)}.")
    return values


def coerce_bool(raw: object, *, field_name: str) -> bool:
    """Decode a boolean field the LLM may have returned as a bool or a spelled-out string."""
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().casefold()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    raise LLMResponseError(f"The LLM returned an invalid {field_name} value: {raw!r}.")


def coerce_score(raw: object, *, minimum: int, maximum: int) -> int:
    """Decode an integer score, rejecting booleans and clamping to the caller's bounds."""
    if isinstance(raw, bool):
        raise LLMResponseError(f"The LLM returned an invalid score: {raw!r}.")
    if isinstance(raw, int):
        score = raw
    elif isinstance(raw, str):
        try:
            score = int(raw.strip())
        except ValueError as exc:
            raise LLMResponseError(f"The LLM returned an invalid score: {raw!r}.") from exc
    else:
        raise LLMResponseError(f"The LLM returned an invalid score: {raw!r}.")
    return max(minimum, min(maximum, score))
