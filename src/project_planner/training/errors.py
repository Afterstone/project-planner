"""Domain errors for the synthetic training vertical."""

from __future__ import annotations

__all__ = [
    "GenerationValidationError",
    "RubricValidationError",
    "RubricVersionNotFoundError",
    "RunNotFoundError",
    "TrainingError",
]


class TrainingError(RuntimeError):
    """Base error raised by the synthetic training vertical."""


class RubricValidationError(TrainingError):
    """Raised when Rubric Version content is malformed or cannot be saved."""


class RubricVersionNotFoundError(TrainingError):
    """Raised when a Rubric Version is requested but does not exist."""


class GenerationValidationError(TrainingError):
    """Raised when a generation request or sampled target is invalid."""


class RunNotFoundError(TrainingError):
    """Raised when a persisted **Run** is requested but does not exist."""
