"""Domain errors for the synthetic training vertical."""

from __future__ import annotations

__all__ = [
    "GenerationValidationError",
    "GradingValidationError",
    "NoActiveRubricVersionError",
    "RubricValidationError",
    "RubricVersionNotFoundError",
    "RunNotFoundError",
    "TrainingError",
    "TriageResultNotFoundError",
    "TriageValidationError",
]


class TrainingError(RuntimeError):
    """Base error raised by the synthetic training vertical."""


class GenerationValidationError(TrainingError):
    """Raised when generation sampling settings or model output are invalid."""


class GradingValidationError(TrainingError):
    """Raised when Grading results or Dataset filters are invalid."""


class RunNotFoundError(TrainingError):
    """Raised when a persisted **Run** is requested but does not exist."""


class RubricValidationError(TrainingError):
    """Raised when Rubric Version content is malformed or cannot be saved."""


class RubricVersionNotFoundError(TrainingError):
    """Raised when a Rubric Version is requested but does not exist."""


class NoActiveRubricVersionError(TrainingError):
    """Raised when a Triage is requested without an active Rubric Version."""


class TriageValidationError(TrainingError):
    """Raised when Triage input or a Triager result is malformed."""


class TriageResultNotFoundError(TrainingError):
    """Raised when a Triage result is requested but does not exist."""
