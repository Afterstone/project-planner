"""Domain errors for the synthetic training vertical."""

from __future__ import annotations

__all__ = [
    "ExperimentNotFoundError",
    "ExperimentValidationError",
    "GenerationValidationError",
    "GradingValidationError",
    "NoActiveRubricVersionError",
    "OptimizationValidationError",
    "RubricValidationError",
    "RubricVersionNotFoundError",
    "RunNotFoundError",
    "SelectionRunNotFoundError",
    "SelectionValidationError",
    "TrainingError",
    "TriageResultNotFoundError",
    "TriageValidationError",
    "TriagerArtifactMismatchError",
    "TriagerArtifactNotFoundError",
    "TriagerArtifactValidationError",
]


class TrainingError(RuntimeError):
    """Base error raised by the synthetic training vertical."""


class GenerationValidationError(TrainingError):
    """Raised when generation sampling settings or model output are invalid."""


class GradingValidationError(TrainingError):
    """Raised when Grading results or Dataset filters are invalid."""


class SelectionValidationError(TrainingError):
    """Raised when Selection Strategy criteria are invalid."""


class ExperimentValidationError(TrainingError):
    """Raised when Experiment configuration or split criteria are invalid."""


class OptimizationValidationError(TrainingError):
    """Raised when optimizer settings, training splits, or artifacts are invalid."""


class TriagerArtifactNotFoundError(TrainingError):
    """Raised when an optimized Triager artifact is requested but does not exist."""


class RunNotFoundError(TrainingError):
    """Raised when a persisted **Run** is requested but does not exist."""


class SelectionRunNotFoundError(TrainingError):
    """Raised when a persisted selection run is requested but does not exist."""


class ExperimentNotFoundError(TrainingError):
    """Raised when an **Experiment** is requested but does not exist."""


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


class TriagerArtifactValidationError(TrainingError):
    """Raised when a selected Triager artifact reference is malformed or unknown."""


class TriagerArtifactMismatchError(TrainingError):
    """Raised when a selected optimized Triager artifact was trained for another Rubric Version."""
