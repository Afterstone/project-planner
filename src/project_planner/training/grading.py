"""Strong-model **Grading** of persisted **Synthetic Project Board Items**."""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol, cast

import dspy

from project_planner.training.evaluation import (
    DimensionEvaluationSignature,
    DimensionPredictor,
    DimensionPredictorFactory,
    FormatAdherenceEvaluationSignature,
    FormatAdherencePredictor,
    dimension_instructions,
    evaluate_dimensions_in_parallel,
)
from project_planner.training.lazy import LazyValue
from project_planner.training.models import (
    GradingDimensionResult,
    GradingEvaluation,
    ProjectBoardItem,
    RubricDimension,
    RubricVersion,
    normalize_item_type,
)

__all__ = [
    "Grader",
    "GradingDimensionSignature",
    "GradingFormatAdherencePredictor",
    "GradingFormatAdherenceSignature",
    "GradingPredictor",
    "GradingPredictorFactory",
    "StrongGrader",
]

GradingPredictor = DimensionPredictor
GradingPredictorFactory = DimensionPredictorFactory
GradingFormatAdherencePredictor = FormatAdherencePredictor


class Grader(Protocol):
    """Collaborator that grades a **Project Board Item** against a **Rubric Version**."""

    def evaluate(self, item: ProjectBoardItem, rubric_version: RubricVersion) -> GradingEvaluation: ...


GradingDimensionSignature = DimensionEvaluationSignature
GradingFormatAdherenceSignature = FormatAdherenceEvaluationSignature


def _build_dimension_predictor(dimension: RubricDimension) -> GradingPredictor:
    signature = GradingDimensionSignature.with_instructions(dimension_instructions(dimension))
    return cast("GradingPredictor", dspy.Predict(signature))


def _build_format_predictor() -> GradingFormatAdherencePredictor:
    return cast("GradingFormatAdherencePredictor", dspy.Predict(GradingFormatAdherenceSignature))


class StrongGrader:
    """Independent per-dimension **Grading** using the strong-role LM.

    A fresh DSPy predictor is built for each **Rubric** dimension, then all predictors run
    in parallel and their results are mapped back in **Rubric** order. The optional format
    predictor runs alongside them only when the **Item Type** has an expected writing form.
    Custom predictor factories can be injected for tests without touching DSPy configuration.
    """

    def __init__(
        self,
        *,
        predictor_factory: GradingPredictorFactory | None = None,
        format_predictor: GradingFormatAdherencePredictor | None = None,
        lm_factory: Callable[[], dspy.LM] | None = None,
    ) -> None:
        self._predictor_factory: GradingPredictorFactory = predictor_factory or _build_dimension_predictor
        if format_predictor is None:
            self._format_predictor = LazyValue(_build_format_predictor)
        else:
            self._format_predictor = LazyValue(lambda: format_predictor)
        self._lm = LazyValue(lm_factory) if lm_factory is not None else None

    def _ensure_lm(self) -> dspy.LM | None:
        return None if self._lm is None else self._lm.get()

    def _ensure_format_predictor(self) -> GradingFormatAdherencePredictor:
        return self._format_predictor.get()

    def evaluate(self, item: ProjectBoardItem, rubric_version: RubricVersion) -> GradingEvaluation:
        """Grade ``item`` against each dimension in ``rubric_version`` in parallel."""
        scores, format_adherence = evaluate_dimensions_in_parallel(
            title=item.title,
            description=item.description,
            item_type=normalize_item_type(item.item_type),
            rubric_version=rubric_version,
            predictor_factory=self._predictor_factory,
            format_predictor_factory=self._ensure_format_predictor,
            lm=self._ensure_lm(),
            thread_prefix="project-planner-grading",
        )
        dimensions = tuple(GradingDimensionResult(name=score.name, score=score.score, feedback=score.feedback) for score in scores)
        return GradingEvaluation(dimensions=dimensions, format_adherence=format_adherence)
