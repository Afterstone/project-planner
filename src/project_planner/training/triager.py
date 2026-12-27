"""Baseline **Triager** program built from one **Rubric Version**."""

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
    RubricDimension,
    RubricVersion,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
)

__all__ = [
    "BaselineTriager",
    "DimensionPredictor",
    "DimensionPredictorFactory",
    "FormatAdherencePredictor",
    "FormatAdherenceSignature",
    "TriageDimensionSignature",
    "Triager",
]


class Triager(Protocol):
    """Collaborator that evaluates a **Project Board Item** against a **Rubric Version**."""

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation: ...


TriageDimensionSignature = DimensionEvaluationSignature
FormatAdherenceSignature = FormatAdherenceEvaluationSignature


def _build_dimension_predictor(dimension: RubricDimension) -> DimensionPredictor:
    signature = TriageDimensionSignature.with_instructions(dimension_instructions(dimension))
    return cast("DimensionPredictor", dspy.Predict(signature))


def _build_format_predictor() -> FormatAdherencePredictor:
    return cast("FormatAdherencePredictor", dspy.Predict(FormatAdherenceSignature))


class BaselineTriager:
    """Baseline per-dimension **Triager** using the **Triager** role LM.

    A fresh DSPy predictor is built for each **Rubric** dimension, then all predictors run
    in parallel and their results are mapped back in **Rubric** order. The optional format
    predictor runs alongside them only when the **Item Type** has an expected writing form.
    Custom predictor factories can be injected for tests without touching DSPy configuration.
    """

    def __init__(
        self,
        *,
        predictor_factory: DimensionPredictorFactory | None = None,
        format_predictor: FormatAdherencePredictor | None = None,
        lm_factory: Callable[[], dspy.LM] | None = None,
    ) -> None:
        self._predictor_factory: DimensionPredictorFactory = predictor_factory or _build_dimension_predictor
        if format_predictor is None:
            self._format_predictor = LazyValue(_build_format_predictor)
        else:
            self._format_predictor = LazyValue(lambda: format_predictor)
        self._lm = LazyValue(lm_factory) if lm_factory is not None else None

    def _ensure_lm(self) -> dspy.LM | None:
        return None if self._lm is None else self._lm.get()

    def _ensure_format_predictor(self) -> FormatAdherencePredictor:
        return self._format_predictor.get()

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
        """Evaluate ``item`` against each dimension in ``rubric_version`` in parallel."""
        scores, format_adherence = evaluate_dimensions_in_parallel(
            title=item.title,
            description=item.description,
            item_type=item.item_type,
            rubric_version=rubric_version,
            predictor_factory=self._predictor_factory,
            format_predictor_factory=self._ensure_format_predictor,
            lm=self._ensure_lm(),
            thread_prefix="project-planner-triage",
        )
        dimensions = tuple(TriageDimensionResult(name=score.name, score=score.score, feedback=score.feedback) for score in scores)
        return TriageEvaluation(dimensions=dimensions, format_adherence=format_adherence)
