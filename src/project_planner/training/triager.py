"""Baseline **Triager** program built from one **Rubric Version**."""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol, cast

import dspy

from project_planner.llm_response import coerce_bool, coerce_score, require_fields
from project_planner.training.models import (
    MAX_SCORE,
    MIN_SCORE,
    RubricDimension,
    RubricVersion,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    expected_writing_form,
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


class DimensionPredictor(Protocol):
    """Callable shape of the DSPy predictor used for one **Rubric** dimension."""

    def __call__(self, *, title: str, description: str, item_type: str) -> object: ...


DimensionPredictorFactory = Callable[[RubricDimension], DimensionPredictor]


class FormatAdherencePredictor(Protocol):
    """Callable shape of the predictor that checks expected writing form."""

    def __call__(self, *, title: str, description: str, item_type: str, expected_form: str) -> object: ...


class Triager(Protocol):
    """Collaborator that evaluates a **Project Board Item** against a **Rubric Version**."""

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation: ...


class TriageDimensionSignature(dspy.Signature):
    """Evaluate one Project Board Item against one Rubric dimension.

    Return an integer score from 1 to 10 based on the dimension descriptor and anchors,
    plus concise, specific textual feedback explaining the score.
    """

    title: str = dspy.InputField(desc="Title of the Project Board Item.")
    description: str = dspy.InputField(desc="Text description of the Project Board Item.")
    item_type: str = dspy.InputField(desc="Item Type of the Project Board Item.")
    score: int = dspy.OutputField(desc="Quality score from 1 (lowest) to 10 (highest).")
    feedback: str = dspy.OutputField(desc="Concise, specific explanation of the score.")


class FormatAdherenceSignature(dspy.Signature):
    """Check whether the Project Board Item description uses its expected writing form.

    Keep Format Adherence separate from Quality. Return true only when the description
    follows the expected writing form, and false otherwise.
    """

    title: str = dspy.InputField(desc="Title of the Project Board Item.")
    description: str = dspy.InputField(desc="Text description of the Project Board Item.")
    item_type: str = dspy.InputField(desc="Item Type of the Project Board Item.")
    expected_form: str = dspy.InputField(desc="The writing form expected for the Item Type.")
    passes_format: bool = dspy.OutputField(desc="True only if the description uses the expected writing form.")


def _render_dimension_instructions(dimension: RubricDimension) -> str:
    anchors = "\n".join(f"{score}. {anchor}" for score, anchor in enumerate(dimension.anchors, start=MIN_SCORE))
    return (
        "Evaluate the Project Board Item against this Rubric dimension.\n"
        f"Dimension: {dimension.name}\n"
        f"Descriptor: {dimension.descriptor}\n"
        f"Anchors:\n{anchors}\n"
        f"Return an integer score from {MIN_SCORE} to {MAX_SCORE} and concise, specific feedback."
    )


def _build_dimension_predictor(dimension: RubricDimension) -> DimensionPredictor:
    signature = TriageDimensionSignature.with_instructions(_render_dimension_instructions(dimension))
    return cast("DimensionPredictor", dspy.Predict(signature))


def _invoke_predictor(predictor: Callable[..., object], kwargs: dict[str, str], lm: dspy.LM | None) -> object:
    if lm is not None:
        with dspy.context(lm=lm):
            return predictor(**kwargs)
    return predictor(**kwargs)


def _dimension_result(dimension: RubricDimension, prediction: object) -> TriageDimensionResult:
    raw_score, raw_feedback = require_fields(prediction, "score", "feedback")
    return TriageDimensionResult(
        name=dimension.name,
        score=coerce_score(raw_score, minimum=MIN_SCORE, maximum=MAX_SCORE),
        feedback=str(raw_feedback),
    )


def _format_result(prediction: object) -> bool:
    (raw_passes_format,) = require_fields(prediction, "passes_format")
    return coerce_bool(raw_passes_format, field_name="passes_format")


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
        self._format_predictor = format_predictor
        self._lm_factory = lm_factory
        self._lm: dspy.LM | None = None
        self._lock = threading.Lock()

    def _ensure_lm(self) -> dspy.LM | None:
        if self._lm is not None:
            return self._lm
        if self._lm_factory is None:
            return None
        with self._lock:
            if self._lm is None:
                self._lm = self._lm_factory()
        return self._lm

    def _ensure_format_predictor(self) -> FormatAdherencePredictor:
        if self._format_predictor is not None:
            return self._format_predictor
        with self._lock:
            if self._format_predictor is None:
                self._format_predictor = cast("FormatAdherencePredictor", dspy.Predict(FormatAdherenceSignature))
            return self._format_predictor

    def evaluate(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
        """Evaluate ``item`` against each dimension in ``rubric_version`` in parallel."""
        lm = self._ensure_lm()
        expected_form = expected_writing_form(item.item_type)
        predictors: list[tuple[RubricDimension, DimensionPredictor]] = [
            (dimension, self._predictor_factory(dimension)) for dimension in rubric_version.dimensions
        ]
        format_setup = (self._ensure_format_predictor(), expected_form) if expected_form is not None else None
        dimension_kwargs = {"title": item.title, "description": item.description, "item_type": item.item_type}
        worker_count = len(predictors) + (1 if format_setup is not None else 0)
        with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="project-planner-triage") as executor:
            dimension_futures = [
                (dimension, executor.submit(_invoke_predictor, cast("Callable[..., object]", predictor), dimension_kwargs, lm))
                for dimension, predictor in predictors
            ]
            format_future = None
            if format_setup is not None:
                format_predictor, format_expected_form = format_setup
                format_kwargs = {**dimension_kwargs, "expected_form": format_expected_form}
                format_future = executor.submit(
                    _invoke_predictor,
                    cast("Callable[..., object]", format_predictor),
                    format_kwargs,
                    lm,
                )
            dimensions = tuple(_dimension_result(dimension, future.result()) for dimension, future in dimension_futures)
            format_adherence = None if format_future is None else _format_result(format_future.result())
        return TriageEvaluation(dimensions=dimensions, format_adherence=format_adherence)

    def triage(self, item: TriageItem, rubric_version: RubricVersion) -> TriageEvaluation:
        """Alias for :meth:`evaluate` using domain verb terminology."""
        return self.evaluate(item, rubric_version)
