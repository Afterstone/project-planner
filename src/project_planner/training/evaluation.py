"""Shared parallel per-dimension evaluation engine for Triager and Grader programs."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol, cast

import dspy

from project_planner.llm_response import coerce_bool, coerce_score, require_fields
from project_planner.training.models import (
    MAX_SCORE,
    MIN_SCORE,
    RubricDimension,
    RubricVersion,
    expected_writing_form,
)

__all__ = [
    "DimensionEvaluationSignature",
    "DimensionPredictor",
    "DimensionPredictorFactory",
    "DimensionScore",
    "FormatAdherenceEvaluationSignature",
    "FormatAdherencePredictor",
    "dimension_instructions",
    "evaluate_dimensions_in_parallel",
]


class DimensionEvaluationSignature(dspy.Signature):
    """Evaluate one Project Board Item against one Rubric dimension.

    Return an integer score from 1 to 10 based on the dimension descriptor and anchors,
    plus concise, specific textual feedback explaining the score.
    """

    title: str = dspy.InputField(desc="Title of the Project Board Item.")
    description: str = dspy.InputField(desc="Text description of the Project Board Item.")
    item_type: str = dspy.InputField(desc="Item Type of the Project Board Item.")
    score: int = dspy.OutputField(desc="Quality score from 1 (lowest) to 10 (highest).")
    feedback: str = dspy.OutputField(desc="Concise, specific explanation of the score.")


class FormatAdherenceEvaluationSignature(dspy.Signature):
    """Check whether the Project Board Item description uses its expected writing form.

    Keep Format Adherence separate from Quality. Return true only when the description
    follows the expected writing form, and false otherwise.
    """

    title: str = dspy.InputField(desc="Title of the Project Board Item.")
    description: str = dspy.InputField(desc="Text description of the Project Board Item.")
    item_type: str = dspy.InputField(desc="Item Type of the Project Board Item.")
    expected_form: str = dspy.InputField(desc="The writing form expected for the Item Type.")
    passes_format: bool = dspy.OutputField(desc="True only if the description uses the expected writing form.")


class DimensionPredictor(Protocol):
    """Callable shape of the DSPy predictor used for one **Rubric** dimension."""

    def __call__(self, *, title: str, description: str, item_type: str) -> object: ...


DimensionPredictorFactory = Callable[[RubricDimension], DimensionPredictor]


class FormatAdherencePredictor(Protocol):
    """Callable shape of the predictor that checks expected writing form."""

    def __call__(self, *, title: str, description: str, item_type: str, expected_form: str) -> object: ...


@dataclass(frozen=True, slots=True)
class DimensionScore:
    """Decoded per-dimension score and feedback before domain result wrapping."""

    name: str
    score: int
    feedback: str


def dimension_instructions(dimension: RubricDimension) -> str:
    """Render the descriptor and 1-10 anchors for one **Rubric** dimension predictor."""
    anchors = "\n".join(f"{score}. {anchor}" for score, anchor in enumerate(dimension.anchors, start=MIN_SCORE))
    return (
        "Evaluate the Project Board Item against this Rubric dimension.\n"
        f"Dimension: {dimension.name}\n"
        f"Descriptor: {dimension.descriptor}\n"
        f"Anchors:\n{anchors}\n"
        f"Return an integer score from {MIN_SCORE} to {MAX_SCORE} and concise, specific feedback."
    )


def _invoke_predictor(predictor: Callable[..., object], kwargs: dict[str, str], lm: dspy.LM | None) -> object:
    if lm is not None:
        with dspy.context(lm=lm):
            return predictor(**kwargs)
    return predictor(**kwargs)


def _dimension_score(dimension: RubricDimension, prediction: object) -> DimensionScore:
    raw_score, raw_feedback = require_fields(prediction, "score", "feedback")
    return DimensionScore(
        name=dimension.name,
        score=coerce_score(raw_score, minimum=MIN_SCORE, maximum=MAX_SCORE),
        feedback=str(raw_feedback),
    )


def _format_result(prediction: object) -> bool:
    (raw_passes_format,) = require_fields(prediction, "passes_format")
    return coerce_bool(raw_passes_format, field_name="passes_format")


def evaluate_dimensions_in_parallel(  # noqa: PLR0913 - parallel evaluation needs item, rubric, predictors, and LM inputs
    *,
    title: str,
    description: str,
    item_type: str,
    rubric_version: RubricVersion,
    predictor_factory: DimensionPredictorFactory,
    format_predictor_factory: Callable[[], FormatAdherencePredictor],
    lm: dspy.LM | None,
    thread_prefix: str,
) -> tuple[tuple[DimensionScore, ...], bool | None]:
    """Run one predictor per **Rubric** dimension plus optional format check in parallel."""
    expected_form = expected_writing_form(item_type)
    predictors: list[tuple[RubricDimension, DimensionPredictor]] = [(dimension, predictor_factory(dimension)) for dimension in rubric_version.dimensions]
    format_setup = (format_predictor_factory(), expected_form) if expected_form is not None else None
    dimension_kwargs = {"title": title, "description": description, "item_type": item_type}
    worker_count = len(predictors) + (1 if format_setup is not None else 0)
    with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix=thread_prefix) as executor:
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
        dimensions = tuple(_dimension_score(dimension, future.result()) for dimension, future in dimension_futures)
        format_adherence = None if format_future is None else _format_result(format_future.result())
    return dimensions, format_adherence
