"""DSPy-powered quality review for backlog item descriptions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol, cast

import dspy

from project_planner.judge_rules import DEFAULT_RULE_SET, JudgeRuleSet, render_instructions

__all__ = [
    "ItemQualityJudge",
    "ItemQualitySignature",
    "QualityAssessment",
    "QualityPredictor",
    "QualityReviewError",
]


class QualityReviewError(RuntimeError):
    """Raised when the LLM returns an unusable quality review."""


@dataclass(frozen=True)
class QualityAssessment:
    """Structured result of judging one item's title and description."""

    is_well_written: bool
    score: int
    feedback: str
    suggested_description: str


class ItemQualitySignature(dspy.Signature):
    """Judge whether a GitHub backlog item is written clearly enough to start work.

    The judge's actual instructions are generated from the active :class:`JudgeRuleSet`
    (see :mod:`project_planner.judge_rules`) so rules can be updated without editing code.
    """

    title: str = dspy.InputField(desc="Title of the backlog item.")
    description: str = dspy.InputField(desc="Text description (body) of the backlog item.")
    is_well_written: bool = dspy.OutputField(desc="True only if the item is clear, complete, and actionable.")
    score: int = dspy.OutputField(desc="Quality score from 1 (unusable) to 5 (excellent).")
    feedback: str = dspy.OutputField(desc="Concise, specific explanation of the score and what to improve.")
    suggested_description: str = dspy.OutputField(desc="A clearer rewritten description, or an empty string if none is needed.")


class QualityPredictor(Protocol):
    """Callable shape of the DSPy predictor used to judge an item."""

    def __call__(self, *, title: str, description: str) -> object: ...


def _field(prediction: object, name: str) -> object:
    if isinstance(prediction, Mapping):
        return prediction.get(name)
    return getattr(prediction, name, None)


def _coerce_bool(raw: object) -> bool:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, str):
        lowered = raw.strip().casefold()
        if lowered in {"true", "yes", "1"}:
            return True
        if lowered in {"false", "no", "0"}:
            return False
    raise QualityReviewError(f"The LLM returned an invalid is_well_written value: {raw!r}.")


def _coerce_score(raw: object) -> int:
    if isinstance(raw, bool):
        raise QualityReviewError(f"The LLM returned an invalid score: {raw!r}.")
    if isinstance(raw, int):
        score = raw
    elif isinstance(raw, str):
        try:
            score = int(raw.strip())
        except ValueError as exc:
            raise QualityReviewError(f"The LLM returned an invalid score: {raw!r}.") from exc
    else:
        raise QualityReviewError(f"The LLM returned an invalid score: {raw!r}.")
    return max(1, min(5, score))


def _assessment_from_prediction(prediction: object) -> QualityAssessment:
    raw_well_written = _field(prediction, "is_well_written")
    raw_score = _field(prediction, "score")
    feedback = _field(prediction, "feedback")
    suggested_description = _field(prediction, "suggested_description")
    if raw_well_written is None or raw_score is None or feedback is None or suggested_description is None:
        raise QualityReviewError("The LLM returned an incomplete quality review.")
    return QualityAssessment(
        is_well_written=_coerce_bool(raw_well_written),
        score=_coerce_score(raw_score),
        feedback=str(feedback).strip(),
        suggested_description=str(suggested_description).strip(),
    )


class ItemQualityJudge:
    """Run the DSPy quality check for a single backlog item.

    A custom ``predictor`` can be injected for tests or alternate DSPy programs. When
    ``lm`` is supplied it is used through ``dspy.context``, leaving DSPy's global
    configuration untouched so the judge can be embedded in a long-lived frontend.
    """

    def __init__(
        self,
        *,
        predictor: QualityPredictor | None = None,
        lm: dspy.LM | None = None,
        rules: JudgeRuleSet | None = None,
    ) -> None:
        self._rules = DEFAULT_RULE_SET if rules is None else rules
        if predictor is None:
            signature = ItemQualitySignature.with_instructions(render_instructions(self._rules))
            predictor = cast("QualityPredictor", dspy.Predict(signature))
        self._predictor = predictor
        self._lm = lm

    @property
    def rules(self) -> JudgeRuleSet:
        """Return the rule set this judge was configured with."""
        return self._rules

    def judge(self, *, title: str, description: str) -> QualityAssessment:
        """Judge an item's title and description and return a structured assessment."""
        if self._lm is not None:
            with dspy.context(lm=self._lm):
                prediction = self._predictor(title=title, description=description)
        else:
            prediction = self._predictor(title=title, description=description)
        return _assessment_from_prediction(prediction)
