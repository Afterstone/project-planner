"""Strong-model **Rubric** discovery from the current judge rules."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from typing import Protocol, cast

import dspy

from project_planner.judge_rules import JudgeRuleSet, render_instructions
from project_planner.llm_response import LLMResponseError, require_fields
from project_planner.training.errors import RubricValidationError
from project_planner.training.models import RubricDimension, validate_dimensions

__all__ = ["LLMRubricDeriver", "RubricDeriver", "RubricDiscoverySignature"]


class RubricDeriver(Protocol):
    """Strong-model collaborator that derives a **Rubric** from judge rules."""

    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]: ...


class RubricDiscoverySignature(dspy.Signature):
    """Derive a quality rubric from the current judge rules.

    Produce named quality dimensions covering the rules, each with a clear descriptor and
    ten anchors describing observable quality at scores 1 through 10. Return the dimensions
    as a JSON array of objects with ``name``, ``descriptor``, and ``anchors`` fields.
    """

    rules: str = dspy.InputField(desc="The current judge rules, including the task instruction and each enabled rule.")
    dimensions: str = dspy.OutputField(
        desc='JSON array of rubric dimensions: [{"name": "...", "descriptor": "...", "anchors": ["score 1 anchor", ..., "score 10 anchor"]}].'
    )


def _strip_code_fence(text: str) -> str:
    stripped = text.strip()
    if not stripped.startswith("```"):
        return stripped
    lines = stripped.splitlines()
    if lines and lines[0].startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _decode_dimensions(raw: object) -> tuple[RubricDimension, ...]:
    if isinstance(raw, str):
        try:
            decoded = json.loads(_strip_code_fence(raw))
        except json.JSONDecodeError as exc:
            raise LLMResponseError(f"The strong model returned invalid rubric JSON: {exc.msg}.") from exc
    else:
        decoded = raw
    if not isinstance(decoded, list):
        raise LLMResponseError("The strong model must return a JSON array of rubric dimensions.")
    dimensions: list[RubricDimension] = []
    for index, item in enumerate(decoded, start=1):
        if not isinstance(item, Mapping):
            raise LLMResponseError(f"Rubric dimension #{index} from the strong model must be an object.")
        name = item.get("name")
        descriptor = item.get("descriptor")
        anchors = item.get("anchors")
        if not isinstance(name, str) or not isinstance(descriptor, str) or not isinstance(anchors, list | tuple):
            raise LLMResponseError(f"Rubric dimension #{index} from the strong model must include name, descriptor, and a list of anchors.")
        if any(not isinstance(anchor, str) for anchor in anchors):
            raise LLMResponseError(f"Rubric dimension #{index} anchors from the strong model must all be strings.")
        try:
            dimensions.append(RubricDimension(name=name, descriptor=descriptor, anchors=tuple(anchors)))
        except RubricValidationError as exc:
            raise LLMResponseError(f"The strong model returned an invalid rubric dimension #{index}: {exc}") from exc
    try:
        return validate_dimensions(tuple(dimensions))
    except RubricValidationError as exc:
        raise LLMResponseError(f"The strong model returned an invalid rubric: {exc}") from exc


class LLMRubricDeriver:
    """Use the strong-role DSPy LM to derive a **Rubric** from judge rules.

    The LM is built lazily through ``lm_factory`` so viewing the active **Rubric Version**
    does not require the strong model to be configured. A custom ``predictor`` can be
    injected for tests without touching DSPy's global configuration.
    """

    def __init__(
        self,
        *,
        predictor: object | None = None,
        lm: dspy.LM | None = None,
        lm_factory: Callable[[], dspy.LM] | None = None,
    ) -> None:
        if lm is not None and lm_factory is not None:
            raise ValueError("Pass either lm or lm_factory, not both.")
        self._predictor = predictor
        self._lm = lm
        self._lm_factory = lm_factory
        self._lock = threading.Lock()
        if predictor is None:
            self._predictor = dspy.Predict(RubricDiscoverySignature)

    def _ensure_lm(self) -> dspy.LM | None:
        if self._lm is not None:
            return self._lm
        if self._lm_factory is None:
            return None
        with self._lock:
            if self._lm is None:
                self._lm = self._lm_factory()
        return self._lm

    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        """Derive a new set of quality dimensions aligned with ``rules``."""
        rules_text = render_instructions(rules)
        predictor = cast("Callable[..., object]", self._predictor)
        lm = self._ensure_lm()
        if lm is not None:
            with dspy.context(lm=lm):
                prediction = predictor(rules=rules_text)
        else:
            prediction = predictor(rules=rules_text)
        (raw_dimensions,) = require_fields(prediction, "dimensions")
        return _decode_dimensions(raw_dimensions)
