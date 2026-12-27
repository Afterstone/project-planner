"""Strong-model generation of **Synthetic Project Board Items**."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

import dspy

from project_planner.llm_response import LLMResponseError, require_fields
from project_planner.training.errors import GenerationValidationError
from project_planner.training.lazy import LazyValue
from project_planner.training.models import RubricVersion, expected_writing_form
from project_planner.training.sampling import GenerationTarget

__all__ = [
    "GenerationRequest",
    "LLMSyntheticItemGenerator",
    "SyntheticItemContent",
    "SyntheticItemGenerationSignature",
    "SyntheticItemGenerator",
]


@dataclass(frozen=True, slots=True)
class GenerationRequest:
    """One target passed to the strong generation collaborator."""

    rubric_version: RubricVersion
    target: GenerationTarget


@dataclass(frozen=True, slots=True)
class SyntheticItemContent:
    """Title and description of a **Synthetic Project Board Item** produced by the strong generation model."""

    title: str
    description: str

    def __post_init__(self) -> None:
        if not isinstance(self.title, str) or not self.title.strip():
            raise GenerationValidationError("Synthetic Project Board Item title must not be empty.")
        if not isinstance(self.description, str) or not self.description.strip():
            raise GenerationValidationError("Synthetic Project Board Item description must not be empty.")
        object.__setattr__(self, "title", self.title.strip())
        object.__setattr__(self, "description", self.description.strip())


class SyntheticItemGenerator(Protocol):
    """Strong-model collaborator that writes a **Synthetic Project Board Item**."""

    @property
    def model_name(self) -> str: ...

    def generate(self, request: GenerationRequest) -> SyntheticItemContent: ...


class SyntheticItemGenerationSignature(dspy.Signature):
    """Generate one Synthetic Project Board Item for a target Quality Profile and Item Type.

    Write a title and description that match the requested Item Type, topic, and target
    Quality Profile. Use the expected writing form for the Item Type; for a User Story,
    write the description in the User Story form "As a [user], I want [goal] so that
    [reason]", optionally followed by additional information.
    """

    item_type: str = dspy.InputField(desc="The target Item Type of the Synthetic Project Board Item.")
    expected_writing_form: str = dspy.InputField(desc="The writing form expected for the Item Type, if any.")
    topic: str = dspy.InputField(desc="The topic the Synthetic Project Board Item should address.")
    quality_profile: str = dspy.InputField(desc="Per-dimension target scores and derived aggregate target.")
    rubric: str = dspy.InputField(desc="The active Rubric Version dimensions, descriptors, and 1-10 anchors.")
    title: str = dspy.OutputField(desc="A concise title for the Synthetic Project Board Item.")
    description: str = dspy.OutputField(desc="The full description written in the expected writing form.")


def _render_rubric(rubric_version: RubricVersion) -> str:
    lines = [f"Rubric Version v{rubric_version.version_number}:"]
    for dimension in rubric_version.dimensions:
        lines.append(f"- {dimension.name}: {dimension.descriptor}")
        for score, anchor in enumerate(dimension.anchors, start=1):
            lines.append(f"  {score}. {anchor}")
    return "\n".join(lines)


def _render_quality_profile(request: GenerationRequest) -> str:
    profile = request.target.quality_profile
    lines = ["Target Quality Profile:"]
    for dimension in request.rubric_version.dimensions:
        target = profile.targets[dimension.name]
        anchor = dimension.anchors[target - 1]
        lines.append(f"- {dimension.name}: target {target}/10 ({dimension.descriptor}) Anchor at {target}: {anchor}")
    lines.append(f"Aggregate target: {profile.aggregate_target:.1f}/10")
    return "\n".join(lines)


class LLMSyntheticItemGenerator:
    """Use the strong-role DSPy LM to generate a **Synthetic Project Board Item**.

    The LM is built lazily through ``lm_factory``. A custom ``predictor`` can be injected
    for tests without touching DSPy's global configuration.
    """

    def __init__(
        self,
        *,
        model_name: str,
        predictor: object | None = None,
        lm_factory: Callable[[], dspy.LM] | None = None,
    ) -> None:
        self._model_name = model_name
        self._lm = LazyValue(lm_factory) if lm_factory is not None else None
        self._predictor = predictor if predictor is not None else dspy.Predict(SyntheticItemGenerationSignature)

    @property
    def model_name(self) -> str:
        return self._model_name

    def _ensure_lm(self) -> dspy.LM | None:
        return None if self._lm is None else self._lm.get()

    def generate(self, request: GenerationRequest) -> SyntheticItemContent:
        """Generate one **Synthetic Project Board Item** matching the target **Quality Profile**, **Item Type**, and topic."""
        target = request.target
        expected_form = expected_writing_form(target.item_type)
        kwargs = {
            "item_type": target.item_type,
            "expected_writing_form": expected_form or "No specific writing form is expected for this Item Type.",
            "topic": target.topic,
            "quality_profile": _render_quality_profile(request),
            "rubric": _render_rubric(request.rubric_version),
        }
        lm = self._ensure_lm()
        predictor = cast("Callable[..., object]", self._predictor)
        if lm is not None:
            with dspy.context(lm=lm):
                prediction = predictor(**kwargs)
        else:
            prediction = predictor(**kwargs)
        raw_title, raw_description = require_fields(prediction, "title", "description")
        try:
            return SyntheticItemContent(title=cast("str", raw_title), description=cast("str", raw_description))
        except GenerationValidationError as exc:
            raise LLMResponseError("The strong generation model must return non-empty title and description strings.") from exc
