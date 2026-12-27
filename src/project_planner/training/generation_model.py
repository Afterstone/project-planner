"""Strong-model generation of **Synthetic Project Board Items**."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol, cast

import dspy

from project_planner.llm_response import LLMResponseError, require_fields
from project_planner.training.errors import GenerationValidationError
from project_planner.training.models import GenerationTarget, ItemType, QualityProfile, RubricVersion

__all__ = [
    "GeneratedItemDraft",
    "ItemGenerationSignature",
    "ItemGenerator",
    "LLMItemGenerator",
    "expected_writing_form",
]

_WRITING_FORMS: dict[ItemType, str] = {
    ItemType.USER_STORY: ('User Story: write the description as "As a [user], I want [goal] so that [reason]", optionally followed by additional information.'),
    ItemType.BUG: "Bug report: describe the observed behaviour, expected behaviour, and steps to reproduce.",
    ItemType.INCIDENT: "Incident report: describe the impact, timeline, and current status.",
    ItemType.CHANGE_REQUEST: "Change request: describe the requested change, rationale, and scope.",
    ItemType.ISSUE: "Issue: describe the problem, context, and expected outcome.",
}


def expected_writing_form(item_type: ItemType) -> str:
    """Return the writing form expected for ``item_type``."""
    try:
        return _WRITING_FORMS[item_type]
    except KeyError as exc:
        raise GenerationValidationError(f"Unsupported Item Type: {item_type!r}.") from exc


class ItemGenerator(Protocol):
    """Strong-model collaborator that writes one **Synthetic Project Board Item**."""

    def generate(self, *, target: GenerationTarget, rubric: RubricVersion) -> GeneratedItemDraft: ...


@dataclass(frozen=True, slots=True)
class GeneratedItemDraft:
    """Title, description, and generator model returned by an **Item Generator**."""

    title: str
    description: str
    generator_model: str

    def __post_init__(self) -> None:
        cleaned_title = self.title.strip() if isinstance(self.title, str) else ""
        cleaned_description = self.description.strip() if isinstance(self.description, str) else ""
        if not cleaned_title:
            raise GenerationValidationError("A generated item must include a non-empty title.")
        if not cleaned_description:
            raise GenerationValidationError("A generated item must include a non-empty description.")
        model_name = self.generator_model.strip() if isinstance(self.generator_model, str) else ""
        if not model_name:
            raise GenerationValidationError("A generated item must record its generator model.")
        object.__setattr__(self, "title", cleaned_title)
        object.__setattr__(self, "description", cleaned_description)
        object.__setattr__(self, "generator_model", model_name)


class ItemGenerationSignature(dspy.Signature):
    """Write one Synthetic Project Board Item matching an Item Type, expected writing form, topic, and target Quality Profile.

    The title and description must be plausible project board content for the requested Item Type.
    A user story Item Type must use the User Story writing form. Aim for the per-dimension target
    scores in the Quality Profile: quality dimensions are independent, so deliberately reflect
    the target level on each dimension rather than always writing at maximum quality.
    """

    rubric: str = dspy.InputField(desc="The active Rubric Version: quality dimensions, descriptors, and 1-10 anchors.")
    item_type: str = dspy.InputField(desc="The requested Item Type (for example user_story, bug, incident, change_request, or issue).")
    writing_form: str = dspy.InputField(desc="The writing form expected for this Item Type.")
    topic: str = dspy.InputField(desc="The topic the Synthetic Project Board Item should cover.")
    quality_profile: str = dspy.InputField(desc="The target score for each Rubric dimension and the derived aggregate target.")
    title: str = dspy.OutputField(desc="A concise title for the Synthetic Project Board Item.")
    description: str = dspy.OutputField(desc="The full description written in the expected writing form and at the target quality.")


def _render_rubric(rubric: RubricVersion) -> str:
    sections: list[str] = []
    for dimension in rubric.dimensions:
        anchors = "; ".join(f"{score}={anchor}" for score, anchor in enumerate(dimension.anchors, start=1))
        sections.append(f"{dimension.name}: {dimension.descriptor}\nAnchors: {anchors}")
    return "\n\n".join(sections)


def _render_quality_profile(profile: QualityProfile) -> str:
    lines = [f"Aggregate target: {profile.aggregate_target:g}"]
    lines.extend(f"- {name}: {score}/10" for name, score in profile.scores)
    return "\n".join(lines)


class LLMItemGenerator:
    """Use the strong-role DSPy LM to generate a **Synthetic Project Board Item**.

    The LM is built lazily through ``lm_factory`` so starting a **Run** does not require the
    strong model until generation begins. A custom ``predictor`` can be injected for tests
    without touching DSPy's global configuration.
    """

    def __init__(
        self,
        *,
        model_name: str,
        predictor: object | None = None,
        lm_factory: Callable[[], dspy.LM] | None = None,
    ) -> None:
        self._model_name = model_name
        self._predictor = predictor
        self._lm: dspy.LM | None = None
        self._lm_factory = lm_factory
        self._lock = threading.Lock()
        if predictor is None:
            self._predictor = dspy.Predict(ItemGenerationSignature)

    def _ensure_lm(self) -> dspy.LM | None:
        if self._lm is not None:
            return self._lm
        if self._lm_factory is None:
            return None
        with self._lock:
            if self._lm is None:
                self._lm = self._lm_factory()
        return self._lm

    def generate(self, *, target: GenerationTarget, rubric: RubricVersion) -> GeneratedItemDraft:
        """Generate one item for ``target`` against ``rubric``."""
        predictor = cast("Callable[..., object]", self._predictor)
        inputs = {
            "rubric": _render_rubric(rubric),
            "item_type": target.item_type.value,
            "writing_form": expected_writing_form(target.item_type),
            "topic": target.topic,
            "quality_profile": _render_quality_profile(target.quality_profile),
        }
        lm = self._ensure_lm()
        if lm is not None:
            with dspy.context(lm=lm):
                prediction = predictor(**inputs)
        else:
            prediction = predictor(**inputs)
        raw_title, raw_description = require_fields(prediction, "title", "description")
        title = raw_title.strip() if isinstance(raw_title, str) else ""
        description = raw_description.strip() if isinstance(raw_description, str) else ""
        if not title:
            raise LLMResponseError("The strong model returned an item with an empty title.")
        if not description:
            raise LLMResponseError("The strong model returned an item with an empty description.")
        return GeneratedItemDraft(title=title, description=description, generator_model=self._model_name)
