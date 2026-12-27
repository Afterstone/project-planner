"""Tests for strong-model Synthetic Project Board Item generation without live LLM calls."""

from __future__ import annotations

from datetime import UTC, datetime
from types import SimpleNamespace

import dspy
import pytest
from rubric_dimension_helpers import dimension

from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    GeneratedItemDraft,
    GenerationTarget,
    GenerationValidationError,
    ItemType,
    LLMItemGenerator,
    QualityProfile,
    RubricVersion,
)
from project_planner.training.generation_model import ItemGenerationSignature, expected_writing_form


class _FakePredictor:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.response


def _rubric() -> RubricVersion:
    return RubricVersion(
        id=3,
        version_number=2,
        dimensions=(dimension("Clarity", descriptor="The item is easy to understand."), dimension("Scope")),
        is_active=True,
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )


def _target(item_type: ItemType = ItemType.USER_STORY) -> GenerationTarget:
    return GenerationTarget(
        quality_profile=QualityProfile.from_mapping({"Clarity": 8, "Scope": 4}),
        item_type=item_type,
        topic="authentication",
    )


def test_expected_writing_form_requires_user_story_form_for_user_story_item_type() -> None:
    form = expected_writing_form(ItemType.USER_STORY)

    assert "As a" in form
    assert "I want" in form
    assert "so that" in form
    assert expected_writing_form(ItemType.BUG) != form
    assert expected_writing_form(ItemType.INCIDENT)
    assert expected_writing_form(ItemType.CHANGE_REQUEST)
    assert expected_writing_form(ItemType.ISSUE)


def test_llm_item_generator_passes_target_context_and_returns_draft_with_generator_model() -> None:
    predictor = _FakePredictor(
        SimpleNamespace(
            title="  Add password reset  ",
            description="  As a returning user, I want to reset my password so that I can regain access.  ",
        )
    )
    generator = LLMItemGenerator(model_name="strong-model-v1", predictor=predictor)

    draft = generator.generate(target=_target(), rubric=_rubric())

    assert draft.title == "Add password reset"
    assert draft.description == "As a returning user, I want to reset my password so that I can regain access."
    assert draft.generator_model == "strong-model-v1"
    assert len(predictor.calls) == 1
    prompt = predictor.calls[0]
    assert prompt["item_type"] == "user_story"
    assert "As a" in str(prompt["writing_form"])
    assert prompt["topic"] == "authentication"
    assert "Clarity" in str(prompt["rubric"])
    assert "The item is easy to understand." in str(prompt["rubric"])
    assert "Clarity: 8/10" in str(prompt["quality_profile"])
    assert "Scope: 4/10" in str(prompt["quality_profile"])
    assert "Aggregate target: 6" in str(prompt["quality_profile"])


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (SimpleNamespace(other="value"), "missing: title, description"),
        (SimpleNamespace(title=" ", description="As a user, I want x so that y."), "empty title"),
        (SimpleNamespace(title="Title", description="  "), "empty description"),
    ],
)
def test_llm_item_generator_reports_missing_or_empty_fields_as_readable_error(response: object, message: str) -> None:
    generator = LLMItemGenerator(model_name="strong-model-v1", predictor=_FakePredictor(response))

    with pytest.raises(LLMResponseError, match=message):
        generator.generate(target=_target(), rubric=_rubric())


def test_generation_target_requires_a_topic_and_generated_draft_rejects_empty_content() -> None:
    profile = QualityProfile.from_mapping({"Clarity": 5})

    with pytest.raises(GenerationValidationError, match="topic"):
        GenerationTarget(quality_profile=profile, item_type=ItemType.USER_STORY, topic=" ")
    with pytest.raises(GenerationValidationError, match="title"):
        GeneratedItemDraft(title=" ", description="As a user, I want x so that y.", generator_model="strong")
    with pytest.raises(GenerationValidationError, match="description"):
        GeneratedItemDraft(title="Title", description="", generator_model="strong")
    with pytest.raises(GenerationValidationError, match="generator model"):
        GeneratedItemDraft(title="Title", description="Description", generator_model=" ")


def test_llm_item_generator_defaults_to_dspy_predictor_and_lazy_lm_factory(monkeypatch: pytest.MonkeyPatch) -> None:
    constructed_signatures: list[object] = []
    calls: list[dict[str, object]] = []
    contexts: list[dict[str, object]] = []
    sentinel_lm = object()

    class _CapturingPredictor:
        def __init__(self, signature: object) -> None:
            constructed_signatures.append(signature)

        def __call__(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return SimpleNamespace(title="Title", description="As a user, I want x so that y.")

    class _RecordingContext:
        def __init__(self, **kwargs: object) -> None:
            contexts.append(kwargs)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    def factory() -> object:
        return sentinel_lm

    monkeypatch.setattr(dspy, "Predict", _CapturingPredictor)
    monkeypatch.setattr(dspy, "context", _RecordingContext)
    generator = LLMItemGenerator(model_name="strong", lm_factory=factory)  # type: ignore[arg-type]

    generator.generate(target=_target(ItemType.BUG), rubric=_rubric())
    generator.generate(target=_target(ItemType.BUG), rubric=_rubric())

    assert constructed_signatures == [ItemGenerationSignature]
    assert len(calls) == 2
    assert contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]


def test_llm_item_generator_surfaces_config_error_before_calling_model() -> None:
    calls: list[object] = []

    def predictor(**kwargs: object) -> object:
        calls.append(kwargs)
        return SimpleNamespace(title="Title", description="As a user, I want x so that y.")

    def factory() -> object:
        raise LLMConfigError("Strong LLM role: LLM_STRONG_MODEL is not set.")

    generator = LLMItemGenerator(model_name="<unset>", predictor=predictor, lm_factory=factory)  # type: ignore[arg-type]

    with pytest.raises(LLMConfigError, match="LLM_STRONG_MODEL is not set"):
        generator.generate(target=_target(), rubric=_rubric())

    assert calls == []
