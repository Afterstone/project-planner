"""Tests for strong-model Synthetic Project Board Item generation without live LLM calls."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from types import SimpleNamespace

import dspy
import pytest
from rubric_dimension_helpers import dimension

from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    GenerationRequest,
    GenerationTarget,
    GenerationValidationError,
    LLMSyntheticItemGenerator,
    QualityProfile,
    RubricVersion,
    SyntheticItemContent,
    SyntheticItemGenerationSignature,
)


@dataclass
class _FakePredictor:
    response: object
    calls: list[dict[str, object]]

    def __call__(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.response


def _predictor(response: object) -> _FakePredictor:
    return _FakePredictor(response=response, calls=[])


def _rubric_version() -> RubricVersion:
    return RubricVersion(
        id=1,
        version_number=2,
        dimensions=(
            dimension("Clarity", descriptor="The item is easy to understand."),
            dimension("Scope", descriptor="The item stays bounded."),
        ),
        is_active=True,
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )


def _request(*, item_type: str = "user_story", topic: str = "onboarding") -> GenerationRequest:
    return GenerationRequest(
        rubric_version=_rubric_version(),
        target=GenerationTarget(
            quality_profile=QualityProfile(targets={"Clarity": 8, "Scope": 4}),
            item_type=item_type,
            topic=topic,
        ),
    )


def test_llm_generator_prompts_with_target_profile_item_type_form_topic_and_rubric() -> None:
    predictor = _predictor(SimpleNamespace(title="Add SSO login", description="As an admin, I want SSO so that users can sign in."))
    generator = LLMSyntheticItemGenerator(model_name="strong-model", predictor=predictor)

    content = generator.generate(_request())

    assert generator.model_name == "strong-model"
    assert len(predictor.calls) == 1
    call = predictor.calls[0]
    assert call["item_type"] == "user_story"
    assert call["topic"] == "onboarding"
    assert call["expected_writing_form"] == "User Story"
    profile_prompt = call["quality_profile"]
    assert isinstance(profile_prompt, str)
    assert "Clarity" in profile_prompt and "8" in profile_prompt
    assert "Scope" in profile_prompt and "4" in profile_prompt
    assert "6.0" in profile_prompt
    rubric_prompt = call["rubric"]
    assert isinstance(rubric_prompt, str)
    assert "The item is easy to understand." in rubric_prompt
    assert "v2" in rubric_prompt
    assert content.title == "Add SSO login"
    assert content.description == "As an admin, I want SSO so that users can sign in."


def test_llm_generator_renders_the_anchor_for_boundary_target_scores() -> None:
    predictor = _predictor(SimpleNamespace(title="Crash on start", description="The app crashes when launched."))
    generator = LLMSyntheticItemGenerator(model_name="strong-model", predictor=predictor)
    request = GenerationRequest(
        rubric_version=_rubric_version(),
        target=GenerationTarget(
            quality_profile=QualityProfile(targets={"Clarity": 10, "Scope": 1}),
            item_type="bug",
            topic="reliability",
        ),
    )

    generator.generate(request)

    profile_prompt = predictor.calls[0]["quality_profile"]
    assert isinstance(profile_prompt, str)
    assert "- Clarity: target 10/10 (The item is easy to understand.) Anchor at 10: Clarity anchor 10" in profile_prompt
    assert "- Scope: target 1/10 (The item stays bounded.) Anchor at 1: Scope anchor 1" in profile_prompt
    assert "Clarity anchor 11" not in profile_prompt


def test_llm_generator_says_no_specific_form_for_other_item_types() -> None:
    predictor = _predictor(SimpleNamespace(title="Crash on start", description="The app crashes when launched."))
    generator = LLMSyntheticItemGenerator(model_name="strong-model", predictor=predictor)

    generator.generate(_request(item_type="bug", topic="reliability"))

    assert predictor.calls[0]["expected_writing_form"] == "No specific writing form is expected for this Item Type."
    assert predictor.calls[0]["item_type"] == "bug"
    assert predictor.calls[0]["topic"] == "reliability"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (SimpleNamespace(other="value"), "missing: title, description"),
        (SimpleNamespace(title="", description="Body"), "non-empty title and description strings"),
        (SimpleNamespace(title="Title", description=" "), "non-empty title and description strings"),
        (SimpleNamespace(title=42, description="Body"), "non-empty title and description strings"),
    ],
)
def test_llm_generator_reports_malformed_model_output_as_readable_error(response: object, message: str) -> None:
    generator = LLMSyntheticItemGenerator(model_name="strong-model", predictor=_predictor(response))

    with pytest.raises(LLMResponseError, match=message):
        generator.generate(_request())


def test_llm_generator_defaults_to_dspy_predictor_for_generation_signature(monkeypatch: pytest.MonkeyPatch) -> None:
    constructed_signatures: list[object] = []
    calls: list[dict[str, object]] = []

    class _CapturingPredictor:
        def __init__(self, signature: object) -> None:
            constructed_signatures.append(signature)

        def __call__(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return SimpleNamespace(title="Title", description="Body")

    monkeypatch.setattr(dspy, "Predict", _CapturingPredictor)
    generator = LLMSyntheticItemGenerator(model_name="strong-model")

    generator.generate(_request())

    assert constructed_signatures == [SyntheticItemGenerationSignature]
    assert len(calls) == 1


def test_llm_generator_builds_lm_lazily_once_and_uses_dspy_context(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_lm = object()
    built: list[object] = []
    contexts: list[dict[str, object]] = []

    class _RecordingContext:
        def __init__(self, **kwargs: object) -> None:
            contexts.append(kwargs)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    def factory() -> object:
        built.append(sentinel_lm)
        return sentinel_lm

    monkeypatch.setattr(dspy, "context", _RecordingContext)
    generator = LLMSyntheticItemGenerator(
        model_name="strong-model",
        predictor=_predictor(SimpleNamespace(title="Title", description="Body")),
        lm_factory=factory,  # type: ignore[arg-type]
    )

    generator.generate(_request())
    generator.generate(_request())

    assert built == [sentinel_lm]
    assert contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]


def test_llm_generator_surfaces_config_error_before_calling_model() -> None:
    calls: list[object] = []

    def predictor(**kwargs: object) -> object:
        calls.append(kwargs)
        return SimpleNamespace(title="Title", description="Body")

    def factory() -> object:
        raise LLMConfigError("Strong LLM role: LLM_STRONG_MODEL is not set.")

    generator = LLMSyntheticItemGenerator(model_name="strong-model", predictor=predictor, lm_factory=factory)  # type: ignore[arg-type]

    with pytest.raises(LLMConfigError, match="LLM_STRONG_MODEL is not set"):
        generator.generate(_request())

    assert calls == []


def test_synthetic_item_content_rejects_blank_fields() -> None:
    with pytest.raises(GenerationValidationError, match="title must not be empty"):
        SyntheticItemContent(title=" ", description="Body")
    with pytest.raises(GenerationValidationError, match="description must not be empty"):
        SyntheticItemContent(title="Title", description=" ")
