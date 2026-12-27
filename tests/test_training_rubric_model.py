"""Tests for strong-model Rubric discovery without live LLM calls."""

from __future__ import annotations

import json
from types import SimpleNamespace

import dspy
import pytest
from rubric_dimension_helpers import dimension, dimension_payload

from project_planner.judge_rules import JudgeRule, JudgeRuleSet
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import LLMRubricDeriver
from project_planner.training.rubric_model import RubricDiscoverySignature


def _dimensions_payload() -> list[dict[str, object]]:
    return [
        dimension_payload("Clarity", descriptor="The item is easy to understand."),
        dimension_payload("Actionability", descriptor="The item says what to build."),
    ]


class _FakePredictor:
    def __init__(self, response: object) -> None:
        self.response = response
        self.calls: list[dict[str, object]] = []

    def __call__(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        return self.response


def _rules() -> JudgeRuleSet:
    return JudgeRuleSet(
        (
            JudgeRule(id="clear-goal", title="Clear goal", instruction="State the goal plainly."),
            JudgeRule(id="disabled-rule", title="Disabled rule", instruction="Should not be sent.", enabled=False),
            JudgeRule(id="scoped", title="Bounded scope", instruction="Keep the scope small."),
        )
    )


def test_llm_rubric_deriver_passes_rendered_enabled_rules_and_decodes_json() -> None:
    predictor = _FakePredictor(SimpleNamespace(dimensions=json.dumps(_dimensions_payload())))

    dimensions = LLMRubricDeriver(predictor=predictor).derive(_rules())

    assert len(predictor.calls) == 1
    prompt = predictor.calls[0]["rules"]
    assert isinstance(prompt, str)
    assert "Clear goal: State the goal plainly." in prompt
    assert "Bounded scope: Keep the scope small." in prompt
    assert "Disabled rule" not in prompt
    assert dimensions == (
        dimension("Clarity", descriptor="The item is easy to understand."),
        dimension("Actionability", descriptor="The item says what to build."),
    )


def test_llm_rubric_deriver_accepts_code_fenced_json_and_structured_lists() -> None:
    fenced = "```json\n" + json.dumps(_dimensions_payload()) + "\n```"
    fenced_dimensions = LLMRubricDeriver(predictor=_FakePredictor(SimpleNamespace(dimensions=fenced))).derive(_rules())
    structured_dimensions = LLMRubricDeriver(predictor=_FakePredictor(SimpleNamespace(dimensions=_dimensions_payload()))).derive(_rules())

    assert fenced_dimensions == structured_dimensions


def test_llm_rubric_deriver_accepts_pretty_printed_multi_line_fenced_json() -> None:
    fenced = "```json\n" + json.dumps(_dimensions_payload(), indent=2) + "\n```"

    dimensions = LLMRubricDeriver(predictor=_FakePredictor(SimpleNamespace(dimensions=fenced))).derive(_rules())

    assert dimensions == (
        dimension("Clarity", descriptor="The item is easy to understand."),
        dimension("Actionability", descriptor="The item says what to build."),
    )


@pytest.mark.parametrize(
    ("payload", "expected_message"),
    [
        ("not json", "The strong model returned invalid rubric JSON:"),
        (json.dumps({"dimensions": []}), "The strong model must return a JSON array of rubric dimensions."),
        (json.dumps(["not an object"]), "Rubric dimension #1 from the strong model must be an object."),
        (
            json.dumps([{"name": "Clarity", "descriptor": "Clear.", "anchors": ["one", "two"]}]),
            "The strong model returned an invalid rubric dimension #1: Rubric dimension 'Clarity' must define exactly 10 anchors",
        ),
        (
            json.dumps(
                [
                    dimension_payload("Clarity", descriptor="Clear."),
                    dimension_payload("clarity", descriptor="Again."),
                ]
            ),
            "The strong model returned an invalid rubric: Rubric dimension name 'clarity' duplicates 'Clarity'.",
        ),
        (
            json.dumps([]),
            "The strong model returned an invalid rubric: A Rubric Version must define at least one quality dimension.",
        ),
    ],
)
def test_llm_rubric_deriver_reports_malformed_model_output_as_readable_error(payload: str, expected_message: str) -> None:
    predictor = _FakePredictor(SimpleNamespace(dimensions=payload))

    with pytest.raises(LLMResponseError) as exc_info:
        LLMRubricDeriver(predictor=predictor).derive(_rules())

    assert str(exc_info.value).startswith(expected_message)


def test_llm_rubric_deriver_reports_missing_response_field() -> None:
    predictor = _FakePredictor(SimpleNamespace(other="value"))

    with pytest.raises(LLMResponseError, match="missing: dimensions"):
        LLMRubricDeriver(predictor=predictor).derive(_rules())


def test_llm_rubric_deriver_defaults_to_dspy_predictor_for_rubric_discovery_signature(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    constructed_signatures: list[object] = []
    calls: list[dict[str, object]] = []
    sentinel_lm = object()

    class _CapturingPredictor:
        def __init__(self, signature: object) -> None:
            constructed_signatures.append(signature)

        def __call__(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return SimpleNamespace(dimensions=json.dumps(_dimensions_payload()))

    class _NoopContext:
        def __init__(self, **kwargs: object) -> None:
            pass

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(dspy, "Predict", _CapturingPredictor)
    monkeypatch.setattr(dspy, "context", _NoopContext)
    deriver = LLMRubricDeriver(lm_factory=lambda: sentinel_lm)  # type: ignore[arg-type,return-value]

    dimensions = deriver.derive(_rules())

    assert constructed_signatures == [RubricDiscoverySignature]
    assert len(calls) == 1
    assert isinstance(calls[0]["rules"], str)
    assert dimensions == (
        dimension("Clarity", descriptor="The item is easy to understand."),
        dimension("Actionability", descriptor="The item says what to build."),
    )


def test_llm_rubric_deriver_builds_lm_lazily_once_and_uses_dspy_context(monkeypatch: pytest.MonkeyPatch) -> None:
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
    predictor = _FakePredictor(SimpleNamespace(dimensions=json.dumps(_dimensions_payload())))
    deriver = LLMRubricDeriver(predictor=predictor, lm_factory=factory)  # type: ignore[arg-type]

    deriver.derive(_rules())
    deriver.derive(_rules())

    assert built == [sentinel_lm]
    assert contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]


def test_llm_rubric_deriver_surfaces_config_error_before_calling_model() -> None:
    calls: list[object] = []

    def predictor(**kwargs: object) -> object:
        calls.append(kwargs)
        return SimpleNamespace(dimensions=json.dumps(_dimensions_payload()))

    def factory() -> object:
        raise LLMConfigError("Strong LLM role: LLM_STRONG_MODEL is not set.")

    deriver = LLMRubricDeriver(predictor=predictor, lm_factory=factory)  # type: ignore[arg-type]

    with pytest.raises(LLMConfigError, match="LLM_STRONG_MODEL is not set"):
        deriver.derive(_rules())

    assert calls == []
