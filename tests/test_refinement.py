"""Tests for the DSPy conversational item refiner."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import dspy
import pytest

from project_planner.judge_rules import DEFAULT_RULE_SET, JudgeRule, JudgeRuleSet, render_instructions
from project_planner.llm_response import LLMResponseError
from project_planner.refinement import (
    ConversationMessage,
    ItemRefiner,
    RefinementError,
    RefinementResult,
    RefinementStatus,
    format_conversation,
)


class _FakePredictor:
    def __init__(self, result: object) -> None:
        self._result = result
        self.calls: list[dict[str, str]] = []

    def __call__(self, *, title: str, description: str, conversation: str) -> object:
        self.calls.append({"title": title, "description": description, "conversation": conversation})
        return self._result


def _messages() -> list[ConversationMessage]:
    return [
        ConversationMessage(role="assistant", content="What is the goal?"),
        ConversationMessage(role="user", content="Users should be able to reset their password."),
    ]


def _refine_bounded(
    refiner: ItemRefiner,
    *,
    title: str,
    description: str,
    messages: list[ConversationMessage],
    timeout: float = 2.0,
) -> RefinementResult:
    """Run refinement with a finite wall-clock guard so parser loops cannot hang the test suite."""
    results: list[RefinementResult] = []
    errors: list[Exception] = []
    done = threading.Event()

    def call() -> None:
        try:
            results.append(refiner.refine(title=title, description=description, messages=messages))
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    assert done.wait(timeout), f"refine did not finish within {timeout}s"
    worker.join(timeout)
    if errors:
        raise errors[0]
    return results[0]


def test_refiner_returns_reply_status_and_passes_transcript() -> None:
    prediction = dspy.Prediction(
        reply="Great. What should happen if the email is unknown?",
        score=3,
        is_ready=False,
        open_questions="What should happen if the email is unknown?",
        suggested_description="Users can reset their password by email.",
    )
    predictor = _FakePredictor(prediction)
    refiner = ItemRefiner(predictor=predictor)

    result = _refine_bounded(refiner, title="Password reset", description="Do password reset", messages=_messages())

    assert result == RefinementResult(
        message="Great. What should happen if the email is unknown?",
        status=RefinementStatus(
            is_ready=False,
            score=3,
            open_questions=("What should happen if the email is unknown?",),
            suggested_description="",
        ),
    )
    assert predictor.calls == [
        {
            "title": "Password reset",
            "description": "Do password reset",
            "conversation": "Assistant: What is the goal?\n\nReviewer: Users should be able to reset their password.",
        }
    ]


def test_refiner_opens_conversation_with_understanding_summary_when_no_messages() -> None:
    prediction = dspy.Prediction(
        reply="Here is what I understand so far: users need to reset passwords by email. What should happen for unknown emails?",
        score=2,
        is_ready=False,
        open_questions="What should happen for unknown emails?",
        suggested_description="",
    )
    predictor = _FakePredictor(prediction)
    refiner = ItemRefiner(predictor=predictor)

    result = _refine_bounded(refiner, title="Password reset", description="Do password reset", messages=[])

    assert result.message.startswith("Here is what I understand so far")
    assert result.status.open_questions == ("What should happen for unknown emails?",)
    assert len(predictor.calls) == 1
    assert predictor.calls[0]["title"] == "Password reset"
    assert predictor.calls[0]["description"] == "Do password reset"
    assert predictor.calls[0]["conversation"].startswith("(no conversation yet")


def test_refiner_returns_proposed_description_only_when_ready() -> None:
    prediction = dspy.Prediction(
        reply="That settles every open question. Please confirm this wording.",
        score=5,
        is_ready=True,
        open_questions="",
        suggested_description=" Users can reset their password by email; unknown emails show the same confirmation message. ",
    )
    refiner = ItemRefiner(predictor=_FakePredictor(prediction))

    result = _refine_bounded(refiner, title="Password reset", description="Body", messages=_messages())

    assert result.status.is_ready is True
    assert result.status.open_questions == ()
    assert result.status.suggested_description == "Users can reset their password by email; unknown emails show the same confirmation message."


def test_refiner_normalizes_mapping_prediction() -> None:
    predictor = _FakePredictor(
        {
            "reply": " The item is ready now. ",
            "score": "9",
            "is_ready": "yes",
            "open_questions": "- None\n- * N/A\n- Who owns the follow-up?\n",
            "suggested_description": " Updated description. ",
        }
    )
    refiner = ItemRefiner(predictor=predictor)

    result = _refine_bounded(refiner, title="Item", description="Body", messages=_messages())

    assert result.message == "The item is ready now."
    assert result.status.is_ready is True
    assert result.status.score == 9
    assert result.status.open_questions == ("Who owns the follow-up?",)
    assert result.status.suggested_description == "Updated description."


def test_refiner_parses_open_questions_across_blank_lines_and_sentinels() -> None:
    prediction = dspy.Prediction(
        reply="A few questions remain.",
        score=3,
        is_ready=False,
        open_questions="What is the goal?\n\nNone\n\n- Who owns the follow-up?\n\n  * N/A\n\n* When is it due?  \n",
        suggested_description="",
    )
    refiner = ItemRefiner(predictor=_FakePredictor(prediction))

    result = _refine_bounded(refiner, title="Item", description="Body", messages=_messages())

    assert result.status.open_questions == ("What is the goal?", "Who owns the follow-up?", "When is it due?")


@pytest.mark.parametrize(("raw_score", "expected"), [(0, 1), (-2, 1), (8, 8), (12, 10), ("4", 4), (2, 2)])
def test_refiner_clamps_score(raw_score: object, expected: int) -> None:
    prediction = SimpleNamespace(
        reply="Reply",
        score=raw_score,
        is_ready=False,
        open_questions="",
        suggested_description="Suggestion",
    )
    refiner = ItemRefiner(predictor=_FakePredictor(prediction))

    assert _refine_bounded(refiner, title="Item", description="Body", messages=_messages()).status.score == expected


@pytest.mark.parametrize(
    ("prediction", "match"),
    [
        (SimpleNamespace(reply="Reply", score="great", is_ready=False, open_questions="", suggested_description=""), "invalid score"),
        (SimpleNamespace(reply="Reply", score=True, is_ready=False, open_questions="", suggested_description=""), "invalid score"),
        (SimpleNamespace(reply="Reply", score=3, is_ready="maybe", open_questions="", suggested_description=""), "is_ready"),
        (SimpleNamespace(reply="Reply", score=3, is_ready=False, open_questions=object(), suggested_description=""), "open_questions"),
        (SimpleNamespace(reply="Reply", score=3, is_ready=False, open_questions=""), "incomplete"),
        (SimpleNamespace(reply="  ", score=3, is_ready=False, open_questions="", suggested_description=""), "empty refinement reply"),
        (SimpleNamespace(reply="Reply", score=5, is_ready=True, open_questions="", suggested_description="  "), "without a proposed description"),
    ],
)
def test_refiner_rejects_invalid_predictions(prediction: object, match: str) -> None:
    refiner = ItemRefiner(predictor=_FakePredictor(prediction))

    with pytest.raises(LLMResponseError, match=match):
        refiner.refine(title="Item", description="Body", messages=_messages())


@pytest.mark.parametrize(
    ("messages", "match"),
    [
        ([ConversationMessage(role="assistant", content="Hi")], "end with a reviewer message"),
        ([ConversationMessage(role="user", content="   ")], "cannot be empty"),
    ],
)
def test_refiner_validates_conversation(messages: list[ConversationMessage], match: str) -> None:
    predictor = _FakePredictor(dspy.Prediction(reply="Reply", score=3, is_ready=False, open_questions="", suggested_description=""))
    refiner = ItemRefiner(predictor=predictor)

    with pytest.raises(RefinementError, match=match):
        refiner.refine(title="Item", description="Body", messages=messages)
    assert predictor.calls == []


def test_format_conversation_labels_roles() -> None:
    assert format_conversation(_messages()) == ("Assistant: What is the goal?\n\nReviewer: Users should be able to reset their password.")
    assert "no conversation yet" in format_conversation([])


def test_refiner_defaults_to_default_rule_set(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Any] = []

    class _FakePredict:
        def __init__(self, signature: dspy.Signature) -> None:
            captured.append(signature)

    monkeypatch.setattr(dspy, "Predict", _FakePredict)

    refiner = ItemRefiner()

    assert refiner.rules == DEFAULT_RULE_SET
    assert len(captured) == 1
    instructions = captured[0].instructions
    assert render_instructions(DEFAULT_RULE_SET) in instructions
    for rule in DEFAULT_RULE_SET.enabled_rules:
        assert f"{rule.title}: {rule.instruction}" in instructions


def test_refiner_builds_default_predictor_from_rendered_rules(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Any] = []
    custom_rules = JudgeRuleSet(
        (
            JudgeRule(id="active-rule", title="Active rule", instruction="Require an owner."),
            JudgeRule(id="disabled-rule", title="Disabled rule", instruction="Never shown.", enabled=False),
        )
    )

    class _FakePredict:
        def __init__(self, signature: dspy.Signature) -> None:
            captured.append(signature)

        def __call__(self, **kwargs: object) -> object:
            return dspy.Prediction(
                reply="Reply",
                score=3,
                is_ready=False,
                open_questions="",
                suggested_description="",
            )

    monkeypatch.setattr(dspy, "Predict", _FakePredict)

    refiner = ItemRefiner(rules=custom_rules)
    _refine_bounded(refiner, title="Item", description="Body", messages=_messages())

    assert refiner.rules == custom_rules
    assert len(captured) == 1
    instructions = captured[0].instructions
    assert "grilling them" in instructions
    assert "Do not assume" in instructions
    assert "summarizing what you currently understand about the task" in instructions
    assert "conversation transcript is empty" in instructions
    assert "Recommended:" in instructions
    assert "suggested_description as an empty string" in instructions
    assert "score to an integer from 1 to 10" in instructions
    assert render_instructions(custom_rules) in instructions
    assert "Active rule: Require an owner." in instructions
    assert "Disabled rule" not in instructions


def test_refiner_uses_lm_context_when_lm_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor = _FakePredictor(dspy.Prediction(reply="Reply", score=4, is_ready=True, open_questions="", suggested_description="Proposed."))
    lm = dspy.LM("openai/test-model", api_key="test", model_type="chat")
    refiner = ItemRefiner(predictor=predictor, lm=lm)
    contexts: list[Any] = []

    class _RecordingContext:
        def __init__(self, **kwargs: object) -> None:
            contexts.append(kwargs)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(dspy, "context", _RecordingContext)

    result = _refine_bounded(refiner, title="Item", description="Body", messages=_messages())

    assert result.status.score == 4
    assert contexts == [{"lm": lm}]
    assert predictor.calls == [{"title": "Item", "description": "Body", "conversation": format_conversation(_messages())}]
