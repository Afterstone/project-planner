"""Tests for the DSPy conversational item refiner."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import dspy
import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.strategies import DrawFn

import project_planner.refinement as refinement_module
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


_SENTINELS = ("none", "n/a", "no questions", "no open questions")
_QUESTION_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 ?.,'()-"
_MESSAGE_ROLES = st.sampled_from(("user", "assistant"))
_CANDIDATE_ROLES = st.sampled_from(("user", "assistant", "system", ""))
_CANDIDATE_CONTENTS = st.one_of(
    st.text(alphabet=" \t\n\r", min_size=0, max_size=3),
    st.text(min_size=1, max_size=12),
)


def _is_valid_question(value: str) -> bool:
    stripped = value.strip()
    return bool(stripped) and stripped.casefold() not in _SENTINELS and not stripped.startswith(("- ", "* "))


_QUESTION_TEXT = st.text(alphabet=_QUESTION_ALPHABET, min_size=1, max_size=16).filter(_is_valid_question)


@st.composite
def _conversations(draw: DrawFn) -> list[ConversationMessage]:
    count = draw(st.integers(min_value=0, max_value=5))
    return [ConversationMessage(role=draw(_MESSAGE_ROLES), content=draw(st.text(max_size=20))) for _ in range(count)]


@st.composite
def _conversation_candidates(draw: DrawFn) -> list[ConversationMessage]:
    count = draw(st.integers(min_value=0, max_value=5))
    return [ConversationMessage(role=draw(_CANDIDATE_ROLES), content=draw(_CANDIDATE_CONTENTS)) for _ in range(count)]


@st.composite
def _open_question_lines(draw: DrawFn) -> tuple[str, str | None]:
    kind = draw(st.sampled_from(("question", "sentinel", "blank")))
    if kind == "blank":
        return draw(st.text(alphabet=" \t", max_size=4)), None
    if kind == "question":
        question = draw(_QUESTION_TEXT)
        expected: str | None = question.strip()
        text = question
    else:
        sentinel = draw(st.sampled_from(_SENTINELS))
        text = "".join(draw(st.sampled_from((char, char.upper()))) for char in sentinel)
        expected = None
    bullets = draw(st.lists(st.sampled_from(("- ", "* ")), max_size=3))
    padding_left = draw(st.text(alphabet=" \t", max_size=2))
    padding_right = draw(st.text(alphabet=" \t", max_size=2))
    return f"{padding_left}{''.join(bullets)}{text}{padding_right}", expected


@st.composite
def _open_question_cases(draw: DrawFn) -> tuple[object, tuple[str, ...]]:
    descriptors = draw(st.lists(_open_question_lines(), max_size=8))
    raw_lines = [line for line, _ in descriptors]
    expected = tuple(question for _, question in descriptors if question is not None)
    form = draw(st.sampled_from(("string", "list", "tuple")))
    if form == "string":
        separator = draw(st.sampled_from(("\n", "\r\n", "\n\n")))
        return separator.join(raw_lines), expected
    if form == "list":
        return list(raw_lines), expected
    return tuple(raw_lines), expected


def _expected_conversation_error(messages: list[ConversationMessage]) -> str | None:
    for message in messages:
        if message.role not in {"user", "assistant"}:
            return f"Unsupported conversation role: {message.role!r}."
        if not message.content.strip():
            return "Conversation messages cannot be empty."
    if messages and messages[-1].role != "user":
        return "The conversation must end with a reviewer message."
    return None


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


@given(case=_open_question_cases())
@example(
    case=(
        "What is the goal?\n\nNone\n\n- Who owns the follow-up?\n\n  * N/A\n\n* When is it due?  \n",
        ("What is the goal?", "Who owns the follow-up?", "When is it due?"),
    )
)
@example(case=("- None\n- * N/A\n- Who owns the follow-up?\n", ("Who owns the follow-up?",)))
def test_open_questions_normalizes_and_filters_lines(case: tuple[object, tuple[str, ...]]) -> None:
    raw, expected = case

    result = refinement_module._open_questions(raw)

    assert result == expected
    assert refinement_module._open_questions(list(result)) == result


@given(
    raw=st.one_of(st.none(), st.integers(), st.booleans(), st.floats(), st.dictionaries(st.text(max_size=3), st.integers(), max_size=2), st.binary(max_size=3))
)
@example(raw=None)
@example(raw=3)
@example(raw={"question": "?"})
def test_open_questions_rejects_invalid_values(raw: object) -> None:
    with pytest.raises(LLMResponseError) as exc_info:
        refinement_module._open_questions(raw)

    assert str(exc_info.value) == f"The LLM returned an invalid open_questions value: {raw!r}."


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


@given(messages=_conversation_candidates())
@example(messages=[ConversationMessage(role="assistant", content="Hi")])
@example(messages=[ConversationMessage(role="user", content="   ")])
@example(messages=[])
def test_refiner_validates_conversation(messages: list[ConversationMessage]) -> None:
    prediction = dspy.Prediction(reply="Reply", score=3, is_ready=False, open_questions="", suggested_description="")
    predictor = _FakePredictor(prediction)
    refiner = ItemRefiner(predictor=predictor)
    expected_error = _expected_conversation_error(messages)

    if expected_error is not None:
        with pytest.raises(RefinementError) as exc_info:
            _refine_bounded(refiner, title="Item", description="Body", messages=messages)
        assert str(exc_info.value) == expected_error
        assert predictor.calls == []
    else:
        result = _refine_bounded(refiner, title="Item", description="Body", messages=messages)
        assert result.status.score == 3
        assert predictor.calls == [{"title": "Item", "description": "Body", "conversation": format_conversation(messages)}]


@given(messages=_conversations())
@example(messages=[])
@example(messages=_messages())
def test_format_conversation_labels_and_strips_messages(messages: list[ConversationMessage]) -> None:
    if not messages:
        assert format_conversation(messages) == "(no conversation yet — open the conversation now)"
    else:
        labels = {"user": "Reviewer", "assistant": "Assistant"}
        expected = "\n\n".join(f"{labels[message.role]}: {message.content.strip()}" for message in messages)
        assert format_conversation(messages) == expected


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
