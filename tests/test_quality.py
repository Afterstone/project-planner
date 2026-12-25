"""Tests for the DSPy item quality judge."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import dspy
import pytest

from project_planner.judge_rules import DEFAULT_RULE_SET, JudgeRule, JudgeRuleSet, render_instructions
from project_planner.quality import ItemQualityJudge, QualityAssessment, QualityReviewError


class _FakePredictor:
    def __init__(self, result: object) -> None:
        self._result = result
        self.calls: list[dict[str, str]] = []

    def __call__(self, *, title: str, description: str) -> object:
        self.calls.append({"title": title, "description": description})
        return self._result


def test_judge_returns_structured_assessment_and_passes_description() -> None:
    prediction = dspy.Prediction(
        is_well_written=True,
        score=4,
        feedback="Clear goal with acceptance criteria.",
        suggested_description="",
    )
    predictor = _FakePredictor(prediction)
    judge = ItemQualityJudge(predictor=predictor)

    assessment = judge.judge(title="Add login", description="Users need to log in with email.")

    assert assessment == QualityAssessment(
        is_well_written=True,
        score=4,
        feedback="Clear goal with acceptance criteria.",
        suggested_description="",
    )
    assert predictor.calls == [{"title": "Add login", "description": "Users need to log in with email."}]


def test_judge_accepts_mapping_prediction_and_normalizes_values() -> None:
    predictor = _FakePredictor(
        {
            "is_well_written": "no",
            "score": "2",
            "feedback": " Missing acceptance criteria. ",
            "suggested_description": " Add acceptance criteria. ",
        }
    )
    judge = ItemQualityJudge(predictor=predictor)

    assessment = judge.judge(title="Add login", description="Do login")

    assert assessment.is_well_written is False
    assert assessment.score == 2
    assert assessment.feedback == "Missing acceptance criteria."
    assert assessment.suggested_description == "Add acceptance criteria."


@pytest.mark.parametrize(
    ("raw_score", "expected"),
    [(0, 1), (-3, 1), (9, 5), ("5", 5), (3, 3)],
)
def test_judge_clamps_score_to_one_through_five(raw_score: object, expected: int) -> None:
    prediction = SimpleNamespace(
        is_well_written=False,
        score=raw_score,
        feedback="Feedback",
        suggested_description="Suggestion",
    )
    judge = ItemQualityJudge(predictor=_FakePredictor(prediction))

    assert judge.judge(title="Item", description="Description").score == expected


def test_judge_rejects_invalid_score() -> None:
    prediction = SimpleNamespace(
        is_well_written=True,
        score="great",
        feedback="Feedback",
        suggested_description="Suggestion",
    )
    judge = ItemQualityJudge(predictor=_FakePredictor(prediction))

    with pytest.raises(QualityReviewError, match="invalid score"):
        judge.judge(title="Item", description="Description")


def test_judge_rejects_boolean_score() -> None:
    prediction = SimpleNamespace(
        is_well_written=True,
        score=True,
        feedback="Feedback",
        suggested_description="Suggestion",
    )
    judge = ItemQualityJudge(predictor=_FakePredictor(prediction))

    with pytest.raises(QualityReviewError, match="invalid score"):
        judge.judge(title="Item", description="Description")


def test_judge_rejects_invalid_boolean() -> None:
    prediction = SimpleNamespace(
        is_well_written="maybe",
        score=3,
        feedback="Feedback",
        suggested_description="Suggestion",
    )
    judge = ItemQualityJudge(predictor=_FakePredictor(prediction))

    with pytest.raises(QualityReviewError, match="is_well_written"):
        judge.judge(title="Item", description="Description")


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (True, True),
        (False, False),
        ("true", True),
        (" TRUE ", True),
        ("yes", True),
        (" YES ", True),
        ("1", True),
        ("false", False),
        (" FALSE ", False),
        ("no", False),
        (" No ", False),
        ("0", False),
    ],
)
def test_judge_coerces_well_written_boolean_truth_table(raw_value: object, expected: bool) -> None:
    prediction = SimpleNamespace(
        is_well_written=raw_value,
        score=3,
        feedback="Feedback",
        suggested_description="Suggestion",
    )
    judge = ItemQualityJudge(predictor=_FakePredictor(prediction))

    assessment = judge.judge(title="Item", description="Description")

    assert assessment.is_well_written is expected


def test_judge_rejects_incomplete_prediction() -> None:
    prediction = SimpleNamespace(is_well_written=True, score=3, feedback="Feedback")
    judge = ItemQualityJudge(predictor=_FakePredictor(prediction))

    with pytest.raises(QualityReviewError, match="incomplete quality review"):
        judge.judge(title="Item", description="Description")


def test_judge_builds_default_predictor_from_rendered_rules(monkeypatch: pytest.MonkeyPatch) -> None:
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
            return dspy.Prediction(is_well_written=True, score=5, feedback="Good", suggested_description="")

    monkeypatch.setattr(dspy, "Predict", _FakePredict)

    judge = ItemQualityJudge(rules=custom_rules)
    judge.judge(title="Item", description="Description")

    assert judge.rules == custom_rules
    assert len(captured) == 1
    assert captured[0].instructions == render_instructions(custom_rules)
    assert "Active rule: Require an owner." in captured[0].instructions
    assert "Disabled rule" not in captured[0].instructions


def test_judge_uses_default_rules_when_rules_are_not_given(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Any] = []

    class _FakePredict:
        def __init__(self, signature: dspy.Signature) -> None:
            captured.append(signature)

        def __call__(self, **kwargs: object) -> object:
            return dspy.Prediction(is_well_written=True, score=5, feedback="Good", suggested_description="")

    monkeypatch.setattr(dspy, "Predict", _FakePredict)

    judge = ItemQualityJudge()
    judge.judge(title="Item", description="Description")

    assert judge.rules == DEFAULT_RULE_SET
    assert DEFAULT_RULE_SET.enabled_rules[0].title in captured[0].instructions


def test_judge_uses_lm_context_when_lm_is_given(monkeypatch: pytest.MonkeyPatch) -> None:
    predictor = _FakePredictor(dspy.Prediction(is_well_written=True, score=5, feedback="Good", suggested_description=""))
    lm = dspy.LM("openai/test-model", api_key="test", model_type="chat")
    judge = ItemQualityJudge(predictor=predictor, lm=lm)
    contexts: list[Any] = []

    class _RecordingContext:
        def __init__(self, **kwargs: object) -> None:
            contexts.append(kwargs)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(dspy, "context", _RecordingContext)

    assessment = judge.judge(title="Item", description="Description")

    assert assessment.score == 5
    assert contexts == [{"lm": lm}]
    assert predictor.calls == [{"title": "Item", "description": "Description"}]
