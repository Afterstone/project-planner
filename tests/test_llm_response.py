"""Tests for the shared LLM response decoding helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from project_planner.llm_response import LLMResponseError, coerce_bool, coerce_score, require_fields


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
def test_coerce_bool_accepts_boolean_spellings(raw_value: object, expected: bool) -> None:
    assert coerce_bool(raw_value, field_name="is_ready") is expected


@pytest.mark.parametrize("raw_value", ["maybe", "", "2", 1, 0, None, 1.0, ["true"]])
def test_coerce_bool_rejects_other_values(raw_value: object) -> None:
    with pytest.raises(LLMResponseError, match="invalid is_ready value"):
        coerce_bool(raw_value, field_name="is_ready")


@pytest.mark.parametrize(
    ("raw_score", "minimum", "maximum", "expected"),
    [
        (1, 1, 5, 1),
        (5, 1, 5, 5),
        ("3", 1, 5, 3),
        (" 4 ", 1, 5, 4),
        (0, 1, 5, 1),
        (-3, 1, 5, 1),
        (9, 1, 5, 5),
        (8, 1, 10, 8),
        ("4", 1, 10, 4),
        (-2, 1, 10, 1),
        (12, 1, 10, 10),
    ],
)
def test_coerce_score_accepts_integer_scores_and_clamps_to_bounds(raw_score: object, minimum: int, maximum: int, expected: int) -> None:
    assert coerce_score(raw_score, minimum=minimum, maximum=maximum) == expected


@pytest.mark.parametrize("raw_score", [True, False, "great", "3.5", 3.0, None, [3]])
def test_coerce_score_rejects_non_integer_scores(raw_score: object) -> None:
    with pytest.raises(LLMResponseError, match="invalid score"):
        coerce_score(raw_score, minimum=1, maximum=5)


def test_require_fields_reads_mapping_and_attribute_predictions() -> None:
    assert require_fields({"score": 3, "is_ready": True}, "score", "is_ready") == (3, True)
    prediction = SimpleNamespace(score=3, is_ready=True)
    assert require_fields(prediction, "score", "is_ready") == (3, True)


def test_require_fields_reports_all_missing_fields_by_name() -> None:
    prediction = SimpleNamespace(reply="Reply", score=3)

    with pytest.raises(LLMResponseError, match=r"incomplete response; missing: is_ready, open_questions"):
        require_fields(prediction, "reply", "is_ready", "open_questions")


def test_require_fields_treats_none_as_missing() -> None:
    with pytest.raises(LLMResponseError, match="missing: suggested_description"):
        require_fields({"suggested_description": None}, "suggested_description")
