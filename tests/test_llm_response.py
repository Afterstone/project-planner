"""Tests for the shared LLM response decoding helpers."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.strategies import DrawFn, SearchStrategy

from project_planner.llm_response import LLMResponseError, coerce_bool, coerce_score, require_fields

_TRUE_SPELLINGS = ("true", "yes", "1")
_FALSE_SPELLINGS = ("false", "no", "0")
_ACCEPTED_BOOL_SPELLINGS = (*_TRUE_SPELLINGS, *_FALSE_SPELLINGS)
_WHITESPACE = " \t\n\r\f\v"
_FIELD_NAMES = st.from_regex(r"[a-z][a-z0-9_]{0,7}", fullmatch=True)
_PREDICTION_VALUES = st.one_of(st.none(), st.booleans(), st.integers(), st.text(max_size=5))


@st.composite
def _accepted_bool_spellings(draw: DrawFn) -> tuple[object, bool]:
    token = draw(st.sampled_from(_ACCEPTED_BOOL_SPELLINGS))
    cased = "".join(draw(st.sampled_from((char, char.upper()))) for char in token)
    padding_left = draw(st.text(alphabet=_WHITESPACE, max_size=3))
    padding_right = draw(st.text(alphabet=_WHITESPACE, max_size=3))
    return f"{padding_left}{cased}{padding_right}", token in _TRUE_SPELLINGS


def _invalid_bool_values() -> SearchStrategy[object]:
    invalid_strings = st.text(max_size=20).filter(lambda value: value.strip().casefold() not in _ACCEPTED_BOOL_SPELLINGS)
    return st.one_of(
        st.integers(),
        st.floats(),
        st.none(),
        invalid_strings,
        st.lists(st.integers(), max_size=3),
        st.dictionaries(st.text(max_size=3), st.integers(), max_size=3),
        st.binary(max_size=4),
    )


@st.composite
def _bounds(draw: DrawFn) -> tuple[int, int]:
    minimum = draw(st.integers(min_value=-1000, max_value=1000))
    maximum = minimum + draw(st.integers(min_value=0, max_value=1000))
    return minimum, maximum


@st.composite
def _coerced_score_cases(draw: DrawFn) -> tuple[object, int, int, int]:
    minimum, maximum = draw(_bounds())
    score = draw(st.integers(min_value=-1000, max_value=1000))
    if draw(st.booleans()):
        raw_score: object = score
    else:
        padding_left = draw(st.text(alphabet=_WHITESPACE, max_size=3))
        padding_right = draw(st.text(alphabet=_WHITESPACE, max_size=3))
        raw_score = f"{padding_left}{score}{padding_right}"
    expected = max(minimum, min(maximum, score))
    return raw_score, minimum, maximum, expected


def _cannot_parse_as_int(value: str) -> bool:
    try:
        int(value.strip())
    except ValueError:
        return True
    return False


def _invalid_score_values() -> SearchStrategy[object]:
    invalid_strings = st.text(max_size=20).filter(_cannot_parse_as_int)
    return st.one_of(
        st.booleans(),
        st.floats(),
        st.none(),
        invalid_strings,
        st.lists(st.integers(), max_size=3),
        st.dictionaries(st.text(max_size=3), st.integers(), max_size=3),
        st.binary(max_size=4),
    )


@st.composite
def _require_fields_cases(draw: DrawFn) -> tuple[dict[str, object], tuple[str, ...]]:
    names = draw(st.lists(_FIELD_NAMES, unique=True, min_size=1, max_size=6))
    present_count = draw(st.integers(min_value=0, max_value=len(names)))
    present = {name: draw(_PREDICTION_VALUES) for name in names[:present_count]}
    requested = draw(st.lists(st.sampled_from(names), unique=True, max_size=len(names)))
    return present, tuple(requested)


@given(spelling=_accepted_bool_spellings())
@example(spelling=(True, True))
@example(spelling=(False, False))
@example(spelling=("true", True))
@example(spelling=(" TRUE ", True))
@example(spelling=("yes", True))
@example(spelling=(" YES ", True))
@example(spelling=("1", True))
@example(spelling=("false", False))
@example(spelling=(" FALSE ", False))
@example(spelling=("no", False))
@example(spelling=(" No ", False))
@example(spelling=("0", False))
def test_coerce_bool_accepts_boolean_spellings(spelling: tuple[object, bool]) -> None:
    raw_value, expected = spelling
    assert coerce_bool(raw_value, field_name="is_ready") is expected


@given(raw_value=_invalid_bool_values(), field_name=st.sampled_from(("is_ready", "is_well_written")))
@example(raw_value="maybe", field_name="is_ready")
@example(raw_value="", field_name="is_ready")
@example(raw_value="2", field_name="is_ready")
@example(raw_value=1, field_name="is_ready")
@example(raw_value=0, field_name="is_ready")
@example(raw_value=None, field_name="is_ready")
@example(raw_value=1.0, field_name="is_ready")
@example(raw_value=["true"], field_name="is_ready")
def test_coerce_bool_rejects_other_values(raw_value: object, field_name: str) -> None:
    with pytest.raises(LLMResponseError) as exc_info:
        coerce_bool(raw_value, field_name=field_name)
    assert str(exc_info.value) == f"The LLM returned an invalid {field_name} value: {raw_value!r}."


@given(case=_coerced_score_cases())
@example(case=(1, 1, 5, 1))
@example(case=(5, 1, 5, 5))
@example(case=("3", 1, 5, 3))
@example(case=(" 4 ", 1, 5, 4))
@example(case=(0, 1, 5, 1))
@example(case=(-3, 1, 5, 1))
@example(case=(9, 1, 5, 5))
@example(case=(8, 1, 10, 8))
@example(case=("4", 1, 10, 4))
@example(case=(-2, 1, 10, 1))
@example(case=(12, 1, 10, 10))
def test_coerce_score_accepts_integer_scores_and_clamps_to_bounds(case: tuple[object, int, int, int]) -> None:
    raw_score, minimum, maximum, expected = case
    assert coerce_score(raw_score, minimum=minimum, maximum=maximum) == expected


@given(raw_score=_invalid_score_values())
@example(raw_score=True)
@example(raw_score=False)
@example(raw_score="great")
@example(raw_score="3.5")
@example(raw_score=3.0)
@example(raw_score=None)
@example(raw_score=[3])
def test_coerce_score_rejects_non_integer_scores(raw_score: object) -> None:
    with pytest.raises(LLMResponseError) as exc_info:
        coerce_score(raw_score, minimum=1, maximum=5)
    assert str(exc_info.value) == f"The LLM returned an invalid score: {raw_score!r}."


@given(case=_require_fields_cases())
@example(case=({"score": 3, "is_ready": True}, ("score", "is_ready")))
@example(case=({"reply": "Reply", "score": 3}, ("reply", "is_ready", "open_questions")))
@example(case=({"suggested_description": None}, ("suggested_description",)))
def test_require_fields_reads_mapping_and_attribute_predictions(case: tuple[dict[str, object], tuple[str, ...]]) -> None:
    present, requested = case
    prediction = SimpleNamespace(**present)
    missing = [name for name in requested if name not in present or present[name] is None]

    for source in (present, prediction):
        if missing:
            with pytest.raises(LLMResponseError) as exc_info:
                require_fields(source, *requested)
            assert str(exc_info.value) == f"The LLM returned an incomplete response; missing: {', '.join(missing)}."
        else:
            assert require_fields(source, *requested) == tuple(present[name] for name in requested)
