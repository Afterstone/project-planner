"""Domain tests for the training vertical's provenance type."""

from __future__ import annotations

import pytest

from project_planner.training import (
    Provenance,
    RubricValidationError,
    TriageDimensionResult,
    TriageEvaluation,
    TriageValidationError,
    expected_writing_form,
    normalize_item_type,
)
from project_planner.training.models import validate_dimensions


def test_provenance_has_real_and_synthetic_values() -> None:
    assert {member.name: member.value for member in Provenance} == {"REAL": "real", "SYNTHETIC": "synthetic"}


def test_provenance_rejects_invalid_value() -> None:
    with pytest.raises(ValueError):
        Provenance("other")


@pytest.mark.parametrize(
    "dimensions",
    [
        pytest.param("not dimensions", id="str"),
        pytest.param(b"not dimensions", id="bytes"),
        pytest.param(None, id="none"),
        pytest.param(42, id="int"),
    ],
)
def test_validate_dimensions_rejects_strings_bytes_and_non_iterables(dimensions: object) -> None:
    with pytest.raises(RubricValidationError, match="must provide a list of quality dimensions"):
        validate_dimensions(dimensions)


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("user_story", "user_story"),
        ("User Story", "user_story"),
        ("change-request", "change_request"),
        ("  Bug  ", "bug"),
    ],
)
def test_item_type_normalization_and_expected_writing_form(raw: str, normalized: str) -> None:
    assert normalize_item_type(raw) == normalized
    assert expected_writing_form(raw) == ("User Story" if normalized == "user_story" else None)


def test_triage_evaluation_validates_scores_feedback_and_format_adherence() -> None:
    result = TriageDimensionResult(name=" Clarity ", score=8, feedback=" Clear. ")

    assert result == TriageDimensionResult(name="Clarity", score=8, feedback="Clear.")
    assert TriageEvaluation(dimensions=(result,), format_adherence=None).format_adherence is None
    assert TriageEvaluation(dimensions=(result,), format_adherence=True).format_adherence is True
    assert TriageDimensionResult(name="Clarity", score=1, feedback="Low.").score == 1
    assert TriageDimensionResult(name="Clarity", score=10, feedback="High.").score == 10
    for bad_score in (0, 11, True, "8"):
        with pytest.raises(TriageValidationError, match="must be"):
            TriageDimensionResult(name="Clarity", score=bad_score, feedback="Clear.")  # type: ignore[arg-type]
    with pytest.raises(TriageValidationError, match="at least one dimension result"):
        TriageEvaluation(dimensions=())
    with pytest.raises(TriageValidationError, match="duplicates"):
        TriageEvaluation(dimensions=(result, TriageDimensionResult(name="clarity", score=5, feedback="Again.")))
    with pytest.raises(TriageValidationError, match="Format Adherence"):
        TriageEvaluation(dimensions=(result,), format_adherence="yes")  # type: ignore[arg-type]
