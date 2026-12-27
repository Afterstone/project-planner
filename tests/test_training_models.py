"""Domain tests for the training vertical's provenance type."""

from __future__ import annotations

import pytest

from project_planner.training import Provenance, RubricValidationError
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
