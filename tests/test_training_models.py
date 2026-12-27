"""Domain tests for the training vertical's provenance type."""

from __future__ import annotations

import pytest

from project_planner.training import Provenance


def test_provenance_has_real_and_synthetic_values() -> None:
    assert {member.name: member.value for member in Provenance} == {"REAL": "real", "SYNTHETIC": "synthetic"}


def test_provenance_rejects_invalid_value() -> None:
    with pytest.raises(ValueError):
        Provenance("other")
