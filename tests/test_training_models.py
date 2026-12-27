"""Domain tests for the training vertical's provenance type."""

from __future__ import annotations

import pytest

from project_planner.training import GenerationValidationError, ItemType, Provenance, RubricValidationError, RunKind
from project_planner.training.models import ITEM_TYPE_DEFINITIONS, validate_dimensions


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


def test_item_type_parse_accepts_values_and_members_and_rejects_unknown_values() -> None:
    assert ItemType.parse("user_story") is ItemType.USER_STORY
    assert ItemType.parse(ItemType.BUG) is ItemType.BUG

    with pytest.raises(GenerationValidationError, match="Unknown Item Type 'epic'\\. Expected one of: user_story, bug, incident, change_request, issue\\."):
        ItemType.parse("epic")
    with pytest.raises(GenerationValidationError, match="Unknown Item Type 42"):
        ItemType.parse(42)


def test_item_type_definitions_cover_every_item_type_with_a_label_and_writing_form() -> None:
    assert set(ITEM_TYPE_DEFINITIONS) == set(ItemType)
    assert {item_type: definition.label for item_type, definition in ITEM_TYPE_DEFINITIONS.items()} == {
        ItemType.USER_STORY: "User story",
        ItemType.BUG: "Bug",
        ItemType.INCIDENT: "Incident",
        ItemType.CHANGE_REQUEST: "Change request",
        ItemType.ISSUE: "Issue",
    }
    assert all(definition.writing_form.strip() for definition in ITEM_TYPE_DEFINITIONS.values())
    assert "As a" in ITEM_TYPE_DEFINITIONS[ItemType.USER_STORY].writing_form


def test_run_kind_has_generation_value() -> None:
    assert {member.name: member.value for member in RunKind} == {"GENERATION": "generation"}
