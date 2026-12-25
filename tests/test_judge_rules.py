"""Tests for the configurable LLM judge rules domain."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest

from project_planner.judge_rules import (
    DEFAULT_RULE_SET,
    DEFAULT_RULES_PATH,
    TASK_INSTRUCTION,
    JudgeRule,
    JudgeRulesError,
    JudgeRuleSet,
    RuleFileError,
    RulePatch,
    RuleValidationError,
    load_rule_file,
    load_rule_set,
    parse_rules_document,
    render_instructions,
    resolve_rules_path,
)


def _doc(*rules: dict[str, object], version: object = 1) -> dict[str, object]:
    return {"version": version, "rules": list(rules)}


def _rule(rule_id: str = "one", *, enabled: bool = True) -> dict[str, object]:
    return {"id": rule_id, "title": f"Title {rule_id}", "instruction": f"Instruction {rule_id}.", "enabled": enabled}


def test_default_rules_form_a_valid_rule_set() -> None:
    assert DEFAULT_RULE_SET.ids
    assert DEFAULT_RULE_SET.enabled_rules


def test_project_rules_file_is_valid() -> None:
    assert DEFAULT_RULES_PATH.is_file()
    rule_set = load_rule_file(DEFAULT_RULES_PATH)
    assert rule_set.ids
    assert rule_set.enabled_rules


def test_parse_rules_document_builds_complete_rule_set() -> None:
    rule_set = parse_rules_document(_doc(_rule("first"), _rule("second", enabled=False)))

    assert rule_set.ids == ("first", "second")
    assert [rule.enabled for rule in rule_set] == [True, False]
    assert [rule.id for rule in rule_set.enabled_rules] == ["first"]


def test_parse_rules_document_defaults_enabled_to_true_and_version_to_one() -> None:
    document = {"rules": [{"id": "one", "title": "Title", "instruction": "Instruction."}]}

    rule_set = parse_rules_document(document)

    assert rule_set.require("one").enabled is True


@pytest.mark.parametrize(
    ("document", "message"),
    [
        ({}, r"missing \[\[rules\]\]"),
        ({"rules": []}, "at least one"),
        ({"rules": "nope"}, "list of rule mappings"),
        ({"rules": [_rule()], "extra": 1}, "unknown top-level"),
        (_doc(_rule(), version=2), "unsupported rules file version"),
        (_doc(_rule(), version=True), "unsupported rules file version"),
    ],
)
def test_parse_rules_document_rejects_invalid_structure(document: dict[str, object], message: str) -> None:
    with pytest.raises(RuleFileError, match=message):
        parse_rules_document(document, source="rules.yaml")


@pytest.mark.parametrize(
    ("raw_rule", "message"),
    [
        ({"id": "one", "title": "Title"}, "missing required key"),
        ({**_rule(), "extra": 1}, "unknown rule key"),
        ({**_rule(), "id": "Not Valid"}, "kebab-case"),
        ({**_rule(), "title": "   "}, "title must not be empty"),
        ({**_rule(), "instruction": ""}, "instruction must not be empty"),
        ({**_rule(), "enabled": "yes"}, "enabled must be a boolean"),
        ({"id": 1, "title": "Title", "instruction": "Instruction."}, "id must be a string"),
    ],
)
def test_parse_rules_document_reports_rule_errors_with_context(raw_rule: object, message: str) -> None:
    with pytest.raises(RuleFileError, match=message) as exc_info:
        parse_rules_document({"rules": [raw_rule]}, source="rules.yaml")

    assert "rules.yaml: rule #1" in str(exc_info.value)


def test_parse_rules_document_rejects_duplicate_ids() -> None:
    with pytest.raises(RuleFileError, match="Duplicate judge rule id"):
        parse_rules_document(_doc(_rule("same"), _rule("same")))


def test_parse_rules_document_rejects_all_rules_disabled() -> None:
    with pytest.raises(RuleFileError, match="At least one judge rule must be enabled"):
        parse_rules_document(_doc(_rule("one", enabled=False)))


def test_load_rule_file_reads_yaml(tmp_path: Path) -> None:
    path = tmp_path / "rules.yaml"
    path.write_text(
        """
version: 1

rules:
  - id: clarity
    title: Clarity
    instruction: The item is clear.

  - id: testing
    title: Testing
    instruction: Testing is described.
    enabled: false
""",
        encoding="utf-8",
    )

    rule_set = load_rule_file(path)

    assert rule_set.ids == ("clarity", "testing")
    assert [rule.enabled for rule in rule_set] == [True, False]


def test_load_rule_file_reports_missing_and_malformed_files(tmp_path: Path) -> None:
    missing = tmp_path / "missing.yaml"
    with pytest.raises(RuleFileError, match="Could not read judge rules file"):
        load_rule_file(missing)

    malformed = tmp_path / "malformed.yaml"
    malformed.write_text("rules: [\n", encoding="utf-8")
    with pytest.raises(RuleFileError, match="Invalid YAML"):
        load_rule_file(malformed)

    not_a_mapping = tmp_path / "list.yaml"
    not_a_mapping.write_text("- just a list\n", encoding="utf-8")
    with pytest.raises(RuleFileError, match="must contain a YAML mapping"):
        load_rule_file(not_a_mapping)


def test_load_rule_set_uses_explicit_file_and_defaults_otherwise(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    custom = tmp_path / "custom.yaml"
    custom.write_text(
        "rules:\n  - id: custom\n    title: Custom\n    instruction: Check custom.\n",
        encoding="utf-8",
    )

    assert load_rule_set(custom).ids == ("custom",)
    assert load_rule_set() == load_rule_file(DEFAULT_RULES_PATH)
    assert resolve_rules_path(custom) == custom

    monkeypatch.setattr("project_planner.judge_rules.loader.DEFAULT_RULES_PATH", tmp_path / "absent.yaml")
    assert resolve_rules_path() is None
    assert load_rule_set() == DEFAULT_RULE_SET


def test_load_rule_set_explicit_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(RuleFileError, match="Could not read judge rules file"):
        load_rule_set(tmp_path / "nope.yaml")


def test_rule_set_supports_programmatic_append_replace_update_and_remove() -> None:
    base = JudgeRuleSet(
        (
            JudgeRule(id="one", title="One", instruction="First."),
            JudgeRule(id="stays", title="Stays", instruction="Still enabled."),
        )
    )

    appended = base.with_rule(JudgeRule(id="two", title="Two", instruction="Second."))
    replaced = appended.with_rule(JudgeRule(id="one", title="Updated", instruction="First updated."))
    updated = replaced.update("two", enabled=False, title="Disabled")
    removed = updated.without_rule("one")

    assert appended.ids == ("one", "stays", "two")
    assert base.require("one").title == "One"
    assert replaced.require("one").title == "Updated"
    assert updated.require("two") == JudgeRule(id="two", title="Disabled", instruction="Second.", enabled=False)
    assert removed.ids == ("stays", "two")
    assert removed.enabled_rules == (JudgeRule(id="stays", title="Stays", instruction="Still enabled."),)


def test_rule_set_apply_patches_updates_existing_and_adds_new_rules() -> None:
    base = JudgeRuleSet((JudgeRule(id="one", title="One", instruction="First."),))

    updated = base.apply(
        [
            RulePatch(id="one", instruction="Revised first."),
            RulePatch(id="two", title="Two", instruction="Second."),
            RulePatch(id="three", title="Three", instruction="Third.", enabled=False),
        ]
    )

    assert updated.ids == ("one", "two", "three")
    assert updated.require("one") == JudgeRule(id="one", title="One", instruction="Revised first.")
    assert updated.require("two").enabled is True
    assert updated.require("three").enabled is False
    assert base.ids == ("one",)


def test_rule_set_update_preserves_omitted_fields() -> None:
    base = JudgeRuleSet(
        (
            JudgeRule(id="one", title="One", instruction="First."),
            JudgeRule(id="active", title="Active", instruction="Active rule."),
        )
    )
    disabled = base.update("one", enabled=False)

    renamed = disabled.update("one", title="Renamed")

    assert renamed.require("one") == JudgeRule(id="one", title="Renamed", instruction="First.", enabled=False)
    assert disabled.require("one") == JudgeRule(id="one", title="One", instruction="First.", enabled=False)


def test_rule_set_update_replaces_instruction_and_preserves_other_fields() -> None:
    base = JudgeRuleSet(
        (
            JudgeRule(id="one", title="One", instruction="First.", enabled=False),
            JudgeRule(id="active", title="Active", instruction="Active rule."),
        )
    )

    updated = base.update("one", instruction="Revised first.")

    assert updated.require("one") == JudgeRule(id="one", title="One", instruction="Revised first.", enabled=False)
    assert base.require("one") == JudgeRule(id="one", title="One", instruction="First.", enabled=False)


def test_rule_set_update_can_toggle_enabled() -> None:
    base = JudgeRuleSet(
        (
            JudgeRule(id="one", title="One", instruction="First."),
            JudgeRule(id="two", title="Two", instruction="Second."),
        )
    )

    disabled = base.update("one", enabled=False)
    reenabled = disabled.update("one", enabled=True)

    assert disabled.require("one").enabled is False
    assert disabled.enabled_rules == (JudgeRule(id="two", title="Two", instruction="Second."),)
    assert reenabled.require("one").enabled is True
    assert reenabled.enabled_rules == base.enabled_rules


def test_rule_set_apply_preserves_omitted_fields_on_existing_rules() -> None:
    base = JudgeRuleSet(
        (
            JudgeRule(id="one", title="One", instruction="First.", enabled=False),
            JudgeRule(id="active", title="Active", instruction="Active rule."),
        )
    )
    original_one = base.require("one")

    renamed = base.apply([RulePatch(id="one", title="Renamed")])
    reworded = base.apply([RulePatch(id="one", instruction="Revised first.")])

    assert renamed.require("one") == JudgeRule(id="one", title="Renamed", instruction="First.", enabled=False)
    assert reworded.require("one") == JudgeRule(id="one", title="One", instruction="Revised first.", enabled=False)
    assert base.require("one") == original_one


def test_rule_set_apply_can_toggle_enabled_on_existing_rules() -> None:
    base = JudgeRuleSet(
        (
            JudgeRule(id="one", title="One", instruction="First."),
            JudgeRule(id="two", title="Two", instruction="Second.", enabled=False),
            JudgeRule(id="active", title="Active", instruction="Active rule."),
        )
    )
    original = base

    disabled = base.apply([RulePatch(id="one", enabled=False)])
    reenabled = base.apply([RulePatch(id="two", enabled=True)])

    assert disabled.require("one").enabled is False
    assert disabled.require("one").instruction == "First."
    assert reenabled.require("two") == JudgeRule(id="two", title="Two", instruction="Second.")
    assert base == original


def test_rule_set_apply_requires_title_and_instruction_for_new_rules() -> None:
    with pytest.raises(RuleValidationError, match="must define both 'title' and 'instruction'"):
        DEFAULT_RULE_SET.apply([RulePatch(id="new-rule", title="Title")])


def test_rule_set_rejects_invalid_operations() -> None:
    rule_set = JudgeRuleSet((JudgeRule(id="only", title="Only", instruction="Only rule."),))
    with pytest.raises(RuleValidationError, match="Unknown judge rule"):
        rule_set.update("missing", enabled=False)
    with pytest.raises(RuleValidationError, match="Unknown judge rule"):
        rule_set.without_rule("missing")
    with pytest.raises(RuleValidationError, match="At least one judge rule must be enabled"):
        rule_set.update("only", enabled=False)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"id": "", "title": "T", "instruction": "I"}, "id must not be empty"),
        ({"id": "1bad", "title": "T", "instruction": "I"}, "kebab-case"),
        ({"id": "bad--id", "title": "T", "instruction": "I"}, "kebab-case"),
        ({"id": "ok", "title": 1, "instruction": "I"}, "title must be a string"),
        ({"id": "ok", "title": "T", "instruction": " "}, "instruction must not be empty"),
        ({"id": "ok", "title": "T", "instruction": "I", "enabled": 1}, "enabled must be a boolean"),
    ],
)
def test_rule_model_rejects_invalid_values(kwargs: Mapping[str, object], message: str) -> None:
    with pytest.raises(RuleValidationError, match=message):
        JudgeRule(**cast("dict[str, Any]", kwargs))


def test_rule_set_rejects_non_rule_entries_and_duplicate_ids() -> None:
    with pytest.raises(RuleValidationError, match="JudgeRule instances"):
        JudgeRuleSet(cast("tuple[JudgeRule, ...]", ("not a rule",)))
    with pytest.raises(RuleValidationError, match="Duplicate judge rule id"):
        JudgeRuleSet((JudgeRule(id="same", title="A", instruction="A."), JudgeRule(id="same", title="B", instruction="B.")))


def test_render_instructions_uses_enabled_rules_in_order() -> None:
    rule_set = JudgeRuleSet(
        (
            JudgeRule(id="one", title="First", instruction="Check one."),
            JudgeRule(id="two", title="Second", instruction="Check two.", enabled=False),
            JudgeRule(id="three", title="Third", instruction="Check three."),
        )
    )

    instructions = render_instructions(rule_set)

    assert instructions.startswith(TASK_INSTRUCTION)
    assert "1. First: Check one." in instructions
    assert "2. Third: Check three." in instructions
    assert "Second" not in instructions
    assert "Check two." not in instructions


def test_rule_errors_share_a_base_error() -> None:
    assert issubclass(RuleValidationError, JudgeRulesError)
    assert issubclass(RuleFileError, JudgeRulesError)
