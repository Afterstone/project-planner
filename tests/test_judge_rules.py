"""Tests for the configurable LLM judge rules domain."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.strategies import DrawFn, SearchStrategy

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


def _is_nonblank(value: str) -> bool:
    return bool(value.strip())


def _is_invalid_rule_id(value: str) -> bool:
    stripped = value.strip()
    return bool(stripped) and _RULE_ID_PATTERN.fullmatch(stripped) is None


_VALID_RULE_IDS: SearchStrategy[str] = st.from_regex(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", fullmatch=True)
_NONBLANK_TEXT: SearchStrategy[str] = st.text(min_size=1, max_size=20).filter(_is_nonblank)
_RULE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")
_PADDING = st.sampled_from(("", " ", "  ", "\t", "\n"))


@st.composite
def _padded_text(draw: DrawFn, values: SearchStrategy[str]) -> str:
    value = draw(values)
    return f"{draw(_PADDING)}{value}{draw(_PADDING)}"


_RULE_ID_WITH_PADDING = _padded_text(_VALID_RULE_IDS)
_RULE_TEXT = _padded_text(_NONBLANK_TEXT)


@st.composite
def _rule_sets(draw: DrawFn, *, min_size: int = 1, max_size: int = 5) -> JudgeRuleSet:
    ids = draw(st.lists(_VALID_RULE_IDS, unique=True, min_size=min_size, max_size=max_size))
    enabled_flags = draw(st.lists(st.booleans(), min_size=len(ids), max_size=len(ids)))
    if not any(enabled_flags):
        enabled_flags[0] = True
    rules: list[JudgeRule] = []
    for rule_id, is_enabled in zip(ids, enabled_flags, strict=True):
        rules.append(
            JudgeRule(
                id=draw(_padded_text(st.just(rule_id))),
                title=draw(_RULE_TEXT),
                instruction=draw(_RULE_TEXT),
                enabled=is_enabled,
            )
        )
    return JudgeRuleSet(tuple(rules))


@st.composite
def _invalid_rule_ids(draw: DrawFn) -> tuple[object, str]:
    kind = draw(st.sampled_from(("not-a-string", "empty", "bad-format")))
    if kind == "not-a-string":
        raw_id = draw(st.one_of(st.none(), st.integers(), st.booleans(), st.lists(st.text(max_size=3), max_size=2)))
        return raw_id, f"Judge rule id must be a string, got {type(raw_id).__name__}."
    if kind == "empty":
        raw_id = draw(st.text(alphabet=" \t\n\r\f\v", max_size=5))
        return raw_id, "Judge rule id must not be empty."
    raw_id = draw(st.text(min_size=1, max_size=12).filter(_is_invalid_rule_id))
    return raw_id, (f"Judge rule id {raw_id.strip()!r} must be lowercase kebab-case (letters, digits, and single hyphens, starting with a letter).")


@st.composite
def _rule_sets_with_new_rule(draw: DrawFn) -> tuple[JudgeRuleSet, JudgeRule]:
    rule_set = draw(_rule_sets())
    new_id = draw(_VALID_RULE_IDS.filter(lambda rule_id: rule_id not in rule_set.ids))
    new_rule = JudgeRule(
        id=draw(_padded_text(st.just(new_id))),
        title=draw(_RULE_TEXT),
        instruction=draw(_RULE_TEXT),
        enabled=draw(st.booleans()),
    )
    return rule_set, new_rule


@st.composite
def _rule_sets_with_replacement(draw: DrawFn) -> tuple[JudgeRuleSet, JudgeRule, JudgeRule]:
    rule_set = draw(_rule_sets())
    target = draw(st.sampled_from(rule_set.rules))
    replacement = JudgeRule(
        id=draw(_padded_text(st.just(target.id))),
        title=draw(_RULE_TEXT),
        instruction=draw(_RULE_TEXT),
        enabled=True,
    )
    return rule_set, target, replacement


@st.composite
def _update_cases(draw: DrawFn) -> tuple[JudgeRuleSet, JudgeRule, str | None, str | None, bool | None]:
    rule_set = draw(_rule_sets())
    target = draw(st.sampled_from(rule_set.rules))
    title = draw(st.one_of(st.none(), _RULE_TEXT))
    instruction = draw(st.one_of(st.none(), _RULE_TEXT))
    enabled = draw(st.one_of(st.none(), st.booleans()))
    return rule_set, target, title, instruction, enabled


@st.composite
def _rule_sets_with_removal_target(draw: DrawFn) -> tuple[JudgeRuleSet, JudgeRule]:
    rule_set = draw(_rule_sets())
    target = draw(st.sampled_from(rule_set.rules))
    return rule_set, target


@st.composite
def _apply_cases(draw: DrawFn) -> tuple[JudgeRuleSet, tuple[RulePatch, ...]]:
    other_ids = draw(st.lists(_VALID_RULE_IDS.filter(lambda rule_id: rule_id != "guard"), unique=True, max_size=4))
    new_ids = draw(
        st.lists(
            _VALID_RULE_IDS.filter(lambda rule_id: rule_id != "guard" and rule_id not in other_ids),
            unique=True,
            max_size=3,
        )
    )
    guard = JudgeRule(id="guard", title="Guard", instruction="Always enabled.")
    other_rules: list[JudgeRule] = []
    enabled_flags = draw(st.lists(st.booleans(), min_size=len(other_ids), max_size=len(other_ids)))
    for rule_id, is_enabled in zip(other_ids, enabled_flags, strict=True):
        other_rules.append(
            JudgeRule(
                id=draw(_padded_text(st.just(rule_id))),
                title=draw(_RULE_TEXT),
                instruction=draw(_RULE_TEXT),
                enabled=is_enabled,
            )
        )
    base = JudgeRuleSet((guard, *other_rules))
    patch_count = draw(st.integers(min_value=0, max_value=6))
    known_ids = list(other_ids)
    next_new_index = 0
    patches: list[RulePatch] = []
    for _ in range(patch_count):
        can_add_new = next_new_index < len(new_ids)
        can_update = bool(known_ids)
        if not can_add_new and not can_update:
            break
        add_new = can_add_new and (not can_update or draw(st.booleans()))
        if add_new:
            patch_id = new_ids[next_new_index]
            next_new_index += 1
            known_ids.append(patch_id)
            patches.append(
                RulePatch(
                    id=patch_id,
                    title=draw(_RULE_TEXT),
                    instruction=draw(_RULE_TEXT),
                    enabled=draw(st.one_of(st.none(), st.booleans())),
                )
            )
        else:
            patch_id = draw(st.sampled_from(known_ids))
            patches.append(
                RulePatch(
                    id=patch_id,
                    title=draw(st.one_of(st.none(), _RULE_TEXT)),
                    instruction=draw(st.one_of(st.none(), _RULE_TEXT)),
                    enabled=draw(st.one_of(st.none(), st.booleans())),
                )
            )
    return base, tuple(patches)


def _expected_apply(base: JudgeRuleSet, patches: tuple[RulePatch, ...]) -> JudgeRuleSet:
    rules_by_id = {rule.id: rule for rule in base.rules}
    order = [rule.id for rule in base.rules]
    for patch in patches:
        existing = rules_by_id.get(patch.id)
        if existing is None:
            assert patch.title is not None
            assert patch.instruction is not None
            rule = JudgeRule(
                id=patch.id,
                title=patch.title,
                instruction=patch.instruction,
                enabled=True if patch.enabled is None else patch.enabled,
            )
            order.append(patch.id)
        else:
            rule = JudgeRule(
                id=existing.id,
                title=existing.title if patch.title is None else patch.title,
                instruction=existing.instruction if patch.instruction is None else patch.instruction,
                enabled=existing.enabled if patch.enabled is None else patch.enabled,
            )
        rules_by_id[patch.id] = rule
    return JudgeRuleSet(tuple(rules_by_id[rule_id] for rule_id in order))


@given(
    raw_id=_RULE_ID_WITH_PADDING,
    title=_RULE_TEXT,
    instruction=_RULE_TEXT,
    enabled=st.booleans(),
)
def test_judge_rule_normalizes_valid_values(raw_id: str, title: str, instruction: str, enabled: bool) -> None:
    rule = JudgeRule(id=raw_id, title=title, instruction=instruction, enabled=enabled)

    assert rule.id == raw_id.strip()
    assert rule.title == title.strip()
    assert rule.instruction == instruction.strip()
    assert rule.enabled is enabled


@given(case=_invalid_rule_ids())
@example(case=(1, "Judge rule id must be a string, got int."))
@example(case=("", "Judge rule id must not be empty."))
@example(case=("1bad", "Judge rule id '1bad' must be lowercase kebab-case (letters, digits, and single hyphens, starting with a letter)."))
@example(case=("bad--id", "Judge rule id 'bad--id' must be lowercase kebab-case (letters, digits, and single hyphens, starting with a letter)."))
def test_judge_rule_rejects_invalid_ids(case: tuple[object, str]) -> None:
    raw_id, message = case

    with pytest.raises(RuleValidationError) as exc_info:
        JudgeRule(id=cast("Any", raw_id), title="Title", instruction="Instruction.")

    assert str(exc_info.value) == message


def test_rule_patch_normalizes_text_and_preserves_enabled_flag() -> None:
    enabled_patch = RulePatch(id="  clarity  ", title="  Clarity  ", instruction="  Be clear.  ", enabled=True)
    disabled_patch = RulePatch(id="clarity", title="Clarity", instruction="Be clear.", enabled=False)

    assert enabled_patch.id == "clarity"
    assert enabled_patch.title == "Clarity"
    assert enabled_patch.instruction == "Be clear."
    assert enabled_patch.enabled is True
    assert disabled_patch.enabled is False


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"id": "ok", "title": "  "}, "title must not be empty"),
        ({"id": "ok", "instruction": "  "}, "instruction must not be empty"),
        ({"id": "ok", "enabled": 1}, "enabled must be a boolean"),
    ],
)
def test_rule_patch_rejects_invalid_values(kwargs: Mapping[str, object], message: str) -> None:
    with pytest.raises(RuleValidationError, match=message):
        RulePatch(**cast("dict[str, Any]", kwargs))


@given(rule_set=_rule_sets())
def test_rule_set_exposes_ordered_rules_and_enabled_subset(rule_set: JudgeRuleSet) -> None:
    assert rule_set.rules == tuple(rule_set)
    assert len(rule_set) == len(rule_set.rules)
    assert rule_set.ids == tuple(rule.id for rule in rule_set.rules)
    assert len(set(rule_set.ids)) == len(rule_set.ids)
    assert rule_set.enabled_rules == tuple(rule for rule in rule_set.rules if rule.enabled)
    assert rule_set.enabled_rules
    for rule in rule_set.rules:
        assert rule_set.get(rule.id) == rule
        assert rule_set.require(rule.id) == rule


@given(case=_rule_sets_with_new_rule())
def test_with_rule_appends_new_rule_and_preserves_order(case: tuple[JudgeRuleSet, JudgeRule]) -> None:
    rule_set, new_rule = case
    original = rule_set.rules

    updated = rule_set.with_rule(new_rule)

    assert updated.rules == (*original, new_rule)
    assert updated.ids == (*rule_set.ids, new_rule.id)
    assert rule_set.rules == original


@given(case=_rule_sets_with_replacement())
def test_with_rule_replaces_existing_rule_in_place(case: tuple[JudgeRuleSet, JudgeRule, JudgeRule]) -> None:
    rule_set, target, replacement = case
    original = rule_set.rules

    updated = rule_set.with_rule(replacement)

    assert updated.rules == tuple(replacement if rule.id == target.id else rule for rule in original)
    assert updated.ids == rule_set.ids
    assert rule_set.rules == original


@given(case=_update_cases())
def test_update_preserves_omitted_fields_and_immutability(
    case: tuple[JudgeRuleSet, JudgeRule, str | None, str | None, bool | None],
) -> None:
    rule_set, target, title, instruction, enabled = case
    original = rule_set.rules
    expected_rule = JudgeRule(
        id=target.id,
        title=target.title if title is None else title.strip(),
        instruction=target.instruction if instruction is None else instruction.strip(),
        enabled=target.enabled if enabled is None else enabled,
    )
    another_rule_stays_enabled = any(rule.enabled for rule in rule_set.rules if rule.id != target.id)
    if not (another_rule_stays_enabled or expected_rule.enabled):
        with pytest.raises(RuleValidationError, match="At least one judge rule must be enabled"):
            rule_set.update(target.id, title=title, instruction=instruction, enabled=enabled)
    else:
        updated = rule_set.update(target.id, title=title, instruction=instruction, enabled=enabled)
        assert updated.rules == tuple(expected_rule if rule.id == target.id else rule for rule in original)
        assert updated.ids == rule_set.ids
        assert updated.require(target.id) == expected_rule

    assert rule_set.rules == original


@given(case=_rule_sets_with_removal_target())
def test_without_rule_removes_target_preserving_order(case: tuple[JudgeRuleSet, JudgeRule]) -> None:
    rule_set, target = case
    original = rule_set.rules
    remaining = tuple(rule for rule in rule_set.rules if rule.id != target.id)

    if not any(rule.enabled for rule in remaining):
        with pytest.raises(RuleValidationError, match="At least one judge rule must be enabled"):
            rule_set.without_rule(target.id)
    else:
        updated = rule_set.without_rule(target.id)
        assert updated.rules == remaining
        assert updated.ids == tuple(rule.id for rule in remaining)
        assert updated.get(target.id) is None

    assert rule_set.rules == original


@given(case=_apply_cases())
@example(
    case=(
        JudgeRuleSet((JudgeRule(id="one", title="One", instruction="First."),)),
        (
            RulePatch(id="one", instruction="Revised first."),
            RulePatch(id="two", title="Two", instruction="Second."),
            RulePatch(id="three", title="Three", instruction="Third.", enabled=False),
        ),
    )
)
@example(
    case=(
        JudgeRuleSet(
            (
                JudgeRule(id="one", title="One", instruction="First.", enabled=False),
                JudgeRule(id="active", title="Active", instruction="Active rule."),
            )
        ),
        (RulePatch(id="one", title="Renamed"), RulePatch(id="one", instruction="Revised first.")),
    )
)
@example(
    case=(
        JudgeRuleSet(
            (
                JudgeRule(id="one", title="One", instruction="First."),
                JudgeRule(id="two", title="Two", instruction="Second.", enabled=False),
                JudgeRule(id="active", title="Active", instruction="Active rule."),
            )
        ),
        (RulePatch(id="one", enabled=False), RulePatch(id="two", enabled=True)),
    )
)
def test_apply_matches_sequential_reference(case: tuple[JudgeRuleSet, tuple[RulePatch, ...]]) -> None:
    base, patches = case
    original = base.rules

    assert base.apply(patches) == _expected_apply(base, patches)
    assert base.rules == original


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


@given(rule_set=_rule_sets())
@example(
    rule_set=JudgeRuleSet(
        (
            JudgeRule(id="one", title="First", instruction="Check one."),
            JudgeRule(id="two", title="Second", instruction="Check two.", enabled=False),
            JudgeRule(id="three", title="Third", instruction="Check three."),
        )
    )
)
def test_render_instructions_uses_enabled_rules_in_order(rule_set: JudgeRuleSet) -> None:
    expected_lines = [TASK_INSTRUCTION, "", "Rules:"]
    expected_lines.extend(f"{index}. {rule.title}: {rule.instruction}" for index, rule in enumerate(rule_set.enabled_rules, start=1))

    assert render_instructions(rule_set) == "\n".join(expected_lines)


def test_rule_errors_share_a_base_error() -> None:
    assert issubclass(RuleValidationError, JudgeRulesError)
    assert issubclass(RuleFileError, JudgeRulesError)
