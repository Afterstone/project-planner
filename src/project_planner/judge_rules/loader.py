"""Load and validate judge rules from YAML files."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import cast

import yaml

from project_planner.config import PROJECT_ROOT
from project_planner.judge_rules.defaults import DEFAULT_RULE_SET
from project_planner.judge_rules.models import JudgeRule, JudgeRuleSet, RuleFileError, RuleValidationError

__all__ = [
    "DEFAULT_RULES_PATH",
    "RULES_FILE_VERSION",
    "load_rule_file",
    "load_rule_set",
    "parse_rules_document",
    "resolve_rules_path",
]

RULES_FILE_VERSION = 1
DEFAULT_RULES_PATH = PROJECT_ROOT / "judge_rules.yaml"
_TOP_LEVEL_KEYS = frozenset({"version", "rules"})
_RULE_KEYS = frozenset({"id", "title", "instruction", "enabled"})


def resolve_rules_path(path: Path | str | None = None) -> Path | None:
    """Return the rules file to load.

    An explicitly configured path is always returned (and must exist when loaded). When no
    path is configured, the project's ``judge_rules.yaml`` is used if it exists; otherwise
    the built-in defaults apply.
    """
    if path is not None:
        return Path(path)
    return DEFAULT_RULES_PATH if DEFAULT_RULES_PATH.is_file() else None


def _invalid(message: str, *, source: str) -> RuleFileError:
    return RuleFileError(f"{source}: {message}")


def _parse_rule(raw_rule: object, *, index: int, source: str) -> JudgeRule:
    if not isinstance(raw_rule, Mapping):
        raise _invalid(f"rule #{index} must be a table.", source=source)
    rule_source = f"{source}: rule #{index}"
    raw_id = raw_rule.get("id")
    if isinstance(raw_id, str):
        rule_source = f"{source}: rule #{index} ({raw_id!r})"
    unknown_keys = sorted(set(raw_rule) - _RULE_KEYS)
    if unknown_keys:
        raise _invalid(f"unknown rule key(s): {', '.join(unknown_keys)}.", source=rule_source)
    missing = [key for key in ("id", "title", "instruction") if key not in raw_rule]
    if missing:
        raise _invalid(f"missing required key(s): {', '.join(missing)}.", source=rule_source)
    try:
        return JudgeRule(
            id=cast("str", raw_rule["id"]),
            title=cast("str", raw_rule["title"]),
            instruction=cast("str", raw_rule["instruction"]),
            enabled=cast("bool", raw_rule.get("enabled", True)),
        )
    except RuleValidationError as exc:
        raise _invalid(str(exc), source=rule_source) from exc


def _validate_top_level(document: Mapping[str, object], *, source: str) -> list[object]:
    unknown_top = sorted(set(document) - _TOP_LEVEL_KEYS)
    if unknown_top:
        raise _invalid(f"unknown top-level key(s): {', '.join(unknown_top)}.", source=source)
    version = document.get("version", RULES_FILE_VERSION)
    if isinstance(version, bool) or not isinstance(version, int) or version != RULES_FILE_VERSION:
        raise _invalid(f"unsupported rules file version {version!r}; expected {RULES_FILE_VERSION}.", source=source)
    raw_rules = document.get("rules")
    if raw_rules is None:
        raise _invalid("missing [[rules]] entries.", source=source)
    if not isinstance(raw_rules, list):
        raise _invalid("'rules' must be a list of rule mappings.", source=source)
    if not raw_rules:
        raise _invalid("at least one [[rules]] entry is required.", source=source)
    return raw_rules


def parse_rules_document(document: Mapping[str, object], *, source: str = "judge rules") -> JudgeRuleSet:
    """Validate a parsed YAML document and build a complete rule set."""
    raw_rules = _validate_top_level(document, source=source)
    rules = [_parse_rule(raw_rule, index=index, source=source) for index, raw_rule in enumerate(raw_rules, start=1)]
    try:
        return JudgeRuleSet(tuple(rules))
    except RuleValidationError as exc:
        raise _invalid(str(exc), source=source) from exc


def load_rule_file(path: Path | str) -> JudgeRuleSet:
    """Read, parse, and validate a YAML rules file.

    The file defines the complete active rule set. Built-in defaults are not merged into it,
    so deleting or disabling an entry actually removes that criterion from the judge.
    """
    rules_path = Path(path)
    try:
        raw_text = rules_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuleFileError(f"Could not read judge rules file {rules_path}: {exc}") from exc
    try:
        document = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise RuleFileError(f"Invalid YAML in judge rules file {rules_path}: {exc}") from exc
    if not isinstance(document, Mapping):
        raise RuleFileError(f"Judge rules file {rules_path} must contain a YAML mapping with a 'rules' list.")
    return parse_rules_document(cast("Mapping[str, object]", document), source=str(rules_path))


def load_rule_set(path: Path | str | None = None) -> JudgeRuleSet:
    """Load configured rules, falling back to built-in defaults when no file applies."""
    rules_path = resolve_rules_path(path)
    if rules_path is None:
        return DEFAULT_RULE_SET
    return load_rule_file(rules_path)
