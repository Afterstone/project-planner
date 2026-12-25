"""Core models and update operations for the LLM judge's configurable rules."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

__all__ = [
    "JudgeRule",
    "JudgeRuleSet",
    "JudgeRulesError",
    "RuleFileError",
    "RulePatch",
    "RuleValidationError",
]

_RULE_ID_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$")


class JudgeRulesError(RuntimeError):
    """Base error raised when judge rules cannot be loaded or validated."""


class RuleValidationError(JudgeRulesError):
    """Raised when a rule or rule set is malformed."""


class RuleFileError(JudgeRulesError):
    """Raised when a rules file cannot be read, parsed, or validated."""


def _validate_rule_id(value: object) -> str:
    if not isinstance(value, str):
        raise RuleValidationError(f"Judge rule id must be a string, got {type(value).__name__}.")
    rule_id = value.strip()
    if not rule_id:
        raise RuleValidationError("Judge rule id must not be empty.")
    if not _RULE_ID_PATTERN.fullmatch(rule_id):
        raise RuleValidationError(
            f"Judge rule id {rule_id!r} must be lowercase kebab-case (letters, digits, and single hyphens, starting with a letter)."
        )
    return rule_id


def _validate_text(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise RuleValidationError(f"Judge rule {field} must be a string, got {type(value).__name__}.")
    text = value.strip()
    if not text:
        raise RuleValidationError(f"Judge rule {field} must not be empty.")
    return text


def _validate_enabled(value: object) -> bool:
    if not isinstance(value, bool):
        raise RuleValidationError(f"Judge rule enabled must be a boolean, got {type(value).__name__}.")
    return value


@dataclass(frozen=True, slots=True)
class JudgeRule:
    """One criterion the LLM judge evaluates for every backlog item."""

    id: str
    title: str
    instruction: str
    enabled: bool = True

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _validate_rule_id(self.id))
        object.__setattr__(self, "title", _validate_text(self.title, field="title"))
        object.__setattr__(self, "instruction", _validate_text(self.instruction, field="instruction"))
        object.__setattr__(self, "enabled", _validate_enabled(self.enabled))


@dataclass(frozen=True, slots=True)
class RulePatch:
    """A partial update to an existing rule, or a complete definition for a new rule.

    Existing rules keep any field left as ``None``. New rules must provide both ``title``
    and ``instruction``; ``enabled`` defaults to ``True`` for them.
    """

    id: str
    title: str | None = None
    instruction: str | None = None
    enabled: bool | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "id", _validate_rule_id(self.id))
        if self.title is not None:
            object.__setattr__(self, "title", _validate_text(self.title, field="title"))
        if self.instruction is not None:
            object.__setattr__(self, "instruction", _validate_text(self.instruction, field="instruction"))
        if self.enabled is not None:
            object.__setattr__(self, "enabled", _validate_enabled(self.enabled))


@dataclass(frozen=True, slots=True)
class JudgeRuleSet:
    """An ordered, immutable collection of judge rules with safe update helpers."""

    rules: tuple[JudgeRule, ...]

    def __post_init__(self) -> None:
        normalized = tuple(self.rules)
        object.__setattr__(self, "rules", normalized)
        seen: set[str] = set()
        for rule in normalized:
            if not isinstance(rule, JudgeRule):
                raise RuleValidationError(f"Judge rule set entries must be JudgeRule instances, got {type(rule).__name__}.")
            if rule.id in seen:
                raise RuleValidationError(f"Duplicate judge rule id: {rule.id!r}.")
            seen.add(rule.id)
        if not any(rule.enabled for rule in normalized):
            raise RuleValidationError("At least one judge rule must be enabled.")

    def __iter__(self) -> Iterator[JudgeRule]:
        return iter(self.rules)

    def __len__(self) -> int:
        return len(self.rules)

    @property
    def enabled_rules(self) -> tuple[JudgeRule, ...]:
        """Return the rules that are currently active, preserving order."""
        return tuple(rule for rule in self.rules if rule.enabled)

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(rule.id for rule in self.rules)

    def get(self, rule_id: str) -> JudgeRule | None:
        """Return the rule with ``rule_id``, or ``None`` when it does not exist."""
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None

    def require(self, rule_id: str) -> JudgeRule:
        """Return the rule with ``rule_id`` or raise :class:`RuleValidationError`."""
        rule = self.get(rule_id)
        if rule is None:
            raise RuleValidationError(f"Unknown judge rule: {rule_id!r}.")
        return rule

    def with_rule(self, rule: JudgeRule) -> JudgeRuleSet:
        """Return a new set with ``rule`` replacing the same id or appended at the end."""
        if not isinstance(rule, JudgeRule):
            raise RuleValidationError(f"Expected a JudgeRule, got {type(rule).__name__}.")
        updated: list[JudgeRule] = []
        replaced = False
        for existing in self.rules:
            if existing.id == rule.id:
                updated.append(rule)
                replaced = True
            else:
                updated.append(existing)
        if not replaced:
            updated.append(rule)
        return JudgeRuleSet(tuple(updated))

    def update(
        self,
        rule_id: str,
        *,
        title: str | None = None,
        instruction: str | None = None,
        enabled: bool | None = None,
    ) -> JudgeRuleSet:
        """Return a new set with selected fields of an existing rule changed."""
        existing = self.require(rule_id)
        return self.with_rule(
            JudgeRule(
                id=existing.id,
                title=existing.title if title is None else title,
                instruction=existing.instruction if instruction is None else instruction,
                enabled=existing.enabled if enabled is None else enabled,
            )
        )

    def without_rule(self, rule_id: str) -> JudgeRuleSet:
        """Return a new set without the rule identified by ``rule_id``."""
        self.require(rule_id)
        return JudgeRuleSet(tuple(rule for rule in self.rules if rule.id != rule_id))

    def apply(self, patches: Iterable[RulePatch]) -> JudgeRuleSet:
        """Apply partial updates and additions in order, returning a new set.

        Patches for existing rules change only the fields they specify. A patch for a new
        rule must define both ``title`` and ``instruction``.
        """
        result = self
        for patch in patches:
            if not isinstance(patch, RulePatch):
                raise RuleValidationError(f"Expected a RulePatch, got {type(patch).__name__}.")
            existing = result.get(patch.id)
            if existing is None:
                if patch.title is None or patch.instruction is None:
                    raise RuleValidationError(
                        f"New judge rule {patch.id!r} must define both 'title' and 'instruction'."
                    )
                rule = JudgeRule(
                    id=patch.id,
                    title=patch.title,
                    instruction=patch.instruction,
                    enabled=True if patch.enabled is None else patch.enabled,
                )
            else:
                rule = JudgeRule(
                    id=existing.id,
                    title=existing.title if patch.title is None else patch.title,
                    instruction=existing.instruction if patch.instruction is None else patch.instruction,
                    enabled=existing.enabled if patch.enabled is None else patch.enabled,
                )
            result = result.with_rule(rule)
        return result
