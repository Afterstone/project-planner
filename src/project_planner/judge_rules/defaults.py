"""Built-in judge rules used when no rules file is configured."""

from __future__ import annotations

from project_planner.judge_rules.models import JudgeRule, JudgeRuleSet

__all__ = ["DEFAULT_RULES", "DEFAULT_RULE_SET"]

DEFAULT_RULES: tuple[JudgeRule, ...] = (
    JudgeRule(
        id="clear-problem-or-goal",
        title="Problem or goal",
        instruction="The item states the problem or goal it addresses.",
    ),
    JudgeRule(
        id="expected-behaviour-or-criteria",
        title="Expected behaviour or acceptance criteria",
        instruction="The item describes the expected behaviour or concrete acceptance criteria.",
    ),
    JudgeRule(
        id="sufficient-scope",
        title="Sufficient scope",
        instruction="The item gives enough scope for a developer to act without guessing.",
    ),
)

DEFAULT_RULE_SET = JudgeRuleSet(DEFAULT_RULES)
