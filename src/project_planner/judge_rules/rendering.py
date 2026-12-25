"""Render a rule set into DSPy signature instructions."""

from __future__ import annotations

from project_planner.judge_rules.models import JudgeRuleSet

__all__ = ["TASK_INSTRUCTION", "render_instructions"]

TASK_INSTRUCTION = (
    "Judge whether a GitHub backlog item is written clearly enough to start work.\n\n"
    "Evaluate the item against every enabled rule below. Be strict but fair: mark an item as "
    "well written only when it is clear, complete, and actionable and satisfies all of the rules."
)


def render_instructions(rule_set: JudgeRuleSet) -> str:
    """Return the full judge instruction text for ``rule_set``.

    Disabled rules are omitted, preserving the order of the enabled rules so prompt changes
    are predictable when rules are added, reordered, or updated.
    """
    lines = [TASK_INSTRUCTION, "", "Rules:"]
    lines.extend(f"{index}. {rule.title}: {rule.instruction}" for index, rule in enumerate(rule_set.enabled_rules, start=1))
    return "\n".join(lines)
