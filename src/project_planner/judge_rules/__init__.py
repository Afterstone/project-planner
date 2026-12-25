"""Judge rules domain: configurable quality criteria for the LLM judge."""

from project_planner.judge_rules.defaults import DEFAULT_RULE_SET, DEFAULT_RULES
from project_planner.judge_rules.loader import (
    DEFAULT_RULES_PATH,
    RULES_FILE_VERSION,
    load_rule_file,
    load_rule_set,
    parse_rules_document,
    resolve_rules_path,
)
from project_planner.judge_rules.models import (
    JudgeRule,
    JudgeRulesError,
    JudgeRuleSet,
    RuleFileError,
    RulePatch,
    RuleValidationError,
)
from project_planner.judge_rules.rendering import TASK_INSTRUCTION, render_instructions

__all__ = [
    "DEFAULT_RULES",
    "DEFAULT_RULES_PATH",
    "DEFAULT_RULE_SET",
    "RULES_FILE_VERSION",
    "TASK_INSTRUCTION",
    "JudgeRule",
    "JudgeRuleSet",
    "JudgeRulesError",
    "RuleFileError",
    "RulePatch",
    "RuleValidationError",
    "load_rule_file",
    "load_rule_set",
    "parse_rules_document",
    "render_instructions",
    "resolve_rules_path",
]
