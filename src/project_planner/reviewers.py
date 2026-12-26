"""Lazily assembled LLM reviewers that share one rule snapshot and one LM."""

from __future__ import annotations

import threading
from collections.abc import Sequence

from project_planner.config import Settings
from project_planner.judge_rules import load_rule_set
from project_planner.llm import build_lm
from project_planner.quality import ItemQualityJudge, QualityAssessment
from project_planner.refinement import ConversationMessage, ItemRefiner, RefinementResult

__all__ = ["LLMReviewers"]


class LLMReviewers:
    """Build the rule snapshot, LM, and LLM reviewers once, lazily and thread-safely.

    The instance implements both the quality-judge and refinement-assistant interfaces so one
    shared collaborator serves a :class:`~project_planner.service.BacklogService`.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._built: tuple[ItemQualityJudge, ItemRefiner] | None = None

    def ensure(self) -> None:
        """Load the rules, build the LM, and construct both reviewers now if not built yet."""
        self._build()

    def judge(self, *, title: str, description: str) -> QualityAssessment:
        """Judge an item lazily through the shared build."""
        return self._build()[0].judge(title=title, description=description)

    def refine(
        self,
        *,
        title: str,
        description: str,
        messages: Sequence[ConversationMessage],
    ) -> RefinementResult:
        """Continue a refinement conversation lazily through the shared build."""
        return self._build()[1].refine(title=title, description=description, messages=messages)

    def _build(self) -> tuple[ItemQualityJudge, ItemRefiner]:
        if self._built is not None:
            return self._built
        with self._lock:
            built = self._built
            if built is None:
                rules = load_rule_set(self._settings.judge_rules_file)
                lm = build_lm(self._settings)
                built = (
                    ItemQualityJudge(lm=lm, rules=rules),
                    ItemRefiner(lm=lm, rules=rules),
                )
                self._built = built
            return built
