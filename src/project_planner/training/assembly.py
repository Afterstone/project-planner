"""Composition seam that wires settings into a TrainingService."""

from __future__ import annotations

import threading

import dspy

from project_planner.config import Settings
from project_planner.judge_rules import JudgeRuleSet, load_rule_set
from project_planner.llm import build_role_lm
from project_planner.training.generator import LLMSyntheticItemGenerator
from project_planner.training.grading import StrongGrader
from project_planner.training.rubric_model import LLMRubricDeriver
from project_planner.training.service import TrainingService
from project_planner.training.triager import BaselineTriager

__all__ = ["TrainingAssembly"]


class TrainingAssembly:
    """Build and cache one :class:`TrainingService` from application settings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._lock = threading.Lock()
        self._service: TrainingService | None = None

    def service(self) -> TrainingService:
        """Return the shared service, creating its database and collaborator lazily."""
        if self._service is not None:
            return self._service
        with self._lock:
            if self._service is None:
                settings = self._settings

                def load_rules() -> JudgeRuleSet:
                    return load_rule_set(settings.judge_rules_file)

                strong_model = (settings.role_llm("strong").model or "").strip() or "<unset>"

                def triager_lm() -> dspy.LM:
                    return build_role_lm("triager", settings)

                self._service = TrainingService(
                    database_url=settings.training_database_url,
                    rubric_deriver=LLMRubricDeriver(lm_factory=lambda: build_role_lm("strong", settings)),
                    rules_loader=load_rules,
                    triager=BaselineTriager(lm_factory=triager_lm),
                    generator=LLMSyntheticItemGenerator(
                        model_name=strong_model,
                        lm_factory=lambda: build_role_lm("strong", settings),
                    ),
                    grader=StrongGrader(lm_factory=lambda: build_role_lm("strong", settings)),
                    triager_lm_factory=triager_lm,
                )
            return self._service
