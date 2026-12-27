"""Tests for wiring settings into the training service."""

from __future__ import annotations

from pathlib import Path

import pytest
from rubric_dimension_helpers import dimension

from project_planner.config import Settings
from project_planner.judge_rules import RuleFileError
from project_planner.llm import LLMConfigError
from project_planner.training import QualityProfile, RunStatus, SamplingConfig, TrainingAssembly, TriageItem
from project_planner.training.db import ProjectBoardItemRow, TrainingDatabase


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "training_database_url": f"sqlite:///{tmp_path / 'training.db'}",
        "llm_provider": "lmstudio",
        "lmstudio_model": "local-model",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def test_assembly_builds_and_caches_service_from_settings(tmp_path: Path) -> None:
    assembly = TrainingAssembly(_settings(tmp_path))

    service = assembly.service()

    assert assembly.service() is service
    assert (tmp_path / "training.db").exists()
    assert service.get_active_rubric_version() is None
    service.close()


def test_assembly_current_judge_rules_and_missing_strong_model_error_leave_db_untouched(tmp_path: Path) -> None:
    assembly = TrainingAssembly(_settings(tmp_path))
    service = assembly.service()

    with pytest.raises(LLMConfigError, match="LLM_STRONG_MODEL is not set"):
        service.derive_rubric()

    assert service.get_active_rubric_version() is None
    assert service.list_rubric_versions() == ()
    service.close()


def test_assembly_uses_configured_rules_file_and_reports_missing_file_on_derive(tmp_path: Path) -> None:
    assembly = TrainingAssembly(_settings(tmp_path, judge_rules_file=tmp_path / "missing.yaml"))
    service = assembly.service()

    with pytest.raises(RuleFileError, match=r"Could not read judge rules file"):
        service.derive_rubric()

    assert service.list_rubric_versions() == ()
    service.close()


def test_assembly_wires_triager_role_and_reports_missing_triager_model_without_persisting(tmp_path: Path) -> None:
    assembly = TrainingAssembly(_settings(tmp_path))
    service = assembly.service()
    created = service.create_rubric_version((dimension("Clarity"),))
    service.activate_rubric_version(created.id)

    with pytest.raises(LLMConfigError, match="LLM_TRIAGER_MODEL is not set"):
        service.triage_item(TriageItem(title="Add login", description="Users need to log in.", item_type="issue"))

    assert service.list_triage_results() == ()
    service.close()


def test_assembly_wires_strong_generation_role_and_failed_run_reports_missing_model(tmp_path: Path) -> None:
    assembly = TrainingAssembly(_settings(tmp_path))
    service = assembly.service()
    created = service.create_rubric_version((dimension("Clarity"),))
    service.activate_rubric_version(created.id)
    config = SamplingConfig(
        count=1,
        item_types={"issue": 1},
        topics=("onboarding",),
        quality_profiles=(QualityProfile(targets={"Clarity": 5}),),
    )

    started = service.start_generation(config)
    failed = service.wait_for_generation_run(started.id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert "LLM_STRONG_MODEL is not set" in (failed.error or "")
    assert service.list_project_board_items() == ()
    service.close()


def test_assembly_wires_strong_grading_role_and_failed_run_reports_missing_model(tmp_path: Path) -> None:
    database_url = f"sqlite:///{tmp_path / 'training.db'}"
    assembly = TrainingAssembly(_settings(tmp_path))
    service = assembly.service()
    created = service.create_rubric_version((dimension("Clarity"),))
    service.activate_rubric_version(created.id)
    with TrainingDatabase(database_url, migrate=False) as database, database.session() as session:
        session.add(
            ProjectBoardItemRow(
                item_type="issue",
                title="Ungraded item",
                description="Needs a grade.",
                provenance="synthetic",
                provenance_metadata={},
                rubric_version_id=created.id,
                target_scores={"Clarity": 5},
                target_aggregate_score=5.0,
            )
        )
        session.commit()

    started = service.start_grading()
    failed = service.wait_for_grading_run(started.id, timeout=5)

    assert failed.status == RunStatus.FAILED
    assert "LLM_STRONG_MODEL is not set" in (failed.error or "")
    assert service.list_grading_results() == ()
    service.close()
