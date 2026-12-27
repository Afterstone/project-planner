"""Tests for wiring settings into the training service."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest
from rubric_dimension_helpers import dimension

import project_planner.training.assembly as training_assembly_module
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


def test_assembly_wires_real_triager_and_generator_with_configured_role_lms(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sentinel_lm = object()
    built_roles: list[tuple[str, Settings]] = []
    contexts: list[dict[str, object]] = []

    def fake_build_role_lm(role: str, settings: Settings) -> object:
        built_roles.append((role, settings))
        return sentinel_lm

    class _FakePredict:
        def __init__(self, signature: object) -> None:
            self.signature = signature

        def __call__(self, **kwargs: object) -> object:
            if "quality_profile" in kwargs:
                return SimpleNamespace(title="Generated title", description="Generated description.")
            return SimpleNamespace(score=8, feedback="Clear.")

    class _RecordingContext:
        def __init__(self, **kwargs: object) -> None:
            contexts.append(kwargs)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(training_assembly_module, "build_role_lm", fake_build_role_lm)
    monkeypatch.setattr(dspy, "Predict", _FakePredict)
    monkeypatch.setattr(dspy, "context", _RecordingContext)
    settings = _settings(tmp_path, llm_strong_model="strong-model", llm_triager_model="triager-model")
    service = TrainingAssembly(settings).service()
    created = service.create_rubric_version((dimension("Clarity"),))
    service.activate_rubric_version(created.id)

    triage = service.triage_item(TriageItem(title="Add login", description="Users need to log in.", item_type="issue"))
    config = SamplingConfig(
        count=1,
        item_types={"issue": 1},
        topics=("onboarding",),
        quality_profiles=(QualityProfile(targets={"Clarity": 5}),),
    )
    started = service.start_generation(config)
    finished = service.wait_for_generation_run(started.id, timeout=5)

    assert triage.dimensions[0].score == 8
    assert finished.status == RunStatus.COMPLETED
    assert [item.title for item in service.list_project_board_items()] == ["Generated title"]
    assert built_roles == [("triager", settings), ("strong", settings)]
    assert len(contexts) == 2
    assert all(context == {"lm": sentinel_lm} for context in contexts)
    service.close()
