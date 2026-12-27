"""Contract tests for the training vertical's web sub-app with an injected fake service."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import replace
from datetime import UTC, datetime
from typing import cast

import pytest
from fastapi.testclient import TestClient
from rubric_dimension_helpers import dimension, dimension_payload

from project_planner.config import Settings
from project_planner.judge_rules import RuleFileError
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    DEFAULT_TARGET_GRADE_TOLERANCE,
    GRADING_RUN_KIND,
    GenerationValidationError,
    GradingDimensionResult,
    GradingResult,
    GradingValidationError,
    NoActiveRubricVersionError,
    ProjectBoardItem,
    Provenance,
    QualityBand,
    QualityProfile,
    RubricDimension,
    RubricValidationError,
    RubricVersion,
    RubricVersionNotFoundError,
    Run,
    RunNotFoundError,
    RunStatus,
    SamplingConfig,
    TrainingExample,
    TriageDimensionResult,
    TriageItem,
    TriageResult,
    TriageResultNotFoundError,
    TriageValidationError,
)
from project_planner.web import create_app, create_training_app
from project_planner.web import training_app as training_app_module

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


def _version(version_id: int, version_number: int, *, active: bool, dimensions: tuple[RubricDimension, ...] | None = None) -> RubricVersion:
    return RubricVersion(
        id=version_id,
        version_number=version_number,
        dimensions=dimensions or (dimension("Clarity"),),
        is_active=active,
        created_at=_CREATED_AT,
    )


def _serialized(version: RubricVersion) -> dict[str, object]:
    return {
        "id": version.id,
        "version_number": version.version_number,
        "is_active": version.is_active,
        "created_at": version.created_at.isoformat(),
        "dimensions": [{"name": dimension.name, "descriptor": dimension.descriptor, "anchors": list(dimension.anchors)} for dimension in version.dimensions],
    }


def _triage_result(result_id: int = 7) -> TriageResult:
    return TriageResult(
        id=result_id,
        title="Add login",
        description="Users need to log in with email.",
        item_type="user_story",
        rubric_version_id=1,
        artifact_ref=BASELINE_TRIAGER_ARTIFACT,
        dimensions=(TriageDimensionResult(name="Clarity", score=8, feedback="Clear goal."),),
        format_adherence=True,
        created_at=_CREATED_AT,
    )


def _serialized_triage(result: TriageResult) -> dict[str, object]:
    return {
        "id": result.id,
        "title": result.title,
        "description": result.description,
        "item_type": result.item_type,
        "rubric_version_id": result.rubric_version_id,
        "artifact_ref": "baseline",
        "format_adherence": result.format_adherence,
        "aggregate_score": 8.0,
        "created_at": result.created_at.isoformat(),
        "dimensions": [{"name": item.name, "score": item.score, "feedback": item.feedback} for item in result.dimensions],
    }


def _run(
    run_id: int = 3,
    *,
    status: RunStatus = RunStatus.COMPLETED,
    completed: int = 2,
    total: int = 2,
    error: str | None = None,
) -> Run:
    return Run(
        id=run_id,
        kind="generation",
        status=status,
        completed=completed,
        total=total,
        error=error,
        config={
            "count": total,
            "item_types": {"user_story": 1},
            "topics": ["onboarding"],
            "quality_profiles": [{"targets": {"Clarity": 8, "Scope": 4}, "aggregate_target": 6.0}],
        },
        rubric_version_id=1,
        created_at=_CREATED_AT,
        started_at=None if status == RunStatus.PENDING else _CREATED_AT,
        finished_at=_CREATED_AT if status in {RunStatus.COMPLETED, RunStatus.FAILED} else None,
    )


def _serialized_run(run: Run) -> dict[str, object]:
    return {
        "id": run.id,
        "kind": run.kind,
        "status": run.status.value,
        "progress": {"completed": run.completed, "total": run.total},
        "error": run.error,
        "config": dict(run.config),
        "rubric_version_id": run.rubric_version_id,
        "created_at": run.created_at.isoformat(),
        "started_at": None if run.started_at is None else run.started_at.isoformat(),
        "finished_at": None if run.finished_at is None else run.finished_at.isoformat(),
    }


def _item(item_id: int = 11, *, run_id: int = 3) -> ProjectBoardItem:
    return ProjectBoardItem(
        id=item_id,
        item_type="user_story",
        title="Add SSO login",
        description="As an admin, I want SSO so that users can sign in.",
        provenance=Provenance.SYNTHETIC,
        provenance_metadata={
            "generator_model": "strong-model",
            "sampling_context": {"strategy": "stratified", "run_id": run_id},
        },
        rubric_version_id=1,
        target_quality_profile=QualityProfile(targets={"Clarity": 8, "Scope": 4}),
        generation_run_id=run_id,
        created_at=_CREATED_AT,
    )


def _serialized_item(item: ProjectBoardItem) -> dict[str, object]:
    profile = item.target_quality_profile
    return {
        "id": item.id,
        "item_type": item.item_type,
        "title": item.title,
        "description": item.description,
        "provenance": item.provenance.value,
        "provenance_metadata": dict(item.provenance_metadata),
        "rubric_version_id": item.rubric_version_id,
        "target_quality_profile": None if profile is None else {"targets": dict(profile.targets), "aggregate_target": profile.aggregate_target},
        "generation_run_id": item.generation_run_id,
        "created_at": item.created_at.isoformat(),
    }


def _grading_result(result_id: int = 5, *, item_id: int = 11, run_id: int = 3) -> GradingResult:
    return GradingResult(
        id=result_id,
        item_id=item_id,
        rubric_version_id=1,
        grading_run_id=run_id,
        dimensions=(
            GradingDimensionResult(name="Clarity", score=8, feedback="Clear goal."),
            GradingDimensionResult(name="Scope", score=6, feedback="Scope is broad."),
        ),
        format_adherence=True,
        created_at=_CREATED_AT,
    )


def _serialized_grading(result: GradingResult) -> dict[str, object]:
    return {
        "id": result.id,
        "item_id": result.item_id,
        "rubric_version_id": result.rubric_version_id,
        "grading_run_id": result.grading_run_id,
        "format_adherence": result.format_adherence,
        "aggregate_score": result.aggregate_score,
        "created_at": result.created_at.isoformat(),
        "dimensions": [{"name": item.name, "score": item.score, "feedback": item.feedback} for item in result.dimensions],
    }


def _example(item_id: int = 11, *, run_id: int = 3) -> TrainingExample:
    return TrainingExample(item=_item(item_id, run_id=run_id), grading=_grading_result(item_id=item_id, run_id=run_id))


def _serialized_example(example: TrainingExample) -> dict[str, object]:
    return {
        "item": _serialized_item(example.item),
        "grading": _serialized_grading(example.grading),
        "aggregate_target": example.aggregate_target,
        "aggregate_grade": example.aggregate_grade,
        "quality_band": example.quality_band.value,
        "target_grade_delta": example.target_grade_delta,
        "target_grade_disagreement": example.has_target_grade_disagreement(),
    }


def _sampling_payload() -> dict[str, object]:
    return {
        "count": 2,
        "item_types": {"user_story": 1},
        "topics": ["onboarding"],
        "quality_profiles": [{"targets": {"Clarity": 8, "Scope": 4}}],
    }


class _FakeTrainingService:
    def __init__(self, versions: tuple[RubricVersion, ...] = ()) -> None:
        self.versions: list[RubricVersion] = list(versions)
        self.list_error: Exception | None = None
        self.derive_error: Exception | None = None
        self.create_error: Exception | None = None
        self.activate_error: Exception | None = None
        self.derive_calls = 0
        self.create_calls: list[tuple[RubricDimension, ...]] = []
        self.activate_calls: list[int] = []
        self.triage_results: list[TriageResult] = []
        self.next_triage_result: TriageResult | None = None
        self.triage_error: Exception | None = None
        self.list_triage_error: Exception | None = None
        self.get_triage_error: Exception | None = None
        self.triage_calls: list[TriageItem] = []
        self.get_triage_calls: list[int] = []
        self.runs: list[Run] = []
        self.items: list[ProjectBoardItem] = []
        self.start_generation_calls: list[SamplingConfig] = []
        self.start_generation_error: Exception | None = None
        self.next_run: Run | None = None
        self.list_generation_error: Exception | None = None
        self.get_generation_error: Exception | None = None
        self.list_items_error: Exception | None = None
        self.get_generation_calls: list[int] = []
        self.stream_snapshots: list[Run] = []
        self.stream_error: Exception | None = None
        self.stream_calls: list[int] = []
        self.list_items_run_ids: list[int | None] = []
        self.list_items_provenances: list[Provenance | None] = []
        self.grading_runs: list[Run] = []
        self.grading_results: list[GradingResult] = []
        self.ungraded_items: list[ProjectBoardItem] = []
        self.dataset_examples: list[TrainingExample] = []
        self.start_grading_calls = 0
        self.start_grading_error: Exception | None = None
        self.next_grading_run: Run | None = None
        self.list_grading_error: Exception | None = None
        self.get_grading_error: Exception | None = None
        self.list_grading_results_error: Exception | None = None
        self.list_ungraded_error: Exception | None = None
        self.list_grading_results_run_ids: list[int | None] = []
        self.stream_grading_snapshots: list[Run] = []
        self.stream_grading_error: Exception | None = None
        self.stream_grading_calls: list[int] = []
        self.list_dataset_error: Exception | None = None
        self.list_dataset_calls: list[dict[str, object]] = []

    def _active(self) -> RubricVersion | None:
        return next((version for version in self.versions if version.is_active), None)

    def get_active_rubric_version(self) -> RubricVersion | None:
        if self.list_error is not None:
            raise self.list_error
        return self._active()

    def list_rubric_versions(self) -> tuple[RubricVersion, ...]:
        if self.list_error is not None:
            raise self.list_error
        return tuple(self.versions)

    def derive_rubric(self) -> RubricVersion:
        self.derive_calls += 1
        if self.derive_error is not None:
            raise self.derive_error
        number = len(self.versions) + 1
        version = _version(number, number, active=True, dimensions=(dimension("Fresh clarity"),))
        self.versions = [replace(existing, is_active=False) for existing in self.versions]
        self.versions.append(version)
        return version

    def create_rubric_version(self, dimensions: tuple[RubricDimension, ...]) -> RubricVersion:
        self.create_calls.append(tuple(dimensions))
        if self.create_error is not None:
            raise self.create_error
        number = len(self.versions) + 1
        version = _version(number, number, active=False, dimensions=tuple(dimensions))
        self.versions.append(version)
        return version

    def activate_rubric_version(self, version_id: int) -> RubricVersion:
        self.activate_calls.append(version_id)
        if self.activate_error is not None:
            raise self.activate_error
        if not any(version.id == version_id for version in self.versions):
            raise RubricVersionNotFoundError(f"Rubric Version {version_id} does not exist.")
        updated = [
            RubricVersion(
                id=version.id,
                version_number=version.version_number,
                dimensions=version.dimensions,
                is_active=version.id == version_id,
                created_at=version.created_at,
            )
            for version in self.versions
        ]
        self.versions = updated
        return next(version for version in updated if version.id == version_id)

    def triage_item(self, item: TriageItem) -> TriageResult:
        self.triage_calls.append(item)
        if self.triage_error is not None:
            raise self.triage_error
        if self.next_triage_result is None:
            raise TriageResultNotFoundError("No fake Triage result is configured.")
        result = self.next_triage_result
        self.triage_results.append(result)
        return result

    def list_triage_results(self) -> tuple[TriageResult, ...]:
        if self.list_triage_error is not None:
            raise self.list_triage_error
        return tuple(self.triage_results)

    def get_triage_result(self, triage_id: int) -> TriageResult:
        self.get_triage_calls.append(triage_id)
        if self.get_triage_error is not None:
            raise self.get_triage_error
        result = next((candidate for candidate in self.triage_results if candidate.id == triage_id), None)
        if result is None:
            raise TriageResultNotFoundError(f"Triage result {triage_id} does not exist.")
        return result

    def start_generation(self, config: SamplingConfig) -> Run:
        self.start_generation_calls.append(config)
        if self.start_generation_error is not None:
            raise self.start_generation_error
        run = self.next_run or _run(len(self.runs) + 1, status=RunStatus.PENDING, completed=0, total=config.count)
        self.runs.append(run)
        return run

    def list_generation_runs(self) -> tuple[Run, ...]:
        if self.list_generation_error is not None:
            raise self.list_generation_error
        return tuple(self.runs)

    def get_generation_run(self, run_id: int) -> Run:
        self.get_generation_calls.append(run_id)
        if self.get_generation_error is not None:
            raise self.get_generation_error
        run = next((candidate for candidate in self.runs if candidate.id == run_id), None)
        if run is None:
            raise RunNotFoundError(f"Run {run_id} does not exist.")
        return run

    def list_project_board_items(self, *, run_id: int | None = None, provenance: Provenance | None = None) -> tuple[ProjectBoardItem, ...]:
        self.list_items_run_ids.append(run_id)
        self.list_items_provenances.append(provenance)
        if self.list_items_error is not None:
            raise self.list_items_error
        return tuple(
            item for item in self.items if (run_id is None or item.generation_run_id == run_id) and (provenance is None or item.provenance == provenance)
        )

    def stream_generation_run(self, run_id: int) -> Iterator[Run]:
        self.stream_calls.append(run_id)
        if self.stream_error is not None:
            raise self.stream_error
        return iter(self.stream_snapshots)

    def start_grading(self) -> Run:
        self.start_grading_calls += 1
        if self.start_grading_error is not None:
            raise self.start_grading_error
        run = self.next_grading_run or _run(len(self.grading_runs) + 1, status=RunStatus.PENDING, completed=0, total=1)
        run = replace(run, kind=GRADING_RUN_KIND)
        self.grading_runs.append(run)
        return run

    def list_grading_runs(self) -> tuple[Run, ...]:
        if self.list_grading_error is not None:
            raise self.list_grading_error
        return tuple(self.grading_runs)

    def get_grading_run(self, run_id: int) -> Run:
        if self.get_grading_error is not None:
            raise self.get_grading_error
        run = next((candidate for candidate in self.grading_runs if candidate.id == run_id), None)
        if run is None:
            raise RunNotFoundError(f"Run {run_id} does not exist.")
        return run

    def list_grading_results(self, *, run_id: int | None = None) -> tuple[GradingResult, ...]:
        self.list_grading_results_run_ids.append(run_id)
        if self.list_grading_results_error is not None:
            raise self.list_grading_results_error
        return tuple(result for result in self.grading_results if run_id is None or result.grading_run_id == run_id)

    def list_ungraded_synthetic_items(self) -> tuple[ProjectBoardItem, ...]:
        if self.list_ungraded_error is not None:
            raise self.list_ungraded_error
        return tuple(self.ungraded_items)

    def stream_grading_run(self, run_id: int) -> Iterator[Run]:
        self.stream_grading_calls.append(run_id)
        if self.stream_grading_error is not None:
            raise self.stream_grading_error
        return iter(self.stream_grading_snapshots)

    def list_dataset(
        self,
        *,
        item_type: str | None = None,
        rubric_version_id: int | None = None,
        quality_band: QualityBand | str | None = None,
        disagreement: bool | None = None,
        tolerance: float = DEFAULT_TARGET_GRADE_TOLERANCE,
    ) -> tuple[TrainingExample, ...]:
        self.list_dataset_calls.append(
            {
                "item_type": item_type,
                "rubric_version_id": rubric_version_id,
                "quality_band": quality_band,
                "disagreement": disagreement,
                "tolerance": tolerance,
            }
        )
        if self.list_dataset_error is not None:
            raise self.list_dataset_error
        return tuple(self.dataset_examples)


def _client(service: _FakeTrainingService) -> TestClient:
    return TestClient(create_training_app(service_factory=lambda: cast("object", service)))  # type: ignore[arg-type]


def _settings() -> Settings:
    return Settings(
        _env_file=None,
        github_project_owner="Afterstone",
        github_project_number=11,
        github_repo="Afterstone/project-planner",
        training_database_url="sqlite:///:memory:",
    )


def _install_fake_assembly(monkeypatch: pytest.MonkeyPatch, service: _FakeTrainingService) -> list[Settings]:
    captured: list[Settings] = []

    class _FakeTrainingAssembly:
        def __init__(self, settings: Settings) -> None:
            captured.append(settings)
            self._service = service

        def service(self) -> _FakeTrainingService:
            return self._service

    monkeypatch.setattr(training_app_module, "TrainingAssembly", _FakeTrainingAssembly)
    return captured


def test_create_training_app_builds_default_assembly_from_provided_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    captured = _install_fake_assembly(monkeypatch, service)
    settings = _settings()
    other_settings = _settings().model_copy(update={"training_database_url": "sqlite:///other.db"})
    monkeypatch.setattr(training_app_module, "get_settings", lambda: other_settings)

    client = TestClient(create_training_app(settings))
    response = client.get("/api/rubric")

    assert response.status_code == 200
    assert response.json()["active_version"]["version_number"] == 1
    assert len(captured) == 1
    assert captured[0] is settings


def test_create_training_app_builds_default_assembly_from_resolved_settings_when_omitted(monkeypatch: pytest.MonkeyPatch) -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    captured = _install_fake_assembly(monkeypatch, service)
    settings = _settings()
    monkeypatch.setattr(training_app_module, "get_settings", lambda: settings)

    client = TestClient(create_training_app())
    response = client.get("/api/rubric")

    assert response.status_code == 200
    assert response.json()["active_version"]["version_number"] == 1
    assert len(captured) == 1
    assert captured[0] is settings


def test_training_vertical_page_is_its_own_static_page_without_dashboard_state() -> None:
    service = _FakeTrainingService()
    client = _client(service)

    index = client.get("/")
    script = client.get("/static/app.js")
    styles = client.get("/static/styles.css")

    assert index.status_code == 200
    assert "text/html" in index.headers["content-type"]
    assert "Rubric" in index.text
    assert "Triage" in index.text
    assert "./static/app.js" in index.text
    assert "project-planner.reviews" not in index.text
    assert script.status_code == 200
    assert "api/rubric" in script.text
    assert "api/triage" in script.text
    assert "project-planner.reviews" not in script.text
    assert "project-planner.refinements" not in script.text
    assert styles.status_code == 200


def test_get_rubric_returns_active_rubric_version_and_version_history() -> None:
    first = _version(1, 1, active=False, dimensions=(dimension("Original"),))
    second = _version(2, 2, active=True, dimensions=(dimension("Clarity"), dimension("Scope")))
    service = _FakeTrainingService((first, second))

    response = _client(service).get("/api/rubric")

    assert response.status_code == 200
    assert response.json() == {
        "active_version": _serialized(second),
        "versions": [_serialized(first), _serialized(second)],
    }


def test_get_rubric_returns_no_active_rubric_version_before_first_derive() -> None:
    response = _client(_FakeTrainingService()).get("/api/rubric")

    assert response.status_code == 200
    assert response.json() == {"active_version": None, "versions": []}


def test_derive_rubric_returns_new_rubric_version_and_rejects_cross_site_requests() -> None:
    service = _FakeTrainingService()
    client = _client(service)

    rejected = client.post("/api/rubric/derive", headers={"Sec-Fetch-Site": "cross-site"})
    accepted = client.post("/api/rubric/derive", headers={"Sec-Fetch-Site": "same-origin"})

    assert rejected.status_code == 403
    assert rejected.json()["error"] == {
        "code": "cross_origin",
        "message": "Training actions must be started from the project-planner training page.",
        "hint": "",
    }
    assert service.derive_calls == 1
    assert accepted.status_code == 200
    version = service.get_active_rubric_version()
    assert version is not None
    assert accepted.json() == {"rubric_version": _serialized(version)}


def test_create_rubric_version_accepts_edited_dimensions_and_rejects_cross_site_requests() -> None:
    service = _FakeTrainingService()
    client = _client(service)
    payload = {"dimensions": [dimension_payload("Clarity", descriptor="Clear wording")]}

    rejected = client.post("/api/rubric/versions", json=payload, headers={"Sec-Fetch-Site": "cross-site"})
    assert rejected.status_code == 403
    assert service.create_calls == []

    accepted = client.post("/api/rubric/versions", json=payload, headers={"Sec-Fetch-Site": "same-origin"})

    assert accepted.status_code == 201
    assert service.create_calls == [(dimension("Clarity", descriptor="Clear wording"),)]
    created = service.versions[-1]
    assert accepted.json() == {"rubric_version": _serialized(created)}
    assert created.is_active is False


def test_activate_rubric_version_returns_activated_version_and_rejects_cross_site_requests() -> None:
    first = _version(1, 1, active=True)
    second = _version(2, 2, active=False)
    service = _FakeTrainingService((first, second))
    client = _client(service)

    rejected = client.post("/api/rubric/versions/2/activate", headers={"Sec-Fetch-Site": "cross-site"})
    accepted = client.post("/api/rubric/versions/2/activate", headers={"Sec-Fetch-Site": "same-origin"})

    assert rejected.status_code == 403
    assert service.activate_calls == [2]
    assert accepted.status_code == 200
    assert accepted.json() == {"rubric_version": _serialized(service.versions[1])}
    assert service.versions[1].is_active is True
    assert service.versions[0].is_active is False


def test_training_web_maps_domain_errors_to_readable_envelopes() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    client = _client(service)

    service.derive_error = LLMConfigError("Strong LLM role: LLM_STRONG_MODEL is not set.")
    config_error = client.post("/api/rubric/derive")

    service.derive_error = LLMResponseError("The strong model returned invalid rubric JSON: bad payload.")
    response_error = client.post("/api/rubric/derive")

    service.derive_error = RuleFileError("Could not read judge rules file: missing.yaml")
    rules_error = client.post("/api/rubric/derive")

    service.create_error = RubricValidationError("A Rubric Version must define at least one quality dimension.")
    validation_error = client.post("/api/rubric/versions", json={"dimensions": []})

    service.activate_error = RubricVersionNotFoundError("Rubric Version 99 does not exist.")
    not_found = client.post("/api/rubric/versions/99/activate")

    service.derive_error = RuntimeError("provider down")
    unexpected = client.post("/api/rubric/derive")

    assert config_error.status_code == 503
    assert config_error.json() == {
        "error": {
            "code": "llm_config",
            "message": "Strong LLM role: LLM_STRONG_MODEL is not set.",
            "hint": "",
        }
    }
    assert response_error.status_code == 502
    assert response_error.json()["error"]["code"] == "llm_error"
    assert response_error.json()["error"]["message"] == "The strong model returned invalid rubric JSON: bad payload."
    assert rules_error.status_code == 503
    assert rules_error.json()["error"]["code"] == "rules_error"
    assert validation_error.status_code == 400
    assert validation_error.json() == {
        "error": {
            "code": "invalid_rubric",
            "message": "A Rubric Version must define at least one quality dimension.",
            "hint": "A Rubric Version needs at least one named dimension with a descriptor and ten anchors (scores 1-10).",
        }
    }
    assert not_found.status_code == 404
    assert not_found.json()["error"] == {
        "code": "rubric_version_not_found",
        "message": "Rubric Version 99 does not exist.",
        "hint": "Refresh the Rubric Versions and try again.",
    }
    assert unexpected.status_code == 502
    assert unexpected.json() == {"error": {"code": "training_failed", "message": "RuntimeError: provider down", "hint": ""}}


def test_list_rubric_failure_is_mapped_to_readable_error() -> None:
    service = _FakeTrainingService()
    service.list_error = RuntimeError("database unavailable")

    response = _client(service).get("/api/rubric")

    assert response.status_code == 502
    assert response.json() == {"error": {"code": "training_failed", "message": "RuntimeError: database unavailable", "hint": ""}}


def test_post_triage_evaluates_item_and_returns_serialized_result() -> None:
    version = _version(1, 1, active=True)
    service = _FakeTrainingService((version,))
    result = _triage_result()
    service.next_triage_result = result
    client = _client(service)

    response = client.post(
        "/api/triage",
        json={"title": " Add login ", "description": " Users need to log in. ", "item_type": "User Story"},
        headers={"Sec-Fetch-Site": "same-origin"},
    )

    assert response.status_code == 200
    assert service.triage_calls == [TriageItem(title="Add login", description="Users need to log in.", item_type="user_story")]
    assert response.json() == {"triage_result": _serialized_triage(result)}


def test_post_triage_rejects_cross_site_requests_and_blank_input_with_readable_envelopes() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    service.next_triage_result = _triage_result()
    client = _client(service)

    cross_site = client.post(
        "/api/triage",
        json={"title": "Add login", "description": "Users need to log in.", "item_type": "issue"},
        headers={"Sec-Fetch-Site": "cross-site"},
    )
    blank = client.post("/api/triage", json={"title": "", "description": "Users need to log in.", "item_type": "issue"})

    assert cross_site.status_code == 403
    assert cross_site.json()["error"]["code"] == "cross_origin"
    assert blank.status_code == 400
    assert blank.json() == {
        "error": {
            "code": "invalid_triage",
            "message": "Triage title must not be empty.",
            "hint": "Provide a title, description, and Item Type for the item being triaged.",
        }
    }
    assert service.triage_calls == []


def test_get_triage_returns_persisted_results() -> None:
    first = _triage_result(1)
    second = _triage_result(2)
    service = _FakeTrainingService((_version(1, 1, active=True),))
    service.triage_results = [first, second]

    response = _client(service).get("/api/triage")

    assert response.status_code == 200
    assert response.json() == {"results": [_serialized_triage(first), _serialized_triage(second)]}


def test_get_triage_returns_empty_history_before_first_triage() -> None:
    service = _FakeTrainingService()

    response = _client(service).get("/api/triage")

    assert response.status_code == 200
    assert response.json() == {"results": []}


def test_get_single_triage_result_and_map_not_found_error() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    result = _triage_result(4)
    service.triage_results = [result]
    client = _client(service)

    found = client.get("/api/triage/4")
    service.get_triage_error = TriageResultNotFoundError("Triage result 99 does not exist.")
    missing = client.get("/api/triage/99")

    assert found.status_code == 200
    assert found.json() == {"triage_result": _serialized_triage(result)}
    assert missing.status_code == 404
    assert missing.json()["error"] == {
        "code": "triage_result_not_found",
        "message": "Triage result 99 does not exist.",
        "hint": "Refresh the Triage history and try again.",
    }
    assert service.get_triage_calls == [4, 99]


def test_triage_web_maps_no_active_rubric_and_validation_errors_to_readable_envelopes() -> None:
    service = _FakeTrainingService()
    client = _client(service)
    payload = {"title": "Add login", "description": "Users need to log in.", "item_type": "issue"}

    service.triage_error = NoActiveRubricVersionError("No active Rubric Version is available for Triage.")
    no_active = client.post("/api/triage", json=payload)

    service.triage_error = TriageValidationError("Triage results must cover each active Rubric Version dimension exactly once.")
    invalid = client.post("/api/triage", json=payload)

    assert no_active.status_code == 409
    assert no_active.json() == {
        "error": {
            "code": "no_active_rubric",
            "message": "No active Rubric Version is available for Triage.",
            "hint": "Derive or activate a Rubric Version on the Rubric view, then run Triage again.",
        }
    }
    assert invalid.status_code == 400
    assert invalid.json() == {
        "error": {
            "code": "invalid_triage",
            "message": "Triage results must cover each active Rubric Version dimension exactly once.",
            "hint": "Provide a title, description, and Item Type for the item being triaged.",
        }
    }


def test_main_app_mounts_training_vertical_under_its_own_namespace() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    service.next_triage_result = _triage_result()
    app = create_app(
        settings=_settings(),
        training_service_factory=lambda: cast("object", service),  # type: ignore[arg-type,return-value]
    )
    client = TestClient(app)

    page = client.get("/training/")
    api = client.get("/training/api/rubric")
    derive = client.post("/training/api/rubric/derive")
    triage = client.post(
        "/training/api/triage",
        json={"title": "Add login", "description": "Users need to log in.", "item_type": "issue"},
    )
    triage_history = client.get("/training/api/triage")
    generation = client.get("/training/api/generation")

    assert page.status_code == 200
    assert "Rubric" in page.text
    assert "Generate" in page.text
    assert "Triage" in page.text
    assert api.status_code == 200
    assert api.json()["active_version"]["version_number"] == 1
    assert derive.status_code == 200
    assert service.derive_calls == 1
    assert triage.status_code == 200
    assert triage.json()["triage_result"]["id"] == 7
    assert triage_history.status_code == 200
    assert len(triage_history.json()["results"]) == 1
    assert generation.status_code == 200
    assert generation.json() == {"runs": [], "items": []}


@pytest.mark.parametrize("path", ["/api/rubric/derive", "/api/rubric/versions/1/activate", "/api/triage"])
def test_training_actions_require_same_origin_guard(path: str) -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    client = _client(service)

    response = client.post(path, headers={"Sec-Fetch-Site": "cross-site"})

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "cross_origin"


def _parse_sse(text: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        name = lines[0].removeprefix("event:").strip()
        data = json.loads("\n".join(line.removeprefix("data:").strip() for line in lines[1:]))
        events.append((name, data))
    return events


def test_training_page_includes_generate_view_and_script_uses_generation_api() -> None:
    client = _client(_FakeTrainingService())

    index = client.get("/")
    script = client.get("/static/app.js")

    assert index.status_code == 200
    assert "Generate" in index.text
    assert "Synthetic Project Board Items" in index.text
    assert "Generated items" not in index.text
    assert "sampling-count" in index.text or "generate-view" in index.text
    assert script.status_code == 200
    assert "api/generation" in script.text
    assert "EventSource" in script.text
    assert "generated-item" not in script.text
    assert "visibleGenerationItems" in script.text


def test_get_generation_returns_persisted_runs_and_items() -> None:
    first = _run(1, status=RunStatus.COMPLETED, completed=1, total=1)
    second = _run(2, status=RunStatus.FAILED, completed=1, total=2, error="strong model failed")
    item = _item(11, run_id=1)
    service = _FakeTrainingService()
    service.runs = [first, second]
    service.items = [item]

    response = _client(service).get("/api/generation")

    assert response.status_code == 200
    assert response.json() == {
        "runs": [_serialized_run(first), _serialized_run(second)],
        "items": [_serialized_item(item)],
    }
    assert service.list_items_provenances == [Provenance.SYNTHETIC]


def test_post_generation_runs_configures_sampling_and_starts_run() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    service.next_run = _run(7, status=RunStatus.PENDING, completed=0, total=2)
    client = _client(service)

    rejected = client.post("/api/generation/runs", json=_sampling_payload(), headers={"Sec-Fetch-Site": "cross-site"})
    accepted = client.post("/api/generation/runs", json=_sampling_payload(), headers={"Sec-Fetch-Site": "same-origin"})

    assert rejected.status_code == 403
    assert rejected.json()["error"]["code"] == "cross_origin"
    assert accepted.status_code == 201
    assert accepted.json() == {"run": _serialized_run(service.next_run)}
    assert service.start_generation_calls == [
        SamplingConfig(
            count=2,
            item_types={"user_story": 1},
            topics=("onboarding",),
            quality_profiles=(QualityProfile(targets={"Clarity": 8, "Scope": 4}),),
        )
    ]


def test_generation_start_and_run_lookup_map_domain_errors_to_readable_envelopes() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    client = _client(service)

    service.start_generation_error = GenerationValidationError("Sampling count must be a positive whole number.")
    invalid = client.post("/api/generation/runs", json=_sampling_payload())

    service.start_generation_error = NoActiveRubricVersionError("No active Rubric Version is available for generation.")
    no_active = client.post("/api/generation/runs", json=_sampling_payload())

    service.get_generation_error = RunNotFoundError("Run 99 does not exist.")
    missing = client.get("/api/generation/runs/99")

    assert invalid.status_code == 400
    assert invalid.json() == {
        "error": {
            "code": "invalid_sampling",
            "message": "Sampling count must be a positive whole number.",
            "hint": "Provide a positive count, an Item Type mix, at least one topic, and Quality Profiles matching the active Rubric Version dimensions.",
        }
    }
    assert no_active.status_code == 409
    assert no_active.json()["error"]["code"] == "no_active_rubric"
    assert missing.status_code == 404
    assert missing.json()["error"] == {
        "code": "run_not_found",
        "message": "Run 99 does not exist.",
        "hint": "Refresh the generation Runs and try again.",
    }


def test_get_generation_run_returns_run_and_its_items() -> None:
    run = _run(3, status=RunStatus.COMPLETED, completed=2, total=2)
    item = _item(11, run_id=3)
    other = _item(12, run_id=4)
    service = _FakeTrainingService()
    service.runs = [run]
    service.items = [item, other]

    response = _client(service).get("/api/generation/runs/3")

    assert response.status_code == 200
    assert response.json() == {"run": _serialized_run(run), "items": [_serialized_item(item)]}
    assert service.get_generation_calls == [3]
    assert service.list_items_run_ids == [3]
    assert service.list_items_provenances == [Provenance.SYNTHETIC]


def test_generation_stream_emits_progress_until_done() -> None:
    pending = _run(3, status=RunStatus.PENDING, completed=0, total=2)
    pending = replace(pending, started_at=None, finished_at=None)
    running = _run(3, status=RunStatus.RUNNING, completed=1, total=2)
    running = replace(running, started_at=_CREATED_AT, finished_at=None)
    completed = _run(3, status=RunStatus.COMPLETED, completed=2, total=2)
    service = _FakeTrainingService()
    service.runs = [completed]
    service.stream_snapshots = [pending, running, completed]

    response = _client(service).get("/api/generation/runs/3/stream")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response.text)
    assert [name for name, _ in events] == ["progress", "progress", "progress", "done"]
    assert [data["run"]["status"] for name, data in events if name == "progress"] == ["pending", "running", "completed"]
    assert [data["run"]["progress"]["completed"] for name, data in events if name == "progress"] == [0, 1, 2]
    assert events[-1][1] == {"run": _serialized_run(completed)}
    assert service.stream_calls == [3]


def test_generation_stream_emits_failed_event_with_persisted_readable_error() -> None:
    running = replace(_run(3, status=RunStatus.RUNNING, completed=1, total=2), started_at=_CREATED_AT, finished_at=None)
    failed = _run(3, status=RunStatus.FAILED, completed=1, total=2, error="provider unavailable")
    service = _FakeTrainingService()
    service.runs = [failed]
    service.stream_snapshots = [running, failed]

    response = _client(service).get("/api/generation/runs/3/stream")

    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert [name for name, _ in events] == ["progress", "progress", "failed"]
    failed_event = events[-1][1]
    assert failed_event["run"] == _serialized_run(failed)
    assert failed_event["error"] == {
        "code": "generation_failed",
        "message": "provider unavailable",
        "hint": "",
    }


def test_generation_stream_maps_unknown_run_before_streaming() -> None:
    service = _FakeTrainingService()
    service.stream_error = RunNotFoundError("Run 99 does not exist.")

    response = _client(service).get("/api/generation/runs/99/stream")

    assert response.status_code == 404
    assert response.json()["error"]["code"] == "run_not_found"


def test_generation_stream_rejects_cross_site_requests() -> None:
    service = _FakeTrainingService()
    service.runs = [_run(3)]

    response = _client(service).get("/api/generation/runs/3/stream", headers={"Sec-Fetch-Site": "cross-site"})

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "cross_origin"


def test_training_page_includes_dataset_view_and_grading_controls() -> None:
    client = _client(_FakeTrainingService())

    index = client.get("/")
    script = client.get("/static/app.js")

    assert index.status_code == 200
    assert "Dataset" in index.text
    assert "dataset-view" in index.text
    assert "grading-run" in index.text
    assert "dataset-filters" in index.text
    assert script.status_code == 200
    assert "api/dataset" in script.text
    assert "api/grading" in script.text
    assert "EventSource" in script.text
    assert "renderDataset" in script.text


def test_get_grading_returns_runs_and_ungraded_synthetic_items() -> None:
    run = replace(_run(3, status=RunStatus.COMPLETED, completed=1, total=1), kind=GRADING_RUN_KIND)
    item = _item(11, run_id=1)
    service = _FakeTrainingService()
    service.grading_runs = [run]
    service.ungraded_items = [item]

    response = _client(service).get("/api/grading")

    assert response.status_code == 200
    assert response.json() == {
        "runs": [_serialized_run(run)],
        "ungraded_items": [_serialized_item(item)],
    }


def test_post_grading_runs_starts_grading_and_rejects_cross_site_requests() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    service.next_grading_run = replace(_run(7, status=RunStatus.PENDING, completed=0, total=2), kind=GRADING_RUN_KIND)
    client = _client(service)

    rejected = client.post("/api/grading/runs", headers={"Sec-Fetch-Site": "cross-site"})
    accepted = client.post("/api/grading/runs", headers={"Sec-Fetch-Site": "same-origin"})

    assert rejected.status_code == 403
    assert rejected.json()["error"]["code"] == "cross_origin"
    assert service.start_grading_calls == 1
    assert accepted.status_code == 201
    assert accepted.json() == {"run": _serialized_run(service.next_grading_run)}


def test_get_grading_run_returns_run_and_its_results() -> None:
    run = replace(_run(3, status=RunStatus.COMPLETED, completed=1, total=1), kind=GRADING_RUN_KIND)
    result = _grading_result(5, item_id=11, run_id=3)
    other = _grading_result(6, item_id=12, run_id=4)
    service = _FakeTrainingService()
    service.grading_runs = [run]
    service.grading_results = [result, other]

    response = _client(service).get("/api/grading/runs/3")

    assert response.status_code == 200
    assert response.json() == {"run": _serialized_run(run), "results": [_serialized_grading(result)]}
    assert service.list_grading_results_run_ids == [3]


def test_grading_start_and_run_lookup_map_domain_errors_to_readable_envelopes() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    client = _client(service)

    service.start_grading_error = NoActiveRubricVersionError("No active Rubric Version is available for Grading.")
    no_active = client.post("/api/grading/runs")

    service.get_grading_error = RunNotFoundError("Run 99 does not exist.")
    missing = client.get("/api/grading/runs/99")

    assert no_active.status_code == 409
    assert no_active.json() == {
        "error": {
            "code": "no_active_rubric",
            "message": "No active Rubric Version is available for Grading.",
            "hint": "Derive or activate a Rubric Version on the Rubric view, then start a grading Run.",
        }
    }
    assert missing.status_code == 404
    assert missing.json() == {
        "error": {
            "code": "run_not_found",
            "message": "Run 99 does not exist.",
            "hint": "Refresh the grading Runs and try again.",
        }
    }


def test_grading_stream_emits_progress_until_done() -> None:
    pending = replace(_run(3, status=RunStatus.PENDING, completed=0, total=2), kind=GRADING_RUN_KIND, started_at=None, finished_at=None)
    running = replace(_run(3, status=RunStatus.RUNNING, completed=1, total=2), kind=GRADING_RUN_KIND, started_at=_CREATED_AT, finished_at=None)
    completed = replace(_run(3, status=RunStatus.COMPLETED, completed=2, total=2), kind=GRADING_RUN_KIND)
    service = _FakeTrainingService()
    service.grading_runs = [completed]
    service.stream_grading_snapshots = [pending, running, completed]

    response = _client(service).get("/api/grading/runs/3/stream")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    events = _parse_sse(response.text)
    assert [name for name, _ in events] == ["progress", "progress", "progress", "done"]
    assert [data["run"]["status"] for name, data in events if name == "progress"] == ["pending", "running", "completed"]
    assert events[-1][1] == {"run": _serialized_run(completed)}
    assert service.stream_grading_calls == [3]


def test_grading_stream_emits_failed_event_with_persisted_error() -> None:
    running = replace(_run(3, status=RunStatus.RUNNING, completed=1, total=2), kind=GRADING_RUN_KIND, started_at=_CREATED_AT, finished_at=None)
    failed = replace(_run(3, status=RunStatus.FAILED, completed=1, total=2, error="grader unavailable"), kind=GRADING_RUN_KIND)
    service = _FakeTrainingService()
    service.grading_runs = [failed]
    service.stream_grading_snapshots = [running, failed]

    response = _client(service).get("/api/grading/runs/3/stream")

    assert response.status_code == 200
    events = _parse_sse(response.text)
    assert [name for name, _ in events] == ["progress", "progress", "failed"]
    assert events[-1][1]["run"] == _serialized_run(failed)
    assert events[-1][1]["error"] == {
        "code": "grading_failed",
        "message": "grader unavailable",
        "hint": "",
    }


def test_grading_stream_maps_unknown_run_and_rejects_cross_site_requests() -> None:
    service = _FakeTrainingService()
    service.stream_grading_error = RunNotFoundError("Run 99 does not exist.")
    client = _client(service)

    missing = client.get("/api/grading/runs/99/stream")
    cross_site = client.get("/api/grading/runs/3/stream", headers={"Sec-Fetch-Site": "cross-site"})

    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "run_not_found"
    assert cross_site.status_code == 403
    assert cross_site.json()["error"]["code"] == "cross_origin"


def test_get_dataset_returns_examples_and_passes_filters_to_service() -> None:
    service = _FakeTrainingService()
    example = _example(11)
    service.dataset_examples = [example]
    client = _client(service)

    unfiltered = client.get("/api/dataset")
    filtered = client.get(
        "/api/dataset",
        params={"item_type": "user_story", "rubric_version_id": 1, "quality_band": "medium", "disagreement": "true"},
    )

    assert unfiltered.status_code == 200
    assert unfiltered.json() == {"examples": [_serialized_example(example)]}
    assert filtered.status_code == 200
    assert filtered.json() == {"examples": [_serialized_example(example)]}
    assert service.list_dataset_calls == [
        {
            "item_type": None,
            "rubric_version_id": None,
            "quality_band": None,
            "disagreement": None,
            "tolerance": DEFAULT_TARGET_GRADE_TOLERANCE,
        },
        {
            "item_type": "user_story",
            "rubric_version_id": 1,
            "quality_band": QualityBand.MEDIUM,
            "disagreement": True,
            "tolerance": DEFAULT_TARGET_GRADE_TOLERANCE,
        },
    ]


def test_dataset_maps_invalid_filter_errors_to_readable_envelopes() -> None:
    service = _FakeTrainingService()
    service.list_dataset_error = GradingValidationError("Unknown quality band 'excellent'. Expected one of: low, medium, high.")
    client = _client(service)

    response = client.get("/api/dataset", params={"quality_band": "low"})

    assert response.status_code == 400
    assert response.json() == {
        "error": {
            "code": "invalid_grading",
            "message": "Unknown quality band 'excellent'. Expected one of: low, medium, high.",
            "hint": "Select a valid Item Type, Rubric Version, quality band, and target-grade disagreement filter.",
        }
    }


def test_main_app_mounts_grading_and_dataset_under_training_namespace() -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    service.dataset_examples = [_example(11)]
    app = create_app(
        settings=_settings(),
        training_service_factory=lambda: cast("object", service),  # type: ignore[arg-type,return-value]
    )
    client = TestClient(app)

    grading = client.get("/training/api/grading")
    dataset = client.get("/training/api/dataset")
    start = client.post("/training/api/grading/runs")

    assert grading.status_code == 200
    assert grading.json() == {"runs": [], "ungraded_items": []}
    assert dataset.status_code == 200
    assert dataset.json()["examples"][0]["quality_band"] == "medium"
    assert start.status_code == 201
    assert start.json()["run"]["kind"] == "grading"
