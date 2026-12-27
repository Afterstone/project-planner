"""Contract tests for the training vertical's web sub-app with an injected fake service."""

from __future__ import annotations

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
    NoActiveRubricVersionError,
    RubricDimension,
    RubricValidationError,
    RubricVersion,
    RubricVersionNotFoundError,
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


def test_get_triage_returns_active_rubric_version_and_persisted_results() -> None:
    active = _version(1, 1, active=True)
    first = _triage_result(1)
    second = _triage_result(2)
    service = _FakeTrainingService((active,))
    service.triage_results = [first, second]

    response = _client(service).get("/api/triage")

    assert response.status_code == 200
    assert response.json() == {
        "active_version": _serialized(active),
        "results": [_serialized_triage(first), _serialized_triage(second)],
    }


def test_get_triage_returns_no_active_rubric_version_when_rubric_not_configured() -> None:
    service = _FakeTrainingService()

    response = _client(service).get("/api/triage")

    assert response.status_code == 200
    assert response.json() == {"active_version": None, "results": []}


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

    assert page.status_code == 200
    assert "Rubric" in page.text
    assert "Triage" in page.text
    assert api.status_code == 200
    assert api.json()["active_version"]["version_number"] == 1
    assert derive.status_code == 200
    assert service.derive_calls == 1
    assert triage.status_code == 200
    assert triage.json()["triage_result"]["id"] == 7
    assert triage_history.status_code == 200
    assert len(triage_history.json()["results"]) == 1


@pytest.mark.parametrize("path", ["/api/rubric/derive", "/api/rubric/versions/1/activate", "/api/triage"])
def test_training_actions_require_same_origin_guard(path: str) -> None:
    service = _FakeTrainingService((_version(1, 1, active=True),))
    client = _client(service)

    response = client.post(path, headers={"Sec-Fetch-Site": "cross-site"})

    assert response.status_code == 403
    assert response.json()["error"]["code"] == "cross_origin"
