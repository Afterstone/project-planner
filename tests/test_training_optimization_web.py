"""Web contract and migration tests for optimization Runs, artifacts, and artifact-aware Triage."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    OPTIMIZATION_RUN_KIND,
    Experiment,
    ExperimentNotFoundError,
    ExperimentValidationError,
    OptimizationValidationError,
    PredictorState,
    Run,
    RunNotFoundError,
    RunStatus,
    SplitMembership,
    TrainingDatabase,
    TriageDimensionResult,
    TriageItem,
    TriagerArtifact,
    TriagerArtifactMismatchError,
    TriagerArtifactNotFoundError,
    TriagerArtifactOption,
    TriagerArtifactValidationError,
    TriageResult,
    TriageValidationError,
    upgrade_database,
)
from project_planner.web import create_training_app

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


def _artifact() -> TriagerArtifact:
    return TriagerArtifact(
        rubric_version_id=1,
        optimizer="gepa",
        dimensions={
            "Clarity": PredictorState(
                instructions="Optimized Clarity instructions",
                demos=({"title": "Demo", "description": "Body", "item_type": "issue", "score": 8, "feedback": "Demo feedback."},),
            ),
            "Scope": PredictorState(instructions="Optimized Scope instructions"),
        },
        format_predictor=PredictorState(instructions="Optimized Format instructions"),
        metadata={"trained_at": _CREATED_AT.isoformat(), "train_example_count": 4},
    )


def _experiment(experiment_id: int = 1, *, optimized: bool = True) -> Experiment:
    artifact = _artifact()
    return Experiment(
        id=experiment_id,
        name="baseline",
        selection_run_id=1,
        selection_criteria={"strategy": "stratified", "tolerance": 1.0, "seed": 3},
        split_criteria={"train_ratio": 0.7, "validation_ratio": 0.15, "test_ratio": 0.15, "stratify_by": ("item_type", "quality_band")},
        seed=3,
        optimizer_settings={"optimizer": "gepa"},
        split=SplitMembership(train_item_ids=(1, 2), validation_item_ids=(3,), test_item_ids=(4,)),
        metrics={
            "primary_metric": "per_dimension_mae",
            "validation": {
                "example_count": 1,
                "per_dimension_mae": {"Clarity": 1.0},
                "mean_mae": 1.0,
                "rank_correlation": 1.0,
                "format_adherence_accuracy": 1.0,
                "feedback": [],
            },
            "test": {
                "example_count": 1,
                "per_dimension_mae": {"Clarity": 1.0},
                "mean_mae": 1.0,
                "rank_correlation": None,
                "format_adherence_accuracy": None,
                "feedback": [],
            },
        }
        if optimized
        else {},
        triager_artifact=f"experiment:{experiment_id}" if optimized else None,
        created_at=_CREATED_AT,
        triager_program=artifact.to_dict() if optimized else None,
    )


def _run(run_id: int = 5, *, status: RunStatus = RunStatus.COMPLETED, completed: int = 3, total: int = 3) -> Run:
    experiment = _experiment()
    return Run(
        id=run_id,
        kind=OPTIMIZATION_RUN_KIND,
        status=status,
        completed=completed,
        total=total,
        error="optimizer unavailable" if status == RunStatus.FAILED else None,
        config={
            "experiment_id": 1,
            "optimizer": "gepa",
            "optimizer_settings": {"optimizer": "gepa"},
            "rubric_version_id": 1,
            "train_item_ids": [1, 2],
            "validation_item_ids": [3],
            "test_item_ids": [4],
        },
        rubric_version_id=1,
        created_at=_CREATED_AT,
        started_at=None if status == RunStatus.PENDING else _CREATED_AT,
        finished_at=_CREATED_AT if status in {RunStatus.COMPLETED, RunStatus.FAILED} else None,
        result={"metrics": experiment.metrics, "experiment_id": 1} if status == RunStatus.COMPLETED else None,
    )


def _jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if hasattr(value, "items"):
        return {str(key): _jsonable(item) for key, item in value.items()}  # type: ignore[union-attr]
    if isinstance(value, list | tuple):
        return [_jsonable(item) for item in value]
    return value


def _serialized_run(run: Run) -> dict[str, object]:
    payload: dict[str, object] = {
        "id": run.id,
        "kind": run.kind,
        "status": run.status.value,
        "progress": {"completed": run.completed, "total": run.total},
        "error": run.error,
        "config": _jsonable(dict(run.config)),
        "rubric_version_id": run.rubric_version_id,
        "created_at": run.created_at.isoformat(),
        "started_at": None if run.started_at is None else run.started_at.isoformat(),
        "finished_at": None if run.finished_at is None else run.finished_at.isoformat(),
    }
    if run.result is not None:
        payload["result"] = _jsonable(dict(run.result))
    return payload


def _triage_result(result_id: int = 7, *, artifact_ref: str = BASELINE_TRIAGER_ARTIFACT) -> TriageResult:
    return TriageResult(
        id=result_id,
        title="Add login",
        description="Users need to log in with email.",
        item_type="user_story",
        rubric_version_id=1,
        artifact_ref=artifact_ref,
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
        "artifact_ref": result.artifact_ref,
        "format_adherence": result.format_adherence,
        "aggregate_score": result.aggregate_score,
        "created_at": result.created_at.isoformat(),
        "dimensions": [{"name": item.name, "score": item.score, "feedback": item.feedback} for item in result.dimensions],
    }


class _FakeOptimizationService:
    def __init__(self) -> None:
        self.experiments: list[Experiment] = [_experiment()]
        self.optimization_runs: list[Run] = []
        self.next_run: Run | None = None
        self.stream_snapshots: list[Run] = []
        self.triage_results: list[TriageResult] = []
        self.triage_calls: list[tuple[TriageItem, str]] = []
        self.start_calls: list[int] = []
        self.get_optimization_calls: list[int] = []
        self.list_optimization_filters: list[int | None] = []
        self.stream_calls: list[int] = []
        self.error: Exception | None = None

    def _raise(self) -> None:
        if self.error is not None:
            raise self.error

    def list_experiments(self) -> tuple[Experiment, ...]:
        self._raise()
        return tuple(self.experiments)

    def get_experiment(self, experiment_id: int) -> Experiment:
        self._raise()
        for experiment in self.experiments:
            if experiment.id == experiment_id:
                return experiment
        raise ExperimentNotFoundError(f"Experiment {experiment_id} does not exist.")

    def get_experiment_artifact(self, experiment_id: int) -> TriagerArtifact:
        self._raise()
        experiment = self.get_experiment(experiment_id)
        if experiment.triager_program is None:
            raise TriagerArtifactNotFoundError(f"Experiment {experiment_id} has no optimized Triager artifact.")
        return TriagerArtifact.from_dict(dict(experiment.triager_program))

    def start_optimization(self, experiment_id: int) -> Run:
        self.start_calls.append(experiment_id)
        self._raise()
        self.get_experiment(experiment_id)
        run = self.next_run or _run(len(self.optimization_runs) + 1, status=RunStatus.PENDING, completed=0, total=3)
        self.optimization_runs.append(run)
        return run

    def list_optimization_runs(self, *, experiment_id: int | None = None) -> tuple[Run, ...]:
        self.list_optimization_filters.append(experiment_id)
        self._raise()
        return tuple(run for run in self.optimization_runs if experiment_id is None or run.config.get("experiment_id") == experiment_id)

    def get_optimization_run(self, run_id: int) -> Run:
        self.get_optimization_calls.append(run_id)
        self._raise()
        run = next((candidate for candidate in self.optimization_runs if candidate.id == run_id), None)
        if run is None:
            raise RunNotFoundError(f"Run {run_id} does not exist.")
        return run

    def stream_optimization_run(self, run_id: int) -> Iterator[Run]:
        self.stream_calls.append(run_id)
        self._raise()
        return iter(self.stream_snapshots)

    def list_triager_artifacts(self) -> tuple[TriagerArtifactOption, ...]:
        self._raise()
        options = [
            TriagerArtifactOption(
                ref=BASELINE_TRIAGER_ARTIFACT,
                kind="baseline",
                label="Baseline Triager",
                experiment_id=None,
                rubric_version_id=None,
                optimizer=None,
                created_at=None,
            )
        ]
        for experiment in self.experiments:
            if experiment.triager_program is None:
                continue
            artifact = TriagerArtifact.from_dict(dict(experiment.triager_program))
            options.append(
                TriagerArtifactOption(
                    ref=f"experiment:{experiment.id}",
                    kind="optimized",
                    label=f"{experiment.name or f'Experiment #{experiment.id}'} · {artifact.optimizer}",
                    experiment_id=experiment.id,
                    rubric_version_id=artifact.rubric_version_id,
                    optimizer=artifact.optimizer,
                    created_at=experiment.created_at,
                )
            )
        return tuple(options)

    def triage_item(self, item: TriageItem, *, artifact_ref: str = BASELINE_TRIAGER_ARTIFACT) -> TriageResult:
        self.triage_calls.append((item, artifact_ref))
        self._raise()
        result = _triage_result(len(self.triage_results) + 1, artifact_ref=artifact_ref)
        self.triage_results.append(result)
        return result

    def list_triage_results(self) -> tuple[TriageResult, ...]:
        self._raise()
        return tuple(self.triage_results)

    def get_triage_result(self, triage_id: int) -> TriageResult:
        self._raise()
        for result in self.triage_results:
            if result.id == triage_id:
                return result
        raise TriageValidationError(f"Triage result {triage_id} does not exist.")


def _client(service: _FakeOptimizationService) -> TestClient:
    return TestClient(create_training_app(service_factory=lambda: cast("object", service)))  # type: ignore[arg-type]


def _parse_sse(text: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        name = lines[0].removeprefix("event:").strip()
        data = json.loads("\n".join(line.removeprefix("data:").strip() for line in lines[1:]))
        events.append((name, data))
    return events


def test_optimization_routes_start_list_get_and_guard_cross_origin() -> None:
    service = _FakeOptimizationService()
    pending = _run(5, status=RunStatus.PENDING, completed=0, total=3)
    service.next_run = pending
    client = _client(service)

    rejected = client.post("/api/experiments/1/optimization-runs", headers={"Sec-Fetch-Site": "cross-site"})
    accepted = client.post("/api/experiments/1/optimization-runs", headers={"Sec-Fetch-Site": "same-origin"})
    accepted_body = accepted.json()
    listed = client.get("/api/optimization-runs")
    filtered = client.get("/api/optimization-runs?experiment_id=1")
    other_filter = client.get("/api/optimization-runs?experiment_id=99")
    single = client.get("/api/optimization-runs/5")
    artifact = client.get("/api/experiments/1/artifact")
    experiments = client.get("/api/experiments")

    assert rejected.status_code == 403
    assert accepted.status_code == 201
    assert service.start_calls == [1]
    assert accepted_body == {"run": _serialized_run(pending)}
    assert listed.json() == {"runs": [_serialized_run(pending)]}
    assert filtered.json() == {"runs": [_serialized_run(pending)]}
    assert other_filter.json() == {"runs": []}
    assert service.list_optimization_filters == [None, 1, 99]
    assert single.status_code == 200
    assert single.json() == {"run": _serialized_run(pending)}
    assert artifact.status_code == 200
    artifact_body = artifact.json()
    assert artifact_body["artifact"]["ref"] == "experiment:1"
    assert artifact_body["artifact"]["optimizer"] == "gepa"
    assert artifact_body["artifact"]["dimensions"][0]["name"] == "Clarity"
    assert artifact_body["program"] == _artifact().to_dict()
    assert experiments.status_code == 200
    experiment_payload = experiments.json()["experiments"][0]
    assert experiment_payload["artifact_metadata"]["ref"] == "experiment:1"
    assert experiment_payload["artifact_metadata"]["optimizer"] == "gepa"
    assert experiment_payload["metrics"]["validation"]["per_dimension_mae"] == {"Clarity": 1.0}


def test_optimization_routes_map_errors_and_stream_progress() -> None:
    service = _FakeOptimizationService()
    pending = _run(5, status=RunStatus.PENDING, completed=0, total=3)
    running = _run(5, status=RunStatus.RUNNING, completed=1, total=3)
    completed = _run(5, status=RunStatus.COMPLETED, completed=3, total=3)
    service.optimization_runs = [completed]
    service.stream_snapshots = [pending, running, completed]
    client = _client(service)

    response = client.get("/api/optimization-runs/5/stream")
    events = _parse_sse(response.text)
    assert response.status_code == 200
    assert [name for name, _ in events] == ["progress", "progress", "progress", "done"]
    assert [data["run"]["status"] for name, data in events if name == "progress"] == ["pending", "running", "completed"]
    assert events[-1][1] == {"run": _serialized_run(completed)}
    assert service.stream_calls == [5]

    failed = _run(6, status=RunStatus.FAILED, completed=1, total=3)
    service.optimization_runs = [failed]
    service.stream_snapshots = [_run(6, status=RunStatus.RUNNING, completed=1, total=3), failed]
    failed_response = client.get("/api/optimization-runs/6/stream")
    failed_events = _parse_sse(failed_response.text)
    assert [name for name, _ in failed_events] == ["progress", "progress", "failed"]
    assert failed_events[-1][1]["run"] == _serialized_run(failed)
    assert failed_events[-1][1]["error"]["code"] == "optimization_failed"
    assert failed_events[-1][1]["error"]["message"] == "optimizer unavailable"

    service.error = OptimizationValidationError("Unknown Optimizer 'missing'.")
    invalid = client.post("/api/experiments/1/optimization-runs")
    service.error = ExperimentNotFoundError("Experiment 99 does not exist.")
    missing_experiment = client.post("/api/experiments/99/optimization-runs")
    service.error = RunNotFoundError("Run 99 does not exist.")
    missing_run = client.get("/api/optimization-runs/99")
    service.error = TriagerArtifactNotFoundError("Experiment 1 has no optimized Triager artifact.")
    missing_artifact = client.get("/api/experiments/1/artifact")
    service.error = ExperimentValidationError("bad experiment")
    invalid_experiment = client.get("/api/experiments/1")

    assert invalid.status_code == 400
    assert invalid.json()["error"]["code"] == "invalid_optimization"
    assert "Supported" in invalid.json()["error"]["hint"] or "supported optimizer" in invalid.json()["error"]["hint"]
    assert missing_experiment.status_code == 404
    assert missing_experiment.json()["error"]["code"] == "experiment_not_found"
    assert missing_run.status_code == 404
    assert missing_run.json()["error"]["code"] == "run_not_found"
    assert missing_artifact.status_code == 404
    assert missing_artifact.json()["error"]["code"] == "triager_artifact_not_found"
    assert invalid_experiment.status_code == 400
    assert invalid_experiment.json()["error"]["code"] == "invalid_experiment"


def test_triage_artifact_errors_map_to_specific_codes() -> None:
    service = _FakeOptimizationService()
    client = _client(service)
    payload = {"title": "Add login", "description": "Users need to log in.", "item_type": "user_story"}

    service.error = TriagerArtifactValidationError("Unknown Triager artifact 'missing-artifact'.")
    invalid_artifact = client.post("/api/triage", json={**payload, "artifact_ref": "missing-artifact"})
    service.error = TriagerArtifactMismatchError("Optimized Triager artifact experiment:1 was trained for Rubric Version 1, not 2.")
    mismatched_artifact = client.post("/api/triage", json={**payload, "artifact_ref": "experiment:1"})

    assert invalid_artifact.status_code == 400
    assert invalid_artifact.json()["error"]["code"] == "invalid_triager_artifact"
    assert "Triager artifact" in invalid_artifact.json()["error"]["hint"]
    assert mismatched_artifact.status_code == 400
    assert mismatched_artifact.json()["error"]["code"] == "triager_artifact_mismatch"
    assert "Rubric Version" in mismatched_artifact.json()["error"]["hint"]


def test_triage_selects_baseline_or_optimized_artifact_and_persists_reference() -> None:
    service = _FakeOptimizationService()
    client = _client(service)

    artifacts = client.get("/api/triage/artifacts")
    baseline = client.post(
        "/api/triage",
        json={"title": "Add login", "description": "Users need to log in.", "item_type": "user_story"},
    )
    optimized = client.post(
        "/api/triage",
        json={
            "title": "Add login",
            "description": "Users need to log in.",
            "item_type": "user_story",
            "artifact_ref": "experiment:1",
        },
    )
    rejected = client.post(
        "/api/triage",
        json={"title": "Add login", "description": "Users need to log in.", "item_type": "user_story", "artifact_ref": "experiment:1"},
        headers={"Sec-Fetch-Site": "cross-site"},
    )

    assert artifacts.status_code == 200
    assert [item["ref"] for item in artifacts.json()["artifacts"]] == ["baseline", "experiment:1"]
    assert artifacts.json()["artifacts"][1]["kind"] == "optimized"
    assert artifacts.json()["artifacts"][1]["optimizer"] == "gepa"
    assert artifacts.json()["artifacts"][1]["rubric_version_id"] == 1
    assert baseline.status_code == 200
    assert baseline.json() == {"triage_result": _serialized_triage(service.triage_results[0])}
    assert baseline.json()["triage_result"]["artifact_ref"] == "baseline"
    assert optimized.status_code == 200
    assert optimized.json()["triage_result"]["artifact_ref"] == "experiment:1"
    assert optimized.json()["triage_result"]["rubric_version_id"] == 1
    assert rejected.status_code == 403
    assert [artifact_ref for _, artifact_ref in service.triage_calls] == ["baseline", "experiment:1"]


def test_training_page_exposes_optimization_comparison_and_triage_artifact_controls() -> None:
    client = _client(_FakeOptimizationService())

    index = client.get("/")
    script = client.get("/static/app.js")

    assert index.status_code == 200
    assert "bootstrap_few_shot" in index.text
    assert "triage-artifact" in index.text
    assert 'option value="baseline"' in index.text
    assert "selected" not in index.text.lower() or "optimized Triager artifact" in index.text
    assert script.status_code == 200
    assert "api/optimization-runs" in script.text
    assert "api/triage/artifacts" in script.text
    assert "per_dimension_mae" in script.text
    assert "rank_correlation" in script.text
    assert "format_adherence_accuracy" in script.text
    assert "textual feedback" in script.text.lower()
    assert "artifact_metadata" in script.text
    assert "optimization-runs" in script.text
    assert "artifact_ref" in script.text
    assert "selected artifact" not in script.text.lower() or "artifact_ref" in script.text


def test_upgrade_database_adds_optimization_result_and_artifact_program_columns(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'training.db'}"
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database:
        inspector = inspect(database.engine)
        experiment_columns = {column["name"] for column in inspector.get_columns("experiments")}
        assert "triager_program" in experiment_columns
        assert "optimization_results" in database.table_names()
        result_columns = {column["name"] for column in inspector.get_columns("optimization_results")}
        assert {"run_id", "experiment_id", "metrics", "artifact_metadata", "triager_artifact", "triager_program", "created_at"} <= result_columns
        assert any(key["referred_table"] == "runs" for key in inspector.get_foreign_keys("optimization_results"))
        assert any(key["referred_table"] == "experiments" for key in inspector.get_foreign_keys("optimization_results"))
