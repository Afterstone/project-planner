"""Web contract and migration tests for selection runs and Experiments."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import cast

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from project_planner.training import (
    Experiment,
    ExperimentConfig,
    ExperimentNotFoundError,
    ExperimentValidationError,
    SelectionConfig,
    SelectionRun,
    SelectionRunNotFoundError,
    SelectionValidationError,
    TrainingDatabase,
    TrainingExample,
    upgrade_database,
)
from project_planner.web import create_training_app

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


def _selection_run(run_id: int = 1) -> SelectionRun:
    return SelectionRun(
        id=run_id,
        strategy="stratified",
        criteria={"strategy": "stratified", "tolerance": 1.0, "seed": 3},
        seed=3,
        considered_item_ids=(1, 2, 3),
        selected_item_ids=(1, 2),
        created_at=_CREATED_AT,
    )


def _serialized_selection(run: SelectionRun) -> dict[str, object]:
    return {
        "id": run.id,
        "strategy": run.strategy,
        "criteria": dict(run.criteria),
        "seed": run.seed,
        "considered_item_ids": list(run.considered_item_ids),
        "selected_item_ids": list(run.selected_item_ids),
        "created_at": run.created_at.isoformat(),
    }


def _experiment(experiment_id: int = 1) -> Experiment:
    return Experiment(
        id=experiment_id,
        name="baseline",
        selection_run_id=1,
        selection_criteria={"strategy": "stratified", "tolerance": 1.0, "seed": 3},
        split_criteria={"train_ratio": 0.7, "validation_ratio": 0.15, "test_ratio": 0.15, "stratify_by": ["item_type", "quality_band"]},
        seed=3,
        optimizer_settings={"optimizer": "gepa"},
        train_item_ids=(1, 2),
        validation_item_ids=(3,),
        test_item_ids=(4,),
        metrics={},
        created_at=_CREATED_AT,
    )


def _serialized_experiment(experiment: Experiment) -> dict[str, object]:
    return {
        "id": experiment.id,
        "name": experiment.name,
        "selection_run_id": experiment.selection_run_id,
        "selection_criteria": dict(experiment.selection_criteria),
        "split_criteria": dict(experiment.split_criteria),
        "seed": experiment.seed,
        "optimizer_settings": dict(experiment.optimizer_settings),
        "train_item_ids": list(experiment.train_item_ids),
        "validation_item_ids": list(experiment.validation_item_ids),
        "test_item_ids": list(experiment.test_item_ids),
        "metrics": dict(experiment.metrics),
        "created_at": experiment.created_at.isoformat(),
    }


class _FakeService:
    def __init__(self) -> None:
        self.selection_runs: list[SelectionRun] = []
        self.experiments: list[Experiment] = []
        self.selection_calls: list[SelectionConfig] = []
        self.experiment_calls: list[ExperimentConfig] = []
        self.error: Exception | None = None

    def _raise(self) -> None:
        if self.error is not None:
            raise self.error

    def run_selection(self, config: SelectionConfig | None = None) -> SelectionRun:
        self._raise()
        self.selection_calls.append(config or SelectionConfig())
        run = _selection_run(len(self.selection_runs) + 1)
        self.selection_runs.append(run)
        return run

    def list_selection_runs(self) -> tuple[SelectionRun, ...]:
        self._raise()
        return tuple(self.selection_runs)

    def get_selection_run(self, selection_run_id: int) -> SelectionRun:
        self._raise()
        for run in self.selection_runs:
            if run.id == selection_run_id:
                return run
        raise SelectionRunNotFoundError(f"Selection run {selection_run_id} does not exist.")

    def create_experiment(self, config: ExperimentConfig | None = None) -> Experiment:
        self._raise()
        self.experiment_calls.append(config or ExperimentConfig())
        experiment = _experiment(len(self.experiments) + 1)
        self.experiments.append(experiment)
        return experiment

    def list_experiments(self) -> tuple[Experiment, ...]:
        self._raise()
        return tuple(self.experiments)

    def get_experiment(self, experiment_id: int) -> Experiment:
        self._raise()
        for experiment in self.experiments:
            if experiment.id == experiment_id:
                return experiment
        raise ExperimentNotFoundError(f"Experiment {experiment_id} does not exist.")

    def list_experiment_examples(self, experiment_id: int) -> tuple[TrainingExample, ...]:
        self._raise()
        self.get_experiment(experiment_id)
        return ()


def _client(service: _FakeService) -> TestClient:
    return TestClient(create_training_app(service_factory=lambda: cast("object", service)))  # type: ignore[arg-type]


def test_selection_run_and_experiment_routes_round_trip_payloads_and_guard_cross_origin() -> None:
    service = _FakeService()
    client = _client(service)

    rejected = client.post("/api/selection-runs", json={"tolerance": 0.5}, headers={"Sec-Fetch-Site": "cross-site"})
    selection = client.post(
        "/api/selection-runs",
        json={"tolerance": 0.5, "seed": 3, "max_per_cell": 2, "criteria": {"tolerance": 0.5}},
    )
    runs = client.get("/api/selection-runs")
    single = client.get("/api/selection-runs/1")
    rejected_experiment = client.post("/api/experiments", json={"seed": 4}, headers={"Sec-Fetch-Site": "cross-site"})
    experiment = client.post(
        "/api/experiments",
        json={
            "name": "baseline",
            "selection": {"tolerance": 0.5, "seed": 3},
            "split": {"train_ratio": 0.7, "validation_ratio": 0.15, "test_ratio": 0.15},
            "seed": 4,
            "optimizer_settings": {"optimizer": "gepa"},
        },
    )
    experiments = client.get("/api/experiments")
    single_experiment = client.get("/api/experiments/1")
    examples = client.get("/api/experiments/1/examples")

    assert rejected.status_code == 403
    assert selection.status_code == 201
    assert selection.json() == {"selection_run": _serialized_selection(service.selection_runs[0])}
    assert service.selection_calls[0].tolerance == 0.5
    assert service.selection_calls[0].seed == 3
    assert service.selection_calls[0].max_per_cell == 2
    assert runs.json() == {"selection_runs": [_serialized_selection(service.selection_runs[0])]}
    assert single.json() == {"selection_run": _serialized_selection(service.selection_runs[0])}
    assert rejected_experiment.status_code == 403
    assert experiment.status_code == 201
    assert experiment.json() == {"experiment": _serialized_experiment(service.experiments[0])}
    config = service.experiment_calls[0]
    assert config.name == "baseline"
    assert config.seed == 4
    assert config.selection.tolerance == 0.5
    assert config.split.train_ratio == 0.7
    assert dict(config.optimizer_settings) == {"optimizer": "gepa"}
    assert experiments.json() == {"experiments": [_serialized_experiment(service.experiments[0])]}
    assert single_experiment.json() == {"experiment": _serialized_experiment(service.experiments[0])}
    assert examples.json() == {"examples": []}


def test_selection_and_experiment_routes_map_domain_errors_to_readable_envelopes() -> None:
    service = _FakeService()
    client = _client(service)

    service.error = SelectionValidationError("Target-grade disagreement tolerance must be a finite number of 0 or greater.")
    invalid_selection = client.post("/api/selection-runs", json={"tolerance": -1})
    service.error = ExperimentValidationError("Split train, validation, and test ratios must sum to 1.")
    invalid_experiment = client.post("/api/experiments", json={"split": {"train_ratio": 0.9, "validation_ratio": 0.1, "test_ratio": 0.1}})
    service.error = SelectionRunNotFoundError("Selection run 99 does not exist.")
    missing_selection = client.get("/api/selection-runs/99")
    service.error = ExperimentNotFoundError("Experiment 99 does not exist.")
    missing_experiment = client.get("/api/experiments/99")

    assert invalid_selection.status_code == 400
    assert invalid_selection.json()["error"]["code"] == "invalid_selection"
    assert invalid_experiment.status_code == 400
    assert invalid_experiment.json()["error"]["code"] == "invalid_experiment"
    assert missing_selection.status_code == 404
    assert missing_selection.json()["error"]["code"] == "selection_run_not_found"
    assert missing_experiment.status_code == 404
    assert missing_experiment.json()["error"]["code"] == "experiment_not_found"


def test_training_page_exposes_selection_and_experiment_controls() -> None:
    client = _client(_FakeService())

    index = client.get("/")
    script = client.get("/static/app.js")

    assert index.status_code == 200
    assert "Selection" in index.text
    assert "Experiments" in index.text
    assert "experiment-form" in index.text
    assert "split-train-ratio" in index.text
    assert script.status_code == 200
    assert "api/experiments" in script.text
    assert "api/selection-runs" in script.text
    assert "comparability" in script.text.lower()
    assert "split membership" in script.text.lower()


def test_upgrade_database_creates_selection_run_and_experiment_tables(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'training.db'}"
    upgrade_database(url)
    with TrainingDatabase(url, migrate=False) as database:
        inspector = inspect(database.engine)
        assert {"selection_runs", "experiments"} <= database.table_names()
        selection_columns = {column["name"] for column in inspector.get_columns("selection_runs")}
        assert {"id", "strategy", "criteria", "seed", "considered_item_ids", "selected_item_ids", "created_at"} <= selection_columns
        experiment_columns = {column["name"] for column in inspector.get_columns("experiments")}
        assert {
            "id",
            "name",
            "selection_run_id",
            "selection_criteria",
            "split_criteria",
            "seed",
            "optimizer_settings",
            "train_item_ids",
            "validation_item_ids",
            "test_item_ids",
            "metrics",
            "created_at",
        } <= experiment_columns
        assert any(key["referred_table"] == "selection_runs" for key in inspector.get_foreign_keys("experiments"))
