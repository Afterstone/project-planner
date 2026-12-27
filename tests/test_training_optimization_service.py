"""Service and domain tests for Optimization Runs and optimized Triager artifacts."""

from __future__ import annotations

import json
import threading
from contextlib import nullcontext
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import dspy
import pytest
from rubric_dimension_helpers import dimension

from project_planner.judge_rules import JudgeRuleSet
from project_planner.llm import LLMConfigError
from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    DEFAULT_OPTIMIZER,
    OPTIMIZATION_RUN_KIND,
    ArtifactTriager,
    BootstrapFewShotOptimizer,
    Experiment,
    ExperimentConfig,
    GenerationRequest,
    GEPAOptimizer,
    GradingDimensionResult,
    GradingEvaluation,
    GradingResult,
    OptimizationRequest,
    OptimizationResult,
    OptimizationValidationError,
    PredictorState,
    ProjectBoardItem,
    Provenance,
    QualityProfile,
    RubricDimension,
    RubricVersion,
    RunStatus,
    SamplingConfig,
    SelectionConfig,
    SplitConfig,
    SyntheticItemContent,
    TrainingDatabase,
    TrainingExample,
    TrainingService,
    TriageDimensionResult,
    TriageEvaluation,
    TriageItem,
    TriagerArtifact,
    TriagerArtifactMismatchError,
    TriagerArtifactNotFoundError,
    TriagerArtifactValidationError,
    experiment_triager_artifact_ref,
    rank_correlation,
    resolve_builtin_optimizer,
)
from project_planner.training.db import ExperimentRow

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


class _NoopDeriver:
    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        return (dimension("Clarity"), dimension("Scope"))


class _InstantGenerator:
    model_name = "fake-strong-model"

    def __init__(self) -> None:
        self.calls: list[GenerationRequest] = []
        self._lock = threading.Lock()

    def generate(self, request: GenerationRequest) -> SyntheticItemContent:
        with self._lock:
            index = len(self.calls) + 1
            self.calls.append(request)
        return SyntheticItemContent(title=f"{request.target.item_type} #{index}", description="As a user, I want this so that I benefit.")


class _TargetGrader:
    def evaluate(self, item: object, rubric_version: object) -> GradingEvaluation:
        title = item.title
        profile = item.target_quality_profile
        assert profile is not None
        clarity = profile.targets["Clarity"]
        scope = profile.targets["Scope"]
        return GradingEvaluation(
            dimensions=(
                GradingDimensionResult(name="Clarity", score=clarity, feedback=f"Clarity grade for {title}."),
                GradingDimensionResult(name="Scope", score=scope, feedback=f"Scope grade for {title}."),
            ),
            format_adherence=True,
        )


def _make_artifact(request: OptimizationRequest) -> TriagerArtifact:
    demos_by_dimension = {
        dimension_result.name: (
            {
                "title": request.train_examples[0].item.title,
                "description": request.train_examples[0].item.description,
                "item_type": request.train_examples[0].item.item_type,
                "score": 7,
                "feedback": "Demo feedback.",
            },
        )
        for dimension_result in request.train_examples[0].grading.dimensions
    }
    return TriagerArtifact(
        rubric_version_id=request.rubric_version.id,
        optimizer="gepa",
        dimensions={
            dimension_item.name: PredictorState(
                instructions=f"Optimized {dimension_item.name} instructions",
                demos=demos_by_dimension[dimension_item.name],
            )
            for dimension_item in request.rubric_version.dimensions
        },
        format_predictor=PredictorState(
            instructions="Optimized Format Adherence instructions",
            demos=(
                {
                    "title": "Demo story",
                    "description": "As a user, I want this so that I benefit.",
                    "item_type": "user_story",
                    "expected_form": "User Story",
                    "passes_format": True,
                },
            ),
        ),
        metadata={"note": "from fake optimizer"},
    )


class _FakeOptimizer:
    name = "fake"

    def __init__(self, *, artifact_builder: object | None = None, error: Exception | None = None) -> None:
        self.requests: list[OptimizationRequest] = []
        self._artifact_builder = artifact_builder or _make_artifact
        self._error = error

    def optimize(self, request: OptimizationRequest) -> OptimizationResult:
        self.requests.append(request)
        if request.on_progress is not None:
            request.on_progress(1, 2)
        if self._error is not None:
            raise self._error
        artifact = self._artifact_builder(request)  # type: ignore[operator]
        return OptimizationResult(artifact=artifact, diagnostics={"budget_used": 4})


class _PredictionMapTriager:
    """Fake optimized Triager whose scores come from a deterministic title map."""

    def __init__(self, predictions: dict[str, tuple[int, int, bool]], artifact: TriagerArtifact | None = None) -> None:
        self.predictions = predictions
        self.artifact = artifact

    def evaluate(self, item: TriageItem, rubric_version: object) -> TriageEvaluation:
        scores = self.predictions.get(item.title, (9, 9, True))
        return TriageEvaluation(
            dimensions=(
                TriageDimensionResult(name="Clarity", score=scores[0], feedback=f"Optimized Clarity feedback for {item.title}"),
                TriageDimensionResult(name="Scope", score=scores[1], feedback=f"Optimized Scope feedback for {item.title}"),
            ),
            format_adherence=scores[2] if item.item_type == "user_story" else None,
        )


class _BaselineTriager:
    def evaluate(self, item: TriageItem, rubric_version: object) -> TriageEvaluation:
        return TriageEvaluation(
            dimensions=(
                TriageDimensionResult(name="Clarity", score=5, feedback="Baseline clarity feedback."),
                TriageDimensionResult(name="Scope", score=5, feedback="Baseline scope feedback."),
            ),
            format_adherence=False if item.item_type == "user_story" else None,
        )


def _service(
    tmp_path: Path,
    *,
    optimizer: object | None = None,
    triager: object | None = None,
    artifact_triager_factory: object | None = None,
) -> TrainingService:
    return TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_NoopDeriver(),
        triager=triager or _BaselineTriager(),  # type: ignore[arg-type]
        generator=_InstantGenerator(),  # type: ignore[arg-type]
        grader=_TargetGrader(),  # type: ignore[arg-type]
        optimizer=optimizer,  # type: ignore[arg-type]
        artifact_triager_factory=artifact_triager_factory,  # type: ignore[arg-type]
    )


def _prepare_experiment(service: TrainingService, *, item_count: int = 18) -> Experiment:
    version = service.create_rubric_version((dimension("Clarity"), dimension("Scope")))
    service.activate_rubric_version(version.id)
    generation = service.start_generation(
        SamplingConfig(
            count=item_count,
            item_types={"user_story": 1},
            topics=("onboarding",),
            quality_profiles=(
                QualityProfile(targets={"Clarity": 3, "Scope": 3}),
                QualityProfile(targets={"Clarity": 6, "Scope": 6}),
                QualityProfile(targets={"Clarity": 9, "Scope": 9}),
            ),
        )
    )
    finished_generation = service.wait_for_generation_run(generation.id, timeout=5)
    assert finished_generation.status == RunStatus.COMPLETED
    grading = service.start_grading()
    finished_grading = service.wait_for_grading_run(grading.id, timeout=5)
    assert finished_grading.status == RunStatus.COMPLETED
    return service.create_experiment(
        ExperimentConfig(
            name="optimizable",
            selection=SelectionConfig(tolerance=100.0, exclude_format_failures=False),
            split=SplitConfig(),
            seed=11,
            optimizer_settings={"optimizer": _FakeOptimizer.name, "max_metric_calls": 12},
        )
    )


def _predictions_for_experiment(service: TrainingService, experiment: Experiment) -> dict[str, tuple[int, int, bool]]:
    predictions: dict[str, tuple[int, int, bool]] = {}
    for example in service.list_experiment_examples(experiment.id):
        by_name = {result.name: result.score for result in example.grading.dimensions}
        predictions[example.item.title] = (by_name["Clarity"] + 1, by_name["Scope"] + 1, True)
    return predictions


def test_optimization_run_computes_split_metrics_persists_artifact_and_reloads(  # noqa: PLR0915 - end-to-end service contract
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_optimizer = _FakeOptimizer()
    predictions: dict[str, tuple[int, int, bool]] = {}
    created_artifacts: list[TriagerArtifact] = []

    class _ArtifactBackedPredictor:
        def __init__(self, signature: object) -> None:
            self.signature = signature
            self.demos: list[object] = []

        def __call__(self, **kwargs: object) -> object:
            instructions = getattr(self.signature, "instructions", "")
            title = str(kwargs["title"])
            scores = predictions.get(title, (9, 9, True))
            output_fields = getattr(getattr(self.signature, "output_fields", None), "keys", lambda: [])()
            if "passes_format" in list(output_fields):
                assert "Optimized Format Adherence instructions" in instructions
                return SimpleNamespace(passes_format=scores[2])
            if "Clarity" in instructions:
                assert "Optimized Clarity instructions" in instructions
                return SimpleNamespace(score=scores[0], feedback=f"Optimized Clarity feedback for {title}")
            assert "Optimized Scope instructions" in instructions
            return SimpleNamespace(score=scores[1], feedback=f"Optimized Scope feedback for {title}")

    monkeypatch.setattr(dspy, "Predict", _ArtifactBackedPredictor)

    def artifact_factory(artifact: TriagerArtifact) -> ArtifactTriager:
        created_artifacts.append(artifact)
        return artifact.build_triager()

    service = _service(tmp_path, optimizer=fake_optimizer, artifact_triager_factory=artifact_factory)
    experiment = _prepare_experiment(service)
    predictions.update(_predictions_for_experiment(service, experiment))
    examples_by_id = {example.item_id: example for example in service.list_experiment_examples(experiment.id)}
    validation_titles = {examples_by_id[item_id].item.title for item_id in experiment.validation_item_ids}
    test_titles = {examples_by_id[item_id].item.title for item_id in experiment.test_item_ids}
    assert validation_titles
    assert test_titles

    run = service.start_optimization(experiment.id)
    assert run.kind == OPTIMIZATION_RUN_KIND
    finished = service.wait_for_optimization_run(run.id, timeout=5)

    assert finished.status == RunStatus.COMPLETED
    assert finished.completed == finished.total == len(experiment.all_item_ids)
    assert finished.error is None
    assert finished.config["experiment_id"] == experiment.id
    assert finished.config["optimizer"] == "fake"
    assert finished.config["optimizer_settings"] == {"optimizer": "fake", "max_metric_calls": 12}
    assert finished.rubric_version_id == 1
    assert finished.result is not None
    assert finished.result["experiment_id"] == experiment.id
    assert finished.result["artifact"]["ref"] == experiment_triager_artifact_ref(experiment.id)

    assert len(fake_optimizer.requests) == 1
    request = fake_optimizer.requests[0]
    assert {example.item_id for example in request.train_examples} == set(experiment.train_item_ids)
    assert {example.item_id for example in request.validation_examples} == set(experiment.validation_item_ids)
    assert {example.item_id for example in request.test_examples} == set(experiment.test_item_ids)
    assert request.seed == experiment.seed
    assert request.rubric_version.id == 1
    assert dict(request.optimizer_settings) == {"optimizer": "fake", "max_metric_calls": 12}

    updated = service.get_experiment(experiment.id)
    assert updated.triager_artifact == experiment_triager_artifact_ref(experiment.id)
    assert updated.metrics["primary_metric"] == "per_dimension_mae"
    assert updated.metrics["optimizer"] == "gepa"
    assert updated.metrics["optimizer_diagnostics"] == {"budget_used": 4}
    for split_name in ("validation", "test"):
        split = updated.metrics[split_name]
        assert split["per_dimension_mae"] == {"Clarity": 1.0, "Scope": 1.0}
        assert split["mean_mae"] == 1.0
        assert split["rank_correlation"] == 1.0
        assert split["format_adherence_accuracy"] == 1.0
        assert split["example_count"] == len(getattr(experiment, f"{split_name}_item_ids"))
        assert len(split["feedback"]) == split["example_count"]
        assert split["feedback"][0]["dimensions"][0]["feedback"].startswith("Optimized Clarity feedback for")
    assert updated.metrics["validation"]["feedback"][0]["title"] in validation_titles
    assert updated.metrics["test"]["feedback"][0]["title"] in test_titles
    assert updated.triager_program is not None
    assert updated.triager_program["schema_version"] == 1
    assert updated.triager_program["rubric_version_id"] == 1
    assert updated.triager_program["optimizer"] == "gepa"
    assert updated.triager_program["dimensions"][0]["name"] == "Clarity"
    assert updated.triager_program["dimensions"][0]["predictor"]["instructions"] == "Optimized Clarity instructions"
    assert updated.triager_program["format_predictor"]["instructions"] == "Optimized Format Adherence instructions"
    assert updated.triager_program["metadata"]["experiment_id"] == experiment.id
    assert updated.triager_program["metadata"]["note"] == "from fake optimizer"
    assert updated.triager_program["metadata"]["train_example_count"] == len(experiment.train_item_ids)

    artifact = service.get_experiment_artifact(experiment.id)
    assert artifact.rubric_version_id == 1
    assert artifact.optimizer == "gepa"
    assert artifact.metadata["note"] == "from fake optimizer"
    assert artifact.metadata["trained_at"] == updated.triager_program["metadata"]["trained_at"]
    assert created_artifacts[0].metadata["note"] == "from fake optimizer"
    assert len(created_artifacts) == 1
    assets = service.list_triager_artifacts()
    assert [asset.ref for asset in assets] == [BASELINE_TRIAGER_ARTIFACT, experiment_triager_artifact_ref(experiment.id)]
    assert assets[0].kind == "baseline"
    assert assets[1].kind == "optimized"
    assert assets[1].experiment_id == experiment.id
    assert assets[1].optimizer == "gepa"
    assert assets[1].rubric_version_id == 1
    assert assets[1].created_at is not None
    assert assets[1].created_at.isoformat() == artifact.metadata["trained_at"]
    with TrainingDatabase(f"sqlite:///{tmp_path / 'training.db'}", migrate=False) as database:
        with database.session() as session:
            row = session.get(ExperimentRow, experiment.id)
            assert row is not None
            assert row.metrics == {}
            assert row.triager_artifact is None
            assert row.triager_program is None
    assert service.list_optimization_runs(experiment_id=experiment.id) == (finished,)
    assert service.list_optimization_runs(experiment_id=experiment.id + 99) == ()
    assert service.list_optimization_runs() == (finished,)
    assert service.get_optimization_run(run.id) == finished
    service.close()

    reopened = _service(tmp_path, optimizer=fake_optimizer, artifact_triager_factory=artifact_factory)
    reloaded = reopened.get_experiment(experiment.id)
    assert reloaded == updated
    assert reopened.get_experiment_artifact(experiment.id) == artifact
    assert reopened.list_optimization_runs() == (finished,)

    triage_item = TriageItem(title="Brand new story", description="As a user, I want to log in so that I can see my account.", item_type="user_story")
    optimized_result = reopened.triage_item(triage_item, artifact_ref=experiment_triager_artifact_ref(experiment.id))
    baseline_result = reopened.triage_item(triage_item)
    assert optimized_result.artifact_ref == experiment_triager_artifact_ref(experiment.id)
    assert optimized_result.rubric_version_id == 1
    assert optimized_result.dimensions[0].score == 9
    assert optimized_result.dimensions[0].feedback == "Optimized Clarity feedback for Brand new story"
    assert baseline_result.artifact_ref == BASELINE_TRIAGER_ARTIFACT
    assert baseline_result.dimensions[0].score == 5
    assert reopened.get_triage_result(optimized_result.id) == optimized_result
    reopened.close()

    reopened_again = _service(tmp_path, optimizer=fake_optimizer, artifact_triager_factory=artifact_factory)
    reproduced = reopened_again.triage_item(triage_item, artifact_ref=f"experiment:0{experiment.id}")
    assert reproduced.artifact_ref == experiment_triager_artifact_ref(experiment.id)
    assert reproduced.dimensions == optimized_result.dimensions
    assert reproduced.format_adherence == optimized_result.format_adherence
    assert reopened_again.get_experiment_artifact(experiment.id).dimensions["Clarity"].demos == artifact.dimensions["Clarity"].demos
    reopened_again.close()


def test_optimization_failure_persists_readable_run_error_and_leaves_experiment_without_artifact(tmp_path: Path) -> None:
    optimizer = _FakeOptimizer(error=RuntimeError("optimizer backend unavailable"))
    service = _service(tmp_path, optimizer=optimizer)
    experiment = _prepare_experiment(service, item_count=9)

    run = service.start_optimization(experiment.id)
    finished = service.wait_for_optimization_run(run.id, timeout=5)

    assert finished.status == RunStatus.FAILED
    assert finished.error is not None
    assert "optimizer backend unavailable" in finished.error
    assert finished.result is None
    unchanged = service.get_experiment(experiment.id)
    assert unchanged.metrics == {}
    assert unchanged.triager_program is None
    assert unchanged.triager_artifact is None
    with pytest.raises(TriagerArtifactNotFoundError, match="no optimized Triager artifact"):
        service.triage_item(
            TriageItem(title="Title", description="Body", item_type="issue"),
            artifact_ref=experiment_triager_artifact_ref(experiment.id),
        )
    with pytest.raises(TriagerArtifactNotFoundError, match="no optimized Triager artifact"):
        service.get_experiment_artifact(experiment.id)
    service.close()


def test_optimization_rejects_unknown_optimizer_missing_train_split_and_mismatched_artifact(tmp_path: Path) -> None:
    service = _service(tmp_path, optimizer=_FakeOptimizer())
    _prepare_experiment(service, item_count=9)

    with pytest.raises(OptimizationValidationError, match="Unknown Optimizer"):
        service._resolve_optimizer({"optimizer": "not-a-builtin"})
    assert service._resolve_optimizer({}).name == DEFAULT_OPTIMIZER
    assert service._resolve_optimizer({"optimizer": "bootstrap"}).name == "bootstrap_few_shot"
    assert service._resolve_optimizer({"optimizer": "fake"}).name == "fake"

    empty_train = service.create_experiment(
        config=None,
        name="empty-train",
        selection=SelectionConfig(tolerance=100.0, exclude_format_failures=False),
        split=SplitConfig(train_ratio=0.0, validation_ratio=0.5, test_ratio=0.5),
        seed=3,
        optimizer_settings={"optimizer": "fake"},
    )
    with pytest.raises(OptimizationValidationError, match="no train Training Examples"):
        service.start_optimization(empty_train.id)
    assert service.list_optimization_runs(experiment_id=empty_train.id) == ()

    def wrong_rubric_artifact(request: OptimizationRequest) -> TriagerArtifact:
        artifact = _make_artifact(request)
        return TriagerArtifact(
            rubric_version_id=999,
            optimizer=artifact.optimizer,
            dimensions=artifact.dimensions,
            format_predictor=artifact.format_predictor,
        )

    (tmp_path / "bad").mkdir()
    bad_service = _service(tmp_path / "bad", optimizer=_FakeOptimizer(artifact_builder=wrong_rubric_artifact))
    bad_experiment = _prepare_experiment(bad_service, item_count=9)
    bad_run = bad_service.start_optimization(bad_experiment.id)
    failed = bad_service.wait_for_optimization_run(bad_run.id, timeout=5)
    assert failed.status == RunStatus.FAILED
    assert failed.error is not None and "expected 1" in failed.error
    bad_service.close()

    # Unknown optimizer configured on an Experiment is rejected before a Run is persisted.
    unknown = service.create_experiment(
        name="unknown",
        selection=SelectionConfig(tolerance=100.0, exclude_format_failures=False),
        split=SplitConfig(),
        seed=2,
        optimizer_settings={"optimizer": "not-a-builtin"},
    )
    with pytest.raises(OptimizationValidationError, match="Unknown Optimizer"):
        service.start_optimization(unknown.id)
    assert service.list_optimization_runs(experiment_id=unknown.id) == ()
    service.close()


def test_triage_rejects_mismatched_optimized_artifact_rubric_version_and_unknown_reference(tmp_path: Path) -> None:
    service = _service(
        tmp_path,
        optimizer=_FakeOptimizer(),
        artifact_triager_factory=lambda artifact: _PredictionMapTriager({}, artifact),
    )
    experiment = _prepare_experiment(service, item_count=9)
    run = service.start_optimization(experiment.id)
    assert service.wait_for_optimization_run(run.id, timeout=5).status == RunStatus.COMPLETED

    new_rubric = service.create_rubric_version((dimension("Clarity"), dimension("Scope"), dimension("Risk")))
    service.activate_rubric_version(new_rubric.id)
    item = TriageItem(title="Title", description="Body", item_type="issue")
    assert [option.ref for option in service.list_triager_artifacts()] == [BASELINE_TRIAGER_ARTIFACT]
    with pytest.raises(TriagerArtifactMismatchError, match="trained for Rubric Version 1"):
        service.triage_item(item, artifact_ref=experiment_triager_artifact_ref(experiment.id))
    with pytest.raises(TriagerArtifactValidationError, match="Unknown Triager artifact"):
        service.triage_item(item, artifact_ref="missing-artifact")
    with pytest.raises(TriagerArtifactValidationError, match="must not be empty"):
        service.triage_item(item, artifact_ref="   ")
    service.close()


def test_artifact_json_round_trip_and_reload_reproduces_triage_behavior(monkeypatch: pytest.MonkeyPatch) -> None:
    rubric_version = service_rubric_version()
    artifact = TriagerArtifact(
        rubric_version_id=rubric_version.id,
        optimizer="gepa",
        dimensions={
            "Clarity": PredictorState(
                instructions="Reloaded Clarity instructions",
                demos=(
                    {
                        "title": "Demo item",
                        "description": "Demo body",
                        "item_type": "issue",
                        "score": 8,
                        "feedback": "Demo feedback.",
                    },
                ),
            ),
            "Scope": PredictorState(instructions="Reloaded Scope instructions"),
        },
        format_predictor=PredictorState(instructions="Reloaded Format instructions"),
        metadata={"trained_at": _CREATED_AT.isoformat()},
    )
    encoded = json.dumps(artifact.to_dict(), sort_keys=True)
    decoded = TriagerArtifact.from_json(encoded)
    assert decoded == artifact
    assert decoded.to_dict() == artifact.to_dict()

    constructed: list[object] = []

    class _CapturingPredictor:
        def __init__(self, signature: object) -> None:
            self.signature = signature
            self.demos: list[object] = []
            constructed.append(self)

        def __call__(self, **kwargs: object) -> object:
            instructions = getattr(self.signature, "instructions", "")
            output_fields = getattr(getattr(self.signature, "output_fields", None), "keys", lambda: [])()
            if "passes_format" in list(output_fields):
                return SimpleNamespace(passes_format=kwargs["item_type"] == "user_story")
            if "Clarity" in instructions:
                return SimpleNamespace(score=9, feedback="Reloaded clarity feedback.")
            return SimpleNamespace(score=7, feedback="Reloaded scope feedback.")

    monkeypatch.setattr(dspy, "Predict", _CapturingPredictor)
    item = TriageItem(title="Add login", description="As a user, I want login so that I can see my account.", item_type="user_story")

    before = ArtifactTriager(artifact).evaluate(item, rubric_version)
    after = decoded.build_triager().evaluate(item, rubric_version)
    assert after == before
    assert after.dimensions == (
        TriageDimensionResult(name="Clarity", score=9, feedback="Reloaded clarity feedback."),
        TriageDimensionResult(name="Scope", score=7, feedback="Reloaded scope feedback."),
    )
    assert after.format_adherence is True
    instructions = [getattr(predictor.signature, "instructions", "") for predictor in constructed]  # type: ignore[attr-defined]
    assert any("Reloaded Clarity instructions" in text for text in instructions)
    assert any("Reloaded Scope instructions" in text for text in instructions)
    assert any("Reloaded Format instructions" in text for text in instructions)
    clarity_predictor = next(
        predictor
        for predictor in constructed
        if "Reloaded Clarity instructions" in getattr(predictor.signature, "instructions", "")  # type: ignore[attr-defined]
    )
    clarity_demos = clarity_predictor.demos  # type: ignore[attr-defined]
    assert len(clarity_demos) == 1
    assert clarity_demos[0]["title"] == "Demo item"  # type: ignore[index]
    assert clarity_demos[0]["score"] == 8  # type: ignore[index]


def service_rubric_version() -> RubricVersion:
    return RubricVersion(
        id=1,
        version_number=1,
        dimensions=(dimension("Clarity"), dimension("Scope")),
        is_active=True,
        created_at=_CREATED_AT,
    )


def test_builtin_gepa_and_bootstrap_optimizers_compile_and_serialize_predictors(monkeypatch: pytest.MonkeyPatch) -> None:
    rubric = service_rubric_version()
    example = TrainingExample(
        item=_unused_item(1, item_type="user_story"),
        grading=_unused_grading(1, format_adherence=True),
    )
    progress: list[tuple[int, int]] = []
    request = OptimizationRequest(
        rubric_version=rubric,
        train_examples=(example,),
        validation_examples=(),
        test_examples=(),
        optimizer_settings={"max_metric_calls": 4},
        seed=1,
        on_progress=lambda completed, total: progress.append((completed, total)),
    )
    monkeypatch.setattr(dspy, "context", lambda **kwargs: nullcontext())
    sentinel_lm = object()

    class _FakePredictor:
        def __init__(self, signature: object) -> None:
            self.signature = signature
            self.demos: list[object] = []

    monkeypatch.setattr(dspy, "Predict", _FakePredictor)
    gepa_instances: list[object] = []

    class _FakeGEPA:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            gepa_instances.append(self)

        def compile(self, predictor: object, *, trainset: list[object]) -> object:
            predictor.signature = predictor.signature.with_instructions(f"{predictor.signature.instructions} (evolved)")
            predictor.demos.append(trainset[0])
            return predictor

    monkeypatch.setattr(dspy, "GEPA", _FakeGEPA)
    gepa_result = GEPAOptimizer(lm_factory=lambda: sentinel_lm).optimize(request)  # type: ignore[return-value,arg-type]
    assert gepa_result.artifact.optimizer == "gepa"
    assert all(state.instructions.endswith("(evolved)") for state in gepa_result.artifact.dimensions.values())
    assert all(len(state.demos) == 1 for state in gepa_result.artifact.dimensions.values())
    assert gepa_result.artifact.format_predictor.instructions.endswith("(evolved)")
    assert len(gepa_result.artifact.format_predictor.demos) == 1
    assert len(gepa_instances) == 3
    assert progress == [(1, 3), (2, 3), (3, 3)]
    assert gepa_instances[0].kwargs["reflection_lm"] is sentinel_lm  # type: ignore[attr-defined]
    assert gepa_instances[0].kwargs["max_metric_calls"] == 4  # type: ignore[attr-defined]
    metric = gepa_instances[0].kwargs["metric"]  # type: ignore[attr-defined]
    score_feedback = metric(SimpleNamespace(score=8), SimpleNamespace(score=6, feedback="ok"))
    assert score_feedback.score == pytest.approx(1.0 - 2.0 / 9.0)
    assert "target score 8" in score_feedback.feedback

    bootstrap_instances: list[object] = []

    class _FakeBootstrap:
        def __init__(self, **kwargs: object) -> None:
            self.kwargs = kwargs
            bootstrap_instances.append(self)

        def compile(self, predictor: object, *, trainset: list[object]) -> object:
            predictor.demos.extend(trainset[:1])
            return predictor

    monkeypatch.setattr(dspy, "BootstrapFewShot", _FakeBootstrap)
    bootstrap_request = OptimizationRequest(
        rubric_version=rubric,
        train_examples=(example,),
        validation_examples=(),
        test_examples=(),
        optimizer_settings={"max_bootstrapped_demos": 2},
        seed=1,
    )
    bootstrap_result = BootstrapFewShotOptimizer(lm_factory=lambda: sentinel_lm).optimize(bootstrap_request)  # type: ignore[return-value,arg-type]
    assert bootstrap_result.artifact.optimizer == "bootstrap_few_shot"
    assert all(len(state.demos) == 1 for state in bootstrap_result.artifact.dimensions.values())
    assert len(bootstrap_result.artifact.format_predictor.demos) == 1
    assert bootstrap_instances[0].kwargs["max_bootstrapped_demos"] == 2  # type: ignore[attr-defined]


def test_builtin_optimizers_are_gepa_default_and_bootstrap_few_shot_baseline() -> None:
    gepa = resolve_builtin_optimizer("gepa")
    bootstrap = resolve_builtin_optimizer("bootstrap")
    assert isinstance(gepa, GEPAOptimizer)
    assert gepa.name == DEFAULT_OPTIMIZER == "gepa"
    assert isinstance(bootstrap, BootstrapFewShotOptimizer)
    assert bootstrap.name == "bootstrap_few_shot"
    with pytest.raises(OptimizationValidationError, match="Unknown Optimizer"):
        resolve_builtin_optimizer("missing")
    rubric = service_rubric_version()
    request = OptimizationRequest(
        rubric_version=rubric,
        train_examples=(
            TrainingExample(
                item=_unused_item(1),
                grading=_unused_grading(1),
            ),
        ),
        validation_examples=(),
        test_examples=(),
        optimizer_settings={},
        seed=1,
    )
    with pytest.raises(LLMConfigError, match="LLM_TRIAGER_MODEL is not set"):
        GEPAOptimizer().optimize(request)
    with pytest.raises(LLMConfigError, match="LLM_TRIAGER_MODEL is not set"):
        BootstrapFewShotOptimizer().optimize(request)
    assert rank_correlation([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0)
    assert rank_correlation([1, 2, 3], [3, 2, 1]) == pytest.approx(-1.0)
    assert rank_correlation([1], [1]) is None
    assert rank_correlation([1, 1, 1], [1, 2, 3]) is None


def _unused_item(item_id: int, *, item_type: str = "issue") -> ProjectBoardItem:
    return ProjectBoardItem(
        id=item_id,
        item_type=item_type,
        title="Unused",
        description="Unused description.",
        provenance=Provenance.SYNTHETIC,
        provenance_metadata={},
        rubric_version_id=1,
        target_quality_profile=None,
        generation_run_id=1,
        created_at=_CREATED_AT,
    )


def _unused_grading(item_id: int, *, format_adherence: bool | None = None) -> GradingResult:
    return GradingResult(
        id=item_id,
        item_id=item_id,
        rubric_version_id=1,
        grading_run_id=1,
        dimensions=(
            GradingDimensionResult(name="Clarity", score=7, feedback="Clarity."),
            GradingDimensionResult(name="Scope", score=7, feedback="Scope."),
        ),
        format_adherence=format_adherence,
        created_at=_CREATED_AT,
    )
