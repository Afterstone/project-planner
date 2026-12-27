"""FastAPI sub-app for the synthetic training vertical.

The sub-app is mounted under its own route namespace (``/training`` in the main app) and
serves its own static page and JSON API. It shares only the reusable HTTP conventions with
the review/refine dashboard and has no shared frontend state.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from project_planner.config import Settings, get_settings
from project_planner.training import (
    BASELINE_TRIAGER_ARTIFACT,
    ExperimentNotFoundError,
    ExperimentValidationError,
    GenerationValidationError,
    GradingValidationError,
    NoActiveRubricVersionError,
    OptimizationValidationError,
    Provenance,
    QualityBand,
    RubricValidationError,
    RubricVersionNotFoundError,
    Run,
    RunNotFoundError,
    RunStatus,
    SelectionRunNotFoundError,
    SelectionValidationError,
    TrainingAssembly,
    TrainingService,
    TriagerArtifactMismatchError,
    TriagerArtifactNotFoundError,
    TriagerArtifactValidationError,
    TriageResultNotFoundError,
    TriageValidationError,
    experiment_triager_artifact_ref,
)
from project_planner.web.conventions import (
    COMMON_ERROR_RULES,
    HTTP_BAD_REQUEST,
    HTTP_NOT_FOUND,
    ErrorRule,
    call_backend,
    cross_origin_guard,
    install_error_handlers,
    sse_event,
    sse_response,
)
from project_planner.web.serialization import error_body, error_payload
from project_planner.web.training_serialization import (
    CreateRubricVersionRequest,
    ExperimentRequest,
    SamplingConfigRequest,
    SelectionConfigRequest,
    TriageItemRequest,
    serialize_artifact_metadata,
    serialize_experiment,
    serialize_grading_result,
    serialize_project_board_item,
    serialize_rubric_version,
    serialize_run,
    serialize_selection_run,
    serialize_training_example,
    serialize_triage_result,
    serialize_triager_artifact_option,
)

__all__ = [
    "GRADING_ERROR_RULES",
    "TRAINING_CROSS_ORIGIN_MESSAGE",
    "TRAINING_ERROR_RULES",
    "TRAINING_STATIC_DIR",
    "create_training_app",
]

TRAINING_STATIC_DIR = Path(__file__).resolve().parent / "training_static"
TRAINING_CROSS_ORIGIN_MESSAGE = "Training actions must be started from the project-planner training page."
TRAINING_FALLBACK_ERROR_CODE = "training_failed"
HTTP_CONFLICT = 409
_LOGGER = logging.getLogger(__name__)
ServiceFactory = Callable[[], TrainingService]
_reject_cross_origin = cross_origin_guard(TRAINING_CROSS_ORIGIN_MESSAGE)

TRAINING_ERROR_RULES: tuple[ErrorRule, ...] = (
    ErrorRule(
        (RubricVersionNotFoundError,),
        HTTP_NOT_FOUND,
        "rubric_version_not_found",
        "Refresh the Rubric Versions and try again.",
    ),
    ErrorRule(
        (TriageResultNotFoundError,),
        HTTP_NOT_FOUND,
        "triage_result_not_found",
        "Refresh the Triage history and try again.",
    ),
    ErrorRule(
        (RunNotFoundError,),
        HTTP_NOT_FOUND,
        "run_not_found",
        "Refresh the generation Runs and try again.",
    ),
    ErrorRule(
        (NoActiveRubricVersionError,),
        HTTP_CONFLICT,
        "no_active_rubric",
        "Derive or activate a Rubric Version on the Rubric view, then run Triage again.",
    ),
    ErrorRule(
        (RubricValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_rubric",
        "A Rubric Version needs at least one named dimension with a descriptor and ten anchors (scores 1-10).",
    ),
    ErrorRule(
        (TriagerArtifactValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_triager_artifact",
        "Select the baseline Triager or an optimized Triager artifact listed in the Triage workbench.",
    ),
    ErrorRule(
        (TriagerArtifactMismatchError,),
        HTTP_BAD_REQUEST,
        "triager_artifact_mismatch",
        "Select an optimized Triager artifact trained for the active Rubric Version, or run optimization again.",
    ),
    ErrorRule(
        (TriageValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_triage",
        "Provide a title, description, and Item Type for the item being triaged.",
    ),
    ErrorRule(
        (GenerationValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_sampling",
        "Provide a positive count, an Item Type mix, at least one topic, and Quality Profiles matching the active Rubric Version dimensions.",
    ),
    ErrorRule(
        (GradingValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_grading",
        "Select a valid Item Type, Rubric Version, quality band, and target-grade disagreement filter.",
    ),
    ErrorRule(
        (SelectionRunNotFoundError,),
        HTTP_NOT_FOUND,
        "selection_run_not_found",
        "Refresh the selection runs and try again.",
    ),
    ErrorRule(
        (ExperimentNotFoundError,),
        HTTP_NOT_FOUND,
        "experiment_not_found",
        "Refresh the Experiments and try again.",
    ),
    ErrorRule(
        (SelectionValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_selection",
        "Provide a non-negative tolerance, positive caps, a whole-number seed, valid Item Types and quality bands, and a known Selection Strategy.",
    ),
    ErrorRule(
        (ExperimentValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_experiment",
        "Provide valid selection criteria, split ratios summing to 1, a seed, and optimizer settings.",
    ),
    ErrorRule(
        (OptimizationValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_optimization",
        "Provide a supported optimizer, valid optimizer settings, and a train split from one Rubric Version.",
    ),
    ErrorRule(
        (TriagerArtifactNotFoundError,),
        HTTP_NOT_FOUND,
        "triager_artifact_not_found",
        "Run optimization for an Experiment on the Dataset view, then select its artifact in Triage.",
    ),
    *COMMON_ERROR_RULES,
)


GRADING_ERROR_RULES: tuple[ErrorRule, ...] = (
    ErrorRule((RunNotFoundError,), HTTP_NOT_FOUND, "run_not_found", "Refresh the grading Runs and try again."),
    ErrorRule(
        (NoActiveRubricVersionError,),
        HTTP_CONFLICT,
        "no_active_rubric",
        "Derive or activate a Rubric Version on the Rubric view, then start a grading Run.",
    ),
    *(rule for rule in TRAINING_ERROR_RULES if rule.error_types not in {(RunNotFoundError,), (NoActiveRubricVersionError,)}),
)


def _call_training_backend[T](
    operation: Callable[[], T],
    *,
    error_mapping: tuple[ErrorRule, ...] = TRAINING_ERROR_RULES,
) -> T:
    return call_backend(
        operation,
        error_mapping=error_mapping,
        logger=_LOGGER,
        fallback_code=TRAINING_FALLBACK_ERROR_CODE,
    )


def _register_rubric_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/rubric", summary="Get Rubric Versions")
    def read_rubric() -> dict[str, object]:
        """Return the active **Rubric Version** and version history."""

        def load() -> dict[str, object]:
            service = factory()
            active = service.get_active_rubric_version()
            versions = service.list_rubric_versions()
            return {
                "active_version": None if active is None else serialize_rubric_version(active),
                "versions": [serialize_rubric_version(version) for version in versions],
            }

        return _call_training_backend(load)

    @app.post("/api/rubric/derive", dependencies=[Depends(_reject_cross_origin)], summary="Derive Rubric Version")
    def derive_rubric() -> dict[str, object]:
        """Derive a new active **Rubric Version** from the current judge rules."""

        def run() -> dict[str, object]:
            service = factory()
            return {"rubric_version": serialize_rubric_version(service.derive_rubric())}

        return _call_training_backend(run)

    @app.post("/api/rubric/versions", status_code=201, dependencies=[Depends(_reject_cross_origin)], summary="Create Rubric Version")
    def create_rubric_version(payload: CreateRubricVersionRequest) -> dict[str, object]:
        """Save edited dimensions as a new immutable **Rubric Version**."""

        def run() -> dict[str, object]:
            service = factory()
            dimensions = [dimension.to_dimension() for dimension in payload.dimensions]
            return {"rubric_version": serialize_rubric_version(service.create_rubric_version(dimensions))}

        return _call_training_backend(run)

    @app.post("/api/rubric/versions/{version_id}/activate", dependencies=[Depends(_reject_cross_origin)], summary="Activate Rubric Version")
    def activate_rubric_version(version_id: int) -> dict[str, object]:
        """Make one **Rubric Version** active."""

        def run() -> dict[str, object]:
            service = factory()
            return {"rubric_version": serialize_rubric_version(service.activate_rubric_version(version_id))}

        return _call_training_backend(run)


def _register_triage_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/triage", summary="List Triage results")
    def read_triage() -> dict[str, object]:
        """Return persisted **Triage** history."""

        def load() -> dict[str, object]:
            service = factory()
            results = service.list_triage_results()
            return {"results": [serialize_triage_result(result) for result in results]}

        return _call_training_backend(load)

    @app.get("/api/triage/artifacts", summary="List Triager artifacts")
    def read_triage_artifacts() -> dict[str, object]:
        """Return the baseline **Triager** program and optimized **Experiment** artifacts."""

        def load() -> dict[str, object]:
            service = factory()
            options = service.list_triager_artifacts()
            return {"artifacts": [serialize_triager_artifact_option(option) for option in options]}

        return _call_training_backend(load)

    @app.post("/api/triage", dependencies=[Depends(_reject_cross_origin)], summary="Run Triage")
    def run_triage(payload: TriageItemRequest) -> dict[str, object]:
        """Evaluate a **Project Board Item** against the active **Rubric Version**."""

        def run() -> dict[str, object]:
            service = factory()
            item = payload.to_item()
            if payload.artifact_ref.strip() == BASELINE_TRIAGER_ARTIFACT:
                triage_result = service.triage_item(item)
            else:
                triage_result = service.triage_item(item, artifact_ref=payload.artifact_ref)
            return {"triage_result": serialize_triage_result(triage_result)}

        return _call_training_backend(run)

    @app.get("/api/triage/{triage_id}", summary="Get Triage result")
    def read_triage_result(triage_id: int) -> dict[str, object]:
        """Return one persisted **Triage** result."""

        def load() -> dict[str, object]:
            service = factory()
            return {"triage_result": serialize_triage_result(service.get_triage_result(triage_id))}

        return _call_training_backend(load)


def _run_event_stream(
    snapshots: Iterator[Run],
    *,
    failed_code: str,
    failure_message: str,
    error_mapping: tuple[ErrorRule, ...] = TRAINING_ERROR_RULES,
) -> Iterator[str]:
    last: Run | None = None
    try:
        for snapshot in snapshots:
            last = snapshot
            yield sse_event("progress", {"run": serialize_run(snapshot)})
    except Exception as exc:
        _, body = error_payload(
            exc,
            error_mapping=error_mapping,
            fallback_code=TRAINING_FALLBACK_ERROR_CODE,
        )
        yield sse_event("failed", {"run": None, "error": body["error"]})
        return
    if last is None:
        return
    if last.status == RunStatus.COMPLETED:
        yield sse_event("done", {"run": serialize_run(last)})
    elif last.status == RunStatus.FAILED:
        error = error_body(failed_code, last.error or failure_message)
        yield sse_event("failed", {"run": serialize_run(last), "error": error["error"]})


def _register_generation_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/generation", summary="Read generation Runs and items")
    def read_generation() -> dict[str, object]:
        """Return persisted generation **Runs** and **Synthetic Project Board Items**."""

        def load() -> dict[str, object]:
            service = factory()
            runs = service.list_generation_runs()
            items = service.list_project_board_items(provenance=Provenance.SYNTHETIC)
            return {
                "runs": [serialize_run(run) for run in runs],
                "items": [serialize_project_board_item(item) for item in items],
            }

        return _call_training_backend(load)

    @app.post("/api/generation/runs", status_code=201, dependencies=[Depends(_reject_cross_origin)], summary="Start generation Run")
    def start_generation(payload: SamplingConfigRequest) -> dict[str, object]:
        """Persist and start a background generation **Run** for the configured sampling."""

        def run() -> dict[str, object]:
            service = factory()
            generation_run = service.start_generation(payload.to_config())
            return {"run": serialize_run(generation_run)}

        return _call_training_backend(run)

    @app.get("/api/generation/runs/{run_id}", summary="Get generation Run")
    def read_generation_run(run_id: int) -> dict[str, object]:
        """Return one persisted generation **Run** and its **Synthetic Project Board Items**."""

        def load() -> dict[str, object]:
            service = factory()
            generation_run = service.get_generation_run(run_id)
            items = service.list_project_board_items(run_id=run_id, provenance=Provenance.SYNTHETIC)
            return {
                "run": serialize_run(generation_run),
                "items": [serialize_project_board_item(item) for item in items],
            }

        return _call_training_backend(load)

    @app.get(
        "/api/generation/runs/{run_id}/stream",
        dependencies=[Depends(_reject_cross_origin)],
        summary="Stream generation Run progress",
    )
    def stream_generation_run(run_id: int) -> StreamingResponse:
        """Stream generation **Run** progress over Server-Sent Events."""

        def prepare() -> Iterator[Run]:
            service = factory()
            return service.stream_generation_run(run_id)

        snapshots = _call_training_backend(prepare)
        return sse_response(_run_event_stream(snapshots, failed_code="generation_failed", failure_message="Generation Run failed."))


def _register_grading_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/grading", summary="Read grading Runs and ungraded items")
    def read_grading() -> dict[str, object]:
        """Return persisted grading **Runs** and ungraded synthetic **Project Board Items**."""

        def load() -> dict[str, object]:
            service = factory()
            runs = service.list_grading_runs()
            ungraded = service.list_ungraded_synthetic_items()
            return {
                "runs": [serialize_run(run) for run in runs],
                "ungraded_items": [serialize_project_board_item(item) for item in ungraded],
            }

        return _call_training_backend(load, error_mapping=GRADING_ERROR_RULES)

    @app.post("/api/grading/runs", status_code=201, dependencies=[Depends(_reject_cross_origin)], summary="Start grading Run")
    def start_grading() -> dict[str, object]:
        """Persist and start a background grading **Run** over ungraded synthetic items."""

        def run() -> dict[str, object]:
            service = factory()
            return {"run": serialize_run(service.start_grading())}

        return _call_training_backend(run, error_mapping=GRADING_ERROR_RULES)

    @app.get("/api/grading/runs/{run_id}", summary="Get grading Run")
    def read_grading_run(run_id: int) -> dict[str, object]:
        """Return one persisted grading **Run** and its **Grading** results."""

        def load() -> dict[str, object]:
            service = factory()
            grading_run = service.get_grading_run(run_id)
            results = service.list_grading_results(run_id=run_id)
            return {
                "run": serialize_run(grading_run),
                "results": [serialize_grading_result(result) for result in results],
            }

        return _call_training_backend(load, error_mapping=GRADING_ERROR_RULES)

    @app.get(
        "/api/grading/runs/{run_id}/stream",
        dependencies=[Depends(_reject_cross_origin)],
        summary="Stream grading Run progress",
    )
    def stream_grading_run(run_id: int) -> StreamingResponse:
        """Stream grading **Run** progress over Server-Sent Events."""

        def prepare() -> Iterator[Run]:
            service = factory()
            return service.stream_grading_run(run_id)

        snapshots = _call_training_backend(prepare, error_mapping=GRADING_ERROR_RULES)
        return sse_response(
            _run_event_stream(
                snapshots,
                failed_code="grading_failed",
                failure_message="Grading Run failed.",
                error_mapping=GRADING_ERROR_RULES,
            )
        )


def _register_dataset_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/dataset", summary="Browse Dataset")
    def read_dataset(
        item_type: str | None = None,
        rubric_version_id: int | None = None,
        quality_band: QualityBand | None = None,
        disagreement: bool | None = None,
    ) -> dict[str, object]:
        """Return graded synthetic **Training Examples** from the shared **Dataset**."""

        def load() -> dict[str, object]:
            service = factory()
            examples = service.list_dataset(
                item_type=item_type,
                rubric_version_id=rubric_version_id,
                quality_band=quality_band,
                disagreement=disagreement,
            )
            return {"examples": [serialize_training_example(example) for example in examples]}

        return _call_training_backend(load, error_mapping=GRADING_ERROR_RULES)


def _register_selection_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/selection-runs", summary="List selection runs")
    def read_selection_runs() -> dict[str, object]:
        """Return persisted **Selection Strategy** runs."""

        def load() -> dict[str, object]:
            service = factory()
            runs = service.list_selection_runs()
            return {"selection_runs": [serialize_selection_run(run) for run in runs]}

        return _call_training_backend(load)

    @app.post("/api/selection-runs", status_code=201, dependencies=[Depends(_reject_cross_origin)], summary="Run selection")
    def run_selection(payload: SelectionConfigRequest) -> dict[str, object]:
        """Run the **Selection Strategy** over the shared **Dataset** and persist it."""

        def run() -> dict[str, object]:
            service = factory()
            return {"selection_run": serialize_selection_run(service.run_selection(payload.to_config()))}

        return _call_training_backend(run)

    @app.get("/api/selection-runs/{selection_run_id}", summary="Get selection run")
    def read_selection_run(selection_run_id: int) -> dict[str, object]:
        """Return one persisted selection run."""

        def load() -> dict[str, object]:
            service = factory()
            return {"selection_run": serialize_selection_run(service.get_selection_run(selection_run_id))}

        return _call_training_backend(load)

    @app.get("/api/selection-runs/{selection_run_id}/examples", summary="Get selection run Training Examples")
    def read_selection_run_examples(selection_run_id: int) -> dict[str, object]:
        """Return the selected **Training Examples** for one persisted selection run."""

        def load() -> dict[str, object]:
            service = factory()
            examples = service.list_selection_run_examples(selection_run_id)
            return {"examples": [serialize_training_example(example) for example in examples]}

        return _call_training_backend(load)


def _register_experiment_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/experiments", summary="List Experiments")
    def read_experiments() -> dict[str, object]:
        """Return persisted **Experiments** with resolved split membership."""

        def load() -> dict[str, object]:
            service = factory()
            experiments = service.list_experiments()
            return {"experiments": [serialize_experiment(experiment) for experiment in experiments]}

        return _call_training_backend(load)

    @app.post("/api/experiments", status_code=201, dependencies=[Depends(_reject_cross_origin)], summary="Create Experiment")
    def create_experiment(payload: ExperimentRequest) -> dict[str, object]:
        """Select from the **Dataset**, resolve a split, and persist an immutable **Experiment**."""

        def run() -> dict[str, object]:
            service = factory()
            return {"experiment": serialize_experiment(service.create_experiment(payload.to_config()))}

        return _call_training_backend(run)

    @app.get("/api/experiments/{experiment_id}", summary="Get Experiment")
    def read_experiment(experiment_id: int) -> dict[str, object]:
        """Return one persisted **Experiment**."""

        def load() -> dict[str, object]:
            service = factory()
            return {"experiment": serialize_experiment(service.get_experiment(experiment_id))}

        return _call_training_backend(load)

    @app.get("/api/experiments/{experiment_id}/examples", summary="Get Experiment Training Examples")
    def read_experiment_examples(experiment_id: int) -> dict[str, object]:
        """Return the selected **Training Examples** resolved into one **Experiment**."""

        def load() -> dict[str, object]:
            service = factory()
            experiment = service.get_experiment(experiment_id)
            examples = service.list_experiment_examples(experiment_id)
            split_by_id = {
                **{item_id: "train" for item_id in experiment.train_item_ids},
                **{item_id: "validation" for item_id in experiment.validation_item_ids},
                **{item_id: "test" for item_id in experiment.test_item_ids},
            }
            return {"examples": [serialize_training_example(example, split=split_by_id.get(example.item_id)) for example in examples]}

        return _call_training_backend(load)


def _register_experiment_artifact_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/experiments/{experiment_id}/artifact", summary="Get Experiment Triager artifact")
    def read_experiment_artifact(experiment_id: int) -> dict[str, object]:
        """Return the serialized optimized **Triager** artifact metadata and program."""

        def load() -> dict[str, object]:
            service = factory()
            artifact = service.get_experiment_artifact(experiment_id)
            return {
                "artifact": serialize_artifact_metadata(artifact, ref=experiment_triager_artifact_ref(experiment_id)),
                "program": artifact.to_dict(),
            }

        return _call_training_backend(load)


def _register_optimization_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/optimization-runs", summary="List optimization Runs")
    def read_optimization_runs(experiment_id: int | None = None) -> dict[str, object]:
        """Return persisted optimization **Runs**, optionally for one **Experiment**."""

        def load() -> dict[str, object]:
            service = factory()
            runs = service.list_optimization_runs(experiment_id=experiment_id)
            return {"runs": [serialize_run(run) for run in runs]}

        return _call_training_backend(load)

    @app.post(
        "/api/experiments/{experiment_id}/optimization-runs",
        status_code=201,
        dependencies=[Depends(_reject_cross_origin)],
        summary="Start optimization Run",
    )
    def start_optimization(experiment_id: int) -> dict[str, object]:
        """Persist and start a background optimization **Run** for an **Experiment**."""

        def run() -> dict[str, object]:
            service = factory()
            return {"run": serialize_run(service.start_optimization(experiment_id))}

        return _call_training_backend(run)

    @app.get("/api/optimization-runs/{run_id}", summary="Get optimization Run")
    def read_optimization_run(run_id: int) -> dict[str, object]:
        """Return one persisted optimization **Run** with metrics and artifact metadata."""

        def load() -> dict[str, object]:
            service = factory()
            return {"run": serialize_run(service.get_optimization_run(run_id))}

        return _call_training_backend(load)

    @app.get(
        "/api/optimization-runs/{run_id}/stream",
        dependencies=[Depends(_reject_cross_origin)],
        summary="Stream optimization Run progress",
    )
    def stream_optimization_run(run_id: int) -> StreamingResponse:
        """Stream optimization **Run** progress over Server-Sent Events."""

        def prepare() -> Iterator[Run]:
            service = factory()
            return service.stream_optimization_run(run_id)

        snapshots = _call_training_backend(prepare)
        return sse_response(
            _run_event_stream(
                snapshots,
                failed_code="optimization_failed",
                failure_message="Optimization Run failed.",
            )
        )


def create_training_app(settings: Settings | None = None, *, service_factory: ServiceFactory | None = None) -> FastAPI:
    """Build the training vertical's FastAPI sub-app.

    Tests inject a fake service factory through the keyword argument; otherwise the service
    is created lazily from application settings through :class:`TrainingAssembly`.
    """
    resolved_settings = settings or get_settings()
    factory: ServiceFactory = service_factory or TrainingAssembly(resolved_settings).service

    app = FastAPI(
        title="project-planner training",
        description="Synthetic Project Board Item training vertical.",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    install_error_handlers(app)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(TRAINING_STATIC_DIR / "index.html")

    _register_rubric_routes(app, factory)
    _register_triage_routes(app, factory)
    _register_generation_routes(app, factory)
    _register_grading_routes(app, factory)
    _register_dataset_routes(app, factory)
    _register_selection_routes(app, factory)
    _register_experiment_routes(app, factory)
    _register_experiment_artifact_routes(app, factory)
    _register_optimization_routes(app, factory)
    app.mount("/static", StaticFiles(directory=TRAINING_STATIC_DIR), name="static")
    return app
