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
    GenerationValidationError,
    NoActiveRubricVersionError,
    RubricValidationError,
    RubricVersionNotFoundError,
    RunNotFoundError,
    RunStatus,
    TrainingAssembly,
    TrainingService,
    TriageResultNotFoundError,
    TriageValidationError,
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
from project_planner.web.serialization import error_payload, expected_error_types
from project_planner.web.training_serialization import (
    CreateRubricVersionRequest,
    StartGenerationRunRequest,
    TriageItemRequest,
    serialize_generated_item,
    serialize_item_types,
    serialize_rubric_version,
    serialize_run,
    serialize_triage_result,
)

__all__ = ["TRAINING_CROSS_ORIGIN_MESSAGE", "TRAINING_ERROR_RULES", "TRAINING_STATIC_DIR", "create_training_app"]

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
        (RunNotFoundError,),
        HTTP_NOT_FOUND,
        "run_not_found",
        "Refresh the Runs and try again.",
    ),
    ErrorRule(
        (TriageResultNotFoundError,),
        HTTP_NOT_FOUND,
        "triage_result_not_found",
        "Refresh the Triage history and try again.",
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
        (GenerationValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_generation",
        "Choose at least one Item Type with a positive mix, at least one topic, a valid score range, and an active Rubric Version.",
    ),
    ErrorRule(
        (TriageValidationError,),
        HTTP_BAD_REQUEST,
        "invalid_triage",
        "Provide a title, description, and Item Type for the item being triaged.",
    ),
    *COMMON_ERROR_RULES,
)


def _call_training_backend[T](operation: Callable[[], T]) -> T:
    return call_backend(
        operation,
        error_mapping=TRAINING_ERROR_RULES,
        logger=_LOGGER,
        fallback_code=TRAINING_FALLBACK_ERROR_CODE,
    )


def _run_event_stream(service: TrainingService, run_id: int) -> Iterator[str]:
    """Yield persisted **Run** snapshots as SSE progress, done, or failed events."""
    try:
        for run in service.iter_run_events(run_id):
            if run.status is RunStatus.COMPLETED:
                event = "done"
            elif run.status is RunStatus.FAILED:
                event = "failed"
            else:
                event = "progress"
            yield sse_event(event, serialize_run(run))
    except Exception as exc:
        if not isinstance(exc, expected_error_types(TRAINING_ERROR_RULES)):
            _LOGGER.exception("Unexpected error while streaming Run %s progress", run_id)
        _, body = error_payload(exc, error_mapping=TRAINING_ERROR_RULES, fallback_code=TRAINING_FALLBACK_ERROR_CODE)
        yield sse_event("stream_failed", body)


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

    @app.post("/api/triage", dependencies=[Depends(_reject_cross_origin)], summary="Run Triage")
    def run_triage(payload: TriageItemRequest) -> dict[str, object]:
        """Evaluate a **Project Board Item** against the active **Rubric Version**."""

        def run() -> dict[str, object]:
            service = factory()
            return {"triage_result": serialize_triage_result(service.triage_item(payload.to_item()))}

        return _call_training_backend(run)

    @app.get("/api/triage/{triage_id}", summary="Get Triage result")
    def read_triage_result(triage_id: int) -> dict[str, object]:
        """Return one persisted **Triage** result."""

        def load() -> dict[str, object]:
            service = factory()
            return {"triage_result": serialize_triage_result(service.get_triage_result(triage_id))}

        return _call_training_backend(load)


def _register_generation_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/generation/runs", summary="List generation Runs")
    def list_generation_runs() -> dict[str, object]:
        """Return persisted generation **Runs**, newest first."""

        def load() -> dict[str, object]:
            service = factory()
            return {"runs": [serialize_run(run) for run in service.list_runs()]}

        return _call_training_backend(load)

    @app.get("/api/generation/runs/{run_id}", summary="Get generation Run")
    def read_generation_run(run_id: int) -> dict[str, object]:
        """Return one persisted generation **Run**."""

        def load() -> dict[str, object]:
            service = factory()
            return {"run": serialize_run(service.get_run(run_id))}

        return _call_training_backend(load)

    @app.post("/api/generation/runs", status_code=201, dependencies=[Depends(_reject_cross_origin)], summary="Start generation Run")
    def start_generation_run(payload: StartGenerationRunRequest) -> dict[str, object]:
        """Configure sampling, persist a generation **Run**, and start it in the background."""

        def run() -> dict[str, object]:
            service = factory()
            return {"run": serialize_run(service.start_generation_run(payload.to_config()))}

        return _call_training_backend(run)

    @app.get("/api/generation/runs/{run_id}/events", dependencies=[Depends(_reject_cross_origin)], summary="Stream generation Run progress")
    def stream_generation_run(run_id: int) -> StreamingResponse:
        """Stream persisted **Run** progress as Server-Sent Events."""

        def load_service() -> TrainingService:
            service = factory()
            service.get_run(run_id)
            return service

        service = _call_training_backend(load_service)
        return sse_response(_run_event_stream(service, run_id))


def _register_generation_item_routes(app: FastAPI, factory: ServiceFactory) -> None:
    @app.get("/api/generation/item-types", summary="List Item Types")
    def list_item_types() -> dict[str, object]:
        """Return every **Item Type** with its display label."""
        return {"item_types": serialize_item_types()}

    @app.get("/api/generation/items", summary="List generated items")
    def list_generated_items(run_id: int | None = None) -> dict[str, object]:
        """List generated **Synthetic Project Board Items**, optionally for one **Run**."""

        def load() -> dict[str, object]:
            service = factory()
            return {"items": [serialize_generated_item(item) for item in service.list_generated_items(run_id=run_id)]}

        return _call_training_backend(load)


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
    _register_generation_item_routes(app, factory)
    app.mount("/static", StaticFiles(directory=TRAINING_STATIC_DIR), name="static")
    return app
