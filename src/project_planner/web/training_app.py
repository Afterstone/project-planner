"""FastAPI sub-app for the synthetic training vertical.

The sub-app is mounted under its own route namespace (``/training`` in the main app) and
serves its own static page and JSON API. It shares only the reusable HTTP conventions with
the review/refine dashboard and has no shared frontend state.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from project_planner.config import Settings, get_settings
from project_planner.training import (
    NoActiveRubricVersionError,
    RubricValidationError,
    RubricVersionNotFoundError,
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
)
from project_planner.web.training_serialization import (
    CreateRubricVersionRequest,
    TriageItemRequest,
    serialize_rubric_version,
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
        """Return the active **Rubric Version** and persisted **Triage** history."""

        def load() -> dict[str, object]:
            service = factory()
            active = service.get_active_rubric_version()
            results = service.list_triage_results()
            return {
                "active_version": None if active is None else serialize_rubric_version(active),
                "results": [serialize_triage_result(result) for result in results],
            }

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
    app.mount("/static", StaticFiles(directory=TRAINING_STATIC_DIR), name="static")
    return app
