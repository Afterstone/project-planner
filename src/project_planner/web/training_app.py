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
from pydantic import BaseModel

from project_planner.config import Settings, get_settings
from project_planner.judge_rules import JudgeRulesError
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    RubricDimension,
    RubricValidationError,
    RubricVersion,
    RubricVersionNotFoundError,
    TrainingAssembly,
    TrainingService,
)
from project_planner.web.conventions import (
    ErrorRule,
    call_backend,
    cross_origin_guard,
    install_error_handlers,
)

__all__ = ["TRAINING_CROSS_ORIGIN_MESSAGE", "TRAINING_ERROR_RULES", "TRAINING_STATIC_DIR", "create_training_app", "serialize_rubric_version"]

TRAINING_STATIC_DIR = Path(__file__).resolve().parent / "training_static"
TRAINING_CROSS_ORIGIN_MESSAGE = "Training actions must be started from the project-planner training page."
TRAINING_FALLBACK_ERROR_CODE = "training_failed"
_LOGGER = logging.getLogger(__name__)
ServiceFactory = Callable[[], TrainingService]
_reject_cross_origin = cross_origin_guard(TRAINING_CROSS_ORIGIN_MESSAGE)

_HTTP_BAD_GATEWAY = 502
_HTTP_SERVICE_UNAVAILABLE = 503
_HTTP_BAD_REQUEST = 400
_HTTP_NOT_FOUND = 404

TRAINING_ERROR_RULES: tuple[ErrorRule, ...] = (
    ErrorRule(
        (RubricVersionNotFoundError,),
        _HTTP_NOT_FOUND,
        "rubric_version_not_found",
        "Refresh the Rubric Versions and try again.",
    ),
    ErrorRule(
        (RubricValidationError,),
        _HTTP_BAD_REQUEST,
        "invalid_rubric",
        "A Rubric Version needs at least one named dimension with a descriptor and ten anchors (scores 1-10).",
    ),
    ErrorRule((JudgeRulesError,), _HTTP_SERVICE_UNAVAILABLE, "rules_error"),
    ErrorRule((LLMConfigError,), _HTTP_SERVICE_UNAVAILABLE, "llm_config"),
    ErrorRule((LLMResponseError,), _HTTP_BAD_GATEWAY, "llm_error"),
)


def serialize_rubric_version(version: RubricVersion) -> dict[str, object]:
    """Serialize a **Rubric Version** for the training web API."""
    return {
        "id": version.id,
        "version_number": version.version_number,
        "is_active": version.is_active,
        "created_at": version.created_at.isoformat(),
        "dimensions": [
            {
                "name": dimension.name,
                "descriptor": dimension.descriptor,
                "anchors": list(dimension.anchors),
            }
            for dimension in version.dimensions
        ],
    }


class RubricDimensionPayload(BaseModel):
    """One edited quality dimension submitted from the Rubric view."""

    name: str
    descriptor: str
    anchors: list[str]

    def to_dimension(self) -> RubricDimension:
        return RubricDimension(name=self.name, descriptor=self.descriptor, anchors=tuple(self.anchors))


class CreateRubricVersionRequest(BaseModel):
    """Payload for saving edited dimensions as a new immutable version."""

    dimensions: list[RubricDimensionPayload]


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

        return call_backend(load, error_mapping=TRAINING_ERROR_RULES, logger=_LOGGER, fallback_code=TRAINING_FALLBACK_ERROR_CODE)

    @app.post("/api/rubric/derive", dependencies=[Depends(_reject_cross_origin)], summary="Derive Rubric Version")
    def derive_rubric() -> dict[str, object]:
        """Derive a new active **Rubric Version** from the current judge rules."""

        def run() -> dict[str, object]:
            service = factory()
            return {"rubric_version": serialize_rubric_version(service.derive_rubric())}

        return call_backend(run, error_mapping=TRAINING_ERROR_RULES, logger=_LOGGER, fallback_code=TRAINING_FALLBACK_ERROR_CODE)

    @app.post("/api/rubric/versions", status_code=201, dependencies=[Depends(_reject_cross_origin)], summary="Create Rubric Version")
    def create_rubric_version(payload: CreateRubricVersionRequest) -> dict[str, object]:
        """Save edited dimensions as a new immutable **Rubric Version**."""

        def run() -> dict[str, object]:
            service = factory()
            dimensions = [dimension.to_dimension() for dimension in payload.dimensions]
            return {"rubric_version": serialize_rubric_version(service.create_rubric_version(dimensions))}

        return call_backend(run, error_mapping=TRAINING_ERROR_RULES, logger=_LOGGER, fallback_code=TRAINING_FALLBACK_ERROR_CODE)

    @app.post("/api/rubric/versions/{version_id}/activate", dependencies=[Depends(_reject_cross_origin)], summary="Activate Rubric Version")
    def activate_rubric_version(version_id: int) -> dict[str, object]:
        """Make one **Rubric Version** active."""

        def run() -> dict[str, object]:
            service = factory()
            return {"rubric_version": serialize_rubric_version(service.activate_rubric_version(version_id))}

        return call_backend(run, error_mapping=TRAINING_ERROR_RULES, logger=_LOGGER, fallback_code=TRAINING_FALLBACK_ERROR_CODE)

    app.mount("/static", StaticFiles(directory=TRAINING_STATIC_DIR), name="static")
    return app
