"""FastAPI application serving the project-planner browser frontend.

The API is a thin presentation layer over :mod:`project_planner.service`: it serializes the
service's dataclasses to JSON, streams review progress as Server-Sent Events, and serves the
static frontend from ``static/``. The application binds to localhost by default and has no
authentication, so it should not be exposed to untrusted networks.
"""

from __future__ import annotations

import logging
import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr

from project_planner.assembly import ReviewAssembly
from project_planner.config import Settings, get_settings
from project_planner.github import ProjectInfo, ProjectItem
from project_planner.llm import describe_llm
from project_planner.refinement import ConversationMessage
from project_planner.service import BacklogService, ItemReview, ReviewReport
from project_planner.training import TrainingAssembly, TrainingService
from project_planner.web.conventions import (
    EXPECTED_BACKEND_ERRORS,
    call_backend,
    cross_origin_guard,
    install_error_handlers,
    sse_event,
    sse_response,
)
from project_planner.web.serialization import (
    error_payload,
    serialize_item,
    serialize_project,
    serialize_refinement,
    serialize_report_summary,
    serialize_review,
)
from project_planner.web.training_app import create_training_app

__all__ = [
    "STATIC_DIR",
    "RefineItemRequest",
    "ReviewItemRequest",
    "create_app",
]

STATIC_DIR = Path(__file__).resolve().parent / "static"

_LOGGER = logging.getLogger(__name__)
ServiceFactory = Callable[[], BacklogService]
_EventQueue = queue.Queue[tuple[str, dict[str, object]] | None]
_reject_cross_origin = cross_origin_guard()


class ReviewItemRequest(BaseModel):
    """A board item supplied by the browser for a single-item review."""

    id: str = ""
    item_type: str = "UNKNOWN"
    title: str = ""
    body: str = ""
    url: str = ""
    status: str | None = None
    number: int | None = None
    repository: str | None = None

    def to_project_item(self) -> ProjectItem:
        return ProjectItem(
            id=self.id,
            item_type=self.item_type,
            title=self.title,
            body=self.body,
            url=self.url,
            status=self.status,
            number=self.number,
            repository=self.repository,
        )


class RefineMessagePayload(BaseModel):
    """One conversation turn supplied by the browser."""

    role: Literal["user", "assistant"]
    content: str


class RefineItemRequest(ReviewItemRequest):
    """A board item plus the refinement conversation so far."""

    messages: list[RefineMessagePayload] = Field(default_factory=list)

    def to_messages(self) -> list[ConversationMessage]:
        return [ConversationMessage(role=message.role, content=message.content) for message in self.messages]


def _is_set(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value().strip())


def _validate_refine_messages(messages: Sequence[ConversationMessage]) -> None:
    if any(not message.content.strip() for message in messages):
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "invalid_conversation", "message": "Send a non-empty reviewer message to refine an item.", "hint": ""}},
        )
    if messages and messages[-1].role != "user":
        raise HTTPException(
            status_code=400,
            detail={"error": {"code": "invalid_conversation", "message": "The conversation must end with a reviewer message.", "hint": ""}},
        )


def _register_refinement_route(app: FastAPI, factory: ServiceFactory) -> None:
    @app.post("/api/items/refine", dependencies=[Depends(_reject_cross_origin)])
    def refine_item(payload: RefineItemRequest) -> dict[str, object]:
        messages = payload.to_messages()
        _validate_refine_messages(messages)

        def run() -> dict[str, object]:
            service = factory()
            return serialize_refinement(service.refine_item(payload.to_project_item(), messages))

        return call_backend(run, logger=_LOGGER)


class _ClientDisconnected(Exception):
    """Raised inside review callbacks when the browser has closed the event stream."""


def _run_review(service_factory: ServiceFactory, events: _EventQueue, cancelled: threading.Event) -> None:
    """Worker body for a streamed review: push events onto ``events`` until the stream ends."""

    def emit(event: str, data: dict[str, object]) -> None:
        if cancelled.is_set():
            raise _ClientDisconnected
        events.put((event, data))

    try:
        service = service_factory()

        def on_start(project: ProjectInfo, items: tuple[ProjectItem, ...]) -> None:
            emit(
                "start",
                {
                    "project": serialize_project(project),
                    "columns": list(service.columns),
                    "items": [serialize_item(item) for item in items],
                    "total": len(items),
                },
            )

        def on_progress(review: ItemReview) -> None:
            emit("review", serialize_review(review))

        report: ReviewReport = service.review_backlog(on_start=on_start, progress=on_progress)
        emit("done", serialize_report_summary(report))
    except _ClientDisconnected:
        pass
    except Exception as exc:
        if not isinstance(exc, EXPECTED_BACKEND_ERRORS):
            _LOGGER.exception("Unexpected error while streaming reviews")
        _, body = error_payload(exc)
        events.put(("failed", body))
    finally:
        events.put(None)


def _review_event_stream(service_factory: ServiceFactory) -> Iterator[str]:
    """Run a full backlog review in a worker thread and yield its progress as SSE frames.

    Events: ``start`` (project, columns, items, total), ``review`` (one :class:`ItemReview`),
    ``done`` (counts) and ``failed`` (an error payload). ``failed`` is used instead of
    ``error`` because ``EventSource`` reserves ``error`` for connection failures.
    """
    events: _EventQueue = queue.Queue()
    cancelled = threading.Event()
    worker = threading.Thread(
        target=_run_review,
        args=(service_factory, events, cancelled),
        name="project-planner-review",
        daemon=True,
    )
    worker.start()
    try:
        while True:
            item = events.get()
            if item is None:
                break
            event, data = item
            yield sse_event(event, data)
    finally:
        cancelled.set()


def create_app(
    settings: Settings | None = None,
    *,
    service_factory: ServiceFactory | None = None,
    training_service_factory: Callable[[], TrainingService] | None = None,
) -> FastAPI:
    """Build the FastAPI application.

    ``settings`` defaults to the process settings, and ``service_factory`` defaults to a
    factory that builds a :class:`BacklogService` from those settings. Tests inject a fake
    service factory through the keyword argument. The synthetic training vertical is mounted
    under ``/training`` with its own static page and service factory.
    """
    resolved_settings = settings or get_settings()
    factory: ServiceFactory = service_factory or ReviewAssembly(resolved_settings, eager=False).service

    app = FastAPI(
        title="project-planner",
        description="Browser dashboard for reviewing GitHub Projects (v2) backlog items.",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )

    install_error_handlers(app)

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/config")
    def read_config() -> dict[str, object]:
        return {
            "board": {"owner": resolved_settings.github_project_owner, "number": resolved_settings.github_project_number},
            "repo": resolved_settings.github_repo,
            "llm": describe_llm(resolved_settings),
            "tokens": {
                "project": _is_set(resolved_settings.github_project_token),
                "repo": _is_set(resolved_settings.github_repo_token),
            },
        }

    @app.get("/api/board")
    def read_board() -> dict[str, object]:
        def load() -> dict[str, object]:
            service = factory()
            project = service.get_project()
            items = service.list_backlog_items()
            return {
                "project": serialize_project(project),
                "columns": list(service.columns),
                "items": [serialize_item(item) for item in items],
            }

        return call_backend(load, logger=_LOGGER)

    @app.post("/api/items/review", dependencies=[Depends(_reject_cross_origin)])
    def review_item(payload: ReviewItemRequest) -> dict[str, object]:
        def run() -> dict[str, object]:
            service = factory()
            return serialize_review(service.review_item(payload.to_project_item()))

        return call_backend(run, logger=_LOGGER)

    _register_refinement_route(app, factory)

    @app.get("/api/reviews/stream", dependencies=[Depends(_reject_cross_origin)])
    def stream_reviews() -> StreamingResponse:
        return sse_response(_review_event_stream(factory))

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    training_factory = training_service_factory or TrainingAssembly(resolved_settings).service
    app.mount("/training", create_training_app(resolved_settings, service_factory=training_factory))
    return app
