"""FastAPI application serving the project-planner browser frontend.

The API is a thin presentation layer over :mod:`project_planner.service`: it serializes the
service's dataclasses to JSON, streams review progress as Server-Sent Events, and serves the
static frontend from ``static/``. The application binds to localhost by default and has no
authentication, so it should not be exposed to untrusted networks.
"""

from __future__ import annotations

import json
import logging
import queue
import threading
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Literal, TypeVar

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, SecretStr
from starlette.exceptions import HTTPException as StarletteHTTPException

from project_planner.config import Settings, get_settings
from project_planner.github import GitHubError, ProjectInfo, ProjectItem, project_client_from_settings
from project_planner.judge_rules import JudgeRulesError, load_rule_set
from project_planner.llm import LLMConfigError, build_lm, describe_llm
from project_planner.llm_response import LLMResponseError
from project_planner.quality import ItemQualityJudge, QualityAssessment
from project_planner.refinement import ConversationMessage, ItemRefiner, RefinementError, RefinementResult
from project_planner.service import BacklogService, ItemReview, ReviewReport
from project_planner.web.serialization import (
    error_payload,
    serialize_item,
    serialize_project,
    serialize_refinement,
    serialize_report_summary,
    serialize_review,
)

__all__ = [
    "STATIC_DIR",
    "LazyQualityJudge",
    "LazyRefiner",
    "RefineItemRequest",
    "ReviewItemRequest",
    "create_app",
]

STATIC_DIR = Path(__file__).resolve().parent / "static"

_LOGGER = logging.getLogger(__name__)
_T = TypeVar("_T")
ServiceFactory = Callable[[], BacklogService]
_EventQueue = queue.Queue[tuple[str, dict[str, object]] | None]
_EXPECTED_ERRORS = (GitHubError, JudgeRulesError, LLMConfigError, LLMResponseError, RefinementError)
_SAME_ORIGIN_FETCH_SITES = frozenset({"same-origin", "none"})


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


class LazyQualityJudge:
    """Build the configured LLM judge on first use.

    Reading the board should not require LLM credentials, so the browser frontend builds the
    service with this judge and only constructs the DSPy LM when the first review runs.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._judge: ItemQualityJudge | None = None
        self._lock = threading.Lock()

    def _get_judge(self) -> ItemQualityJudge:
        judge = self._judge
        if judge is None:
            with self._lock:
                if self._judge is None:
                    rules = load_rule_set(self._settings.judge_rules_file)
                    self._judge = ItemQualityJudge(lm=build_lm(self._settings), rules=rules)
                judge = self._judge
        return judge

    def judge(self, *, title: str, description: str) -> QualityAssessment:
        return self._get_judge().judge(title=title, description=description)


class LazyRefiner:
    """Build the conversational refiner on first use, mirroring :class:`LazyQualityJudge`."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._refiner: ItemRefiner | None = None
        self._lock = threading.Lock()

    def _get_refiner(self) -> ItemRefiner:
        refiner = self._refiner
        if refiner is None:
            with self._lock:
                if self._refiner is None:
                    rules = load_rule_set(self._settings.judge_rules_file)
                    self._refiner = ItemRefiner(lm=build_lm(self._settings), rules=rules)
                refiner = self._refiner
        return refiner

    def refine(
        self,
        *,
        title: str,
        description: str,
        messages: Sequence[ConversationMessage],
    ) -> RefinementResult:
        return self._get_refiner().refine(title=title, description=description, messages=messages)


def _default_service_factory(settings: Settings) -> ServiceFactory:
    def build() -> BacklogService:
        return BacklogService(
            project_client_from_settings(settings),
            LazyQualityJudge(settings),
            owner=settings.github_project_owner,
            number=settings.github_project_number,
            refiner=LazyRefiner(settings),
        )

    return build


def _is_set(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value().strip())


def _call(operation: Callable[[], _T]) -> _T:
    """Run a backend call and translate failures into readable HTTP errors."""
    try:
        return operation()
    except Exception as exc:
        if not isinstance(exc, _EXPECTED_ERRORS):
            _LOGGER.exception("Unexpected backend error in the web API")
        status_code, body = error_payload(exc)
        raise HTTPException(status_code=status_code, detail=body) from exc


def _reject_cross_origin(request: Request) -> None:
    """Block cross-site browser requests to review endpoints.

    Browsers attach ``Sec-Fetch-Site`` to requests. Rejecting cross-site calls stops another
    website from triggering LLM reviews on a local server; non-browser clients (which do not
    send the header) are unaffected.
    """
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site is not None and fetch_site not in _SAME_ORIGIN_FETCH_SITES:
        raise HTTPException(
            status_code=403,
            detail={"error": {"code": "cross_origin", "message": "Review actions must be started from the project-planner page.", "hint": ""}},
        )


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


def _sse_event(event: str, data: dict[str, object]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _register_refinement_route(app: FastAPI, factory: ServiceFactory) -> None:
    @app.post("/api/items/refine", dependencies=[Depends(_reject_cross_origin)])
    def refine_item(payload: RefineItemRequest) -> dict[str, object]:
        messages = payload.to_messages()
        _validate_refine_messages(messages)

        def run() -> dict[str, object]:
            service = factory()
            return serialize_refinement(service.refine_item(payload.to_project_item(), messages))

        return _call(run)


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
        if not isinstance(exc, _EXPECTED_ERRORS):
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
            yield _sse_event(event, data)
    finally:
        cancelled.set()


def create_app(settings: Settings | None = None, *, service_factory: ServiceFactory | None = None) -> FastAPI:
    """Build the FastAPI application.

    ``settings`` defaults to the process settings, and ``service_factory`` defaults to a
    factory that builds a :class:`BacklogService` from those settings. Tests inject a fake
    service factory through the keyword argument.
    """
    resolved_settings = settings or get_settings()
    factory: ServiceFactory = service_factory or _default_service_factory(resolved_settings)

    app = FastAPI(
        title="project-planner",
        description="Browser dashboard for reviewing GitHub Projects (v2) backlog items.",
        version="0.1.0",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        content = detail if isinstance(detail, dict) and "error" in detail else {"error": {"code": "http_error", "message": str(detail), "hint": ""}}
        return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)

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

        return _call(load)

    @app.post("/api/items/review", dependencies=[Depends(_reject_cross_origin)])
    def review_item(payload: ReviewItemRequest) -> dict[str, object]:
        def run() -> dict[str, object]:
            service = factory()
            return serialize_review(service.review_item(payload.to_project_item()))

        return _call(run)

    _register_refinement_route(app, factory)

    @app.get("/api/reviews/stream", dependencies=[Depends(_reject_cross_origin)])
    def stream_reviews() -> StreamingResponse:
        return StreamingResponse(
            _review_event_stream(factory),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app
