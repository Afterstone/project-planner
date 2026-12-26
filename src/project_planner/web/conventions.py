"""Reusable HTTP conventions shared by project-planner web route namespaces.

The conventions cover cross-origin browser rejection, readable JSON error envelopes, and
Server-Sent Events framing. The existing dashboard and any new vertical sub-app can import
these helpers without sharing routes or frontend state.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator
from typing import TypeVar

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from project_planner.github import GitHubError
from project_planner.judge_rules import JudgeRulesError
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.refinement import RefinementError
from project_planner.web.serialization import error_body, error_payload

__all__ = [
    "DEFAULT_CROSS_ORIGIN_MESSAGE",
    "EXPECTED_BACKEND_ERRORS",
    "call_backend",
    "cross_origin_guard",
    "install_error_handlers",
    "reject_cross_origin",
    "sse_event",
    "sse_response",
]

_T = TypeVar("_T")
_LOGGER = logging.getLogger(__name__)
_SAME_ORIGIN_FETCH_SITES = frozenset({"same-origin", "none"})
EXPECTED_BACKEND_ERRORS: tuple[type[Exception], ...] = (
    GitHubError,
    JudgeRulesError,
    LLMConfigError,
    LLMResponseError,
    RefinementError,
)
DEFAULT_CROSS_ORIGIN_MESSAGE = "Review actions must be started from the project-planner page."


def reject_cross_origin(request: Request, *, message: str = DEFAULT_CROSS_ORIGIN_MESSAGE) -> None:
    """Reject cross-site browser requests to a route namespace.

    Browsers attach ``Sec-Fetch-Site`` to requests. Rejecting cross-site calls stops another
    website from triggering backend work (such as LLM reviews) on a local server; non-browser
    clients, which do not send the header, are unaffected.
    """
    fetch_site = request.headers.get("sec-fetch-site")
    if fetch_site is not None and fetch_site not in _SAME_ORIGIN_FETCH_SITES:
        raise HTTPException(
            status_code=403,
            detail=error_body("cross_origin", message),
        )


def cross_origin_guard(*, message: str = DEFAULT_CROSS_ORIGIN_MESSAGE) -> Callable[[Request], None]:
    """Return a FastAPI dependency that applies :func:`reject_cross_origin`."""

    def guard(request: Request) -> None:
        reject_cross_origin(request, message=message)

    return guard


def call_backend(
    operation: Callable[[], _T],
    *,
    expected_errors: tuple[type[Exception], ...] = EXPECTED_BACKEND_ERRORS,
    logger: logging.Logger | None = None,
    fallback_code: str = "review_failed",
) -> _T:
    """Run a backend call and translate failures into readable HTTP error payloads."""
    try:
        return operation()
    except Exception as exc:
        if not isinstance(exc, expected_errors):
            (logger or _LOGGER).exception("Unexpected backend error in the web API")
        status_code, body = error_payload(exc, fallback_code=fallback_code)
        raise HTTPException(status_code=status_code, detail=body) from exc


def install_error_handlers(app: FastAPI) -> None:
    """Install JSON error-envelope handlers on a FastAPI app or sub-app."""

    @app.exception_handler(StarletteHTTPException)
    async def _handle_http_exception(_request: Request, exc: StarletteHTTPException) -> JSONResponse:
        detail = exc.detail
        content = detail if isinstance(detail, dict) and "error" in detail else error_body("http_error", str(detail))
        return JSONResponse(status_code=exc.status_code, content=content, headers=exc.headers)


def sse_event(event: str, data: dict[str, object]) -> str:
    """Frame one Server-Sent Event."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def sse_response(stream: Iterator[str]) -> StreamingResponse:
    """Wrap an event iterator in a streaming response with SSE headers."""
    return StreamingResponse(
        stream,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
