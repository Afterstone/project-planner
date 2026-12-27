"""Reusable HTTP conventions shared by project-planner web route namespaces.

The conventions cover cross-origin browser rejection, readable JSON error envelopes, and
Server-Sent Events framing. The existing dashboard and any new vertical sub-app can import
these helpers without sharing routes or frontend state.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Iterator, Sequence
from typing import TypeVar

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from project_planner.web.serialization import (
    COMMON_ERROR_RULES,
    DASHBOARD_ERROR_RULES,
    EXPECTED_BACKEND_ERRORS,
    HTTP_BAD_GATEWAY,
    HTTP_BAD_REQUEST,
    HTTP_NOT_FOUND,
    HTTP_SERVICE_UNAVAILABLE,
    ErrorRule,
    error_body,
    error_payload,
    expected_error_types,
)

__all__ = [
    "COMMON_ERROR_RULES",
    "DEFAULT_CROSS_ORIGIN_MESSAGE",
    "EXPECTED_BACKEND_ERRORS",
    "HTTP_BAD_GATEWAY",
    "HTTP_BAD_REQUEST",
    "HTTP_NOT_FOUND",
    "HTTP_SERVICE_UNAVAILABLE",
    "ErrorRule",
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


def cross_origin_guard(message: str = DEFAULT_CROSS_ORIGIN_MESSAGE) -> Callable[[Request], None]:
    """Return a FastAPI dependency that applies :func:`reject_cross_origin`."""

    def guard(request: Request) -> None:
        reject_cross_origin(request, message=message)

    return guard


def call_backend(
    operation: Callable[[], _T],
    *,
    error_mapping: Sequence[ErrorRule] = DASHBOARD_ERROR_RULES,
    logger: logging.Logger | None = None,
    fallback_code: str = "review_failed",
) -> _T:
    """Run a backend call and translate failures into readable HTTP error payloads.

    ``error_mapping`` and ``fallback_code`` are the extension seams for another route namespace:
    pass its own :class:`ErrorRule` sequence and fallback code to map its errors without
    touching the dashboard rules. Exception types covered by that mapping count as expected and
    are not logged with a traceback; any other error is logged and falls back to the namespace's
    fallback envelope code (the dashboard default is ``review_failed``).
    """
    expected_errors = expected_error_types(error_mapping)
    try:
        return operation()
    except Exception as exc:
        if not isinstance(exc, expected_errors):
            (logger or _LOGGER).exception("Unexpected backend error in the web API")
        status_code, body = error_payload(exc, error_mapping=error_mapping, fallback_code=fallback_code)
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
