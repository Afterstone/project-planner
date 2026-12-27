"""Tests for HTTP conventions reusable by another web route namespace."""

from __future__ import annotations

import json
import logging

import pytest
from fastapi import Depends, FastAPI, HTTPException
from fastapi.testclient import TestClient

from project_planner.llm import LLMConfigError
from project_planner.web.conventions import (
    call_backend,
    cross_origin_guard,
    install_error_handlers,
    sse_event,
    sse_response,
)
from project_planner.web.serialization import ErrorRule


class _RubricVersionNotFoundError(Exception):
    """A domain error owned by a hypothetical new route namespace."""


_NEW_NAMESPACE_ERROR_MAPPING = (
    ErrorRule(
        (_RubricVersionNotFoundError,),
        status_code=404,
        code="rubric_version_not_found",
        message="The requested Rubric Version does not exist.",
        hint="Open a Rubric Version from the training page.",
    ),
)


def _test_app() -> FastAPI:
    app = FastAPI()
    install_error_handlers(app)

    @app.post("/actions", dependencies=[Depends(cross_origin_guard())])
    def action() -> dict[str, bool]:
        return {"ok": True}

    @app.get("/failure")
    def failure() -> dict[str, bool]:
        return call_backend(lambda: _raise(LLMConfigError("LLM_TRIAGER_MODEL is not set.")))

    @app.get("/unexpected")
    def unexpected() -> dict[str, bool]:
        return call_backend(lambda: _raise(RuntimeError("provider down")))

    @app.get("/namespace-mapped")
    def namespace_mapped() -> dict[str, bool]:
        return call_backend(
            lambda: _raise(_RubricVersionNotFoundError("internal id 42")),
            error_mapping=_NEW_NAMESPACE_ERROR_MAPPING,
        )

    @app.get("/namespace-unexpected")
    def namespace_unexpected() -> dict[str, bool]:
        return call_backend(
            lambda: _raise(RuntimeError("artifact store offline")),
            error_mapping=_NEW_NAMESPACE_ERROR_MAPPING,
        )

    @app.get("/events")
    def events() -> object:
        return sse_response(iter([sse_event("progress", {"step": 1}), sse_event("done", {"ok": True})]))

    return app


def _raise(error: Exception) -> dict[str, bool]:
    raise error


def test_cross_origin_guard_allows_same_origin_and_rejects_cross_site_requests() -> None:
    client = TestClient(_test_app())

    same_origin = client.post("/actions", headers={"Sec-Fetch-Site": "same-origin"})
    direct_navigation = client.post("/actions", headers={"Sec-Fetch-Site": "none"})
    direct = client.post("/actions")
    cross_site = client.post("/actions", headers={"Sec-Fetch-Site": "cross-site"})

    assert same_origin.status_code == 200
    assert direct_navigation.status_code == 200
    assert direct.status_code == 200
    assert cross_site.status_code == 403
    assert cross_site.json() == {
        "error": {
            "code": "cross_origin",
            "message": "Review actions must be started from the project-planner page.",
            "hint": "",
        }
    }


def test_call_backend_maps_known_and_unexpected_errors_to_readable_envelopes() -> None:
    client = TestClient(_test_app())

    known = client.get("/failure")
    unexpected = client.get("/unexpected")

    assert known.status_code == 503
    assert known.json() == {"error": {"code": "llm_config", "message": "LLM_TRIAGER_MODEL is not set.", "hint": ""}}
    assert unexpected.status_code == 502
    assert unexpected.json() == {"error": {"code": "review_failed", "message": "RuntimeError: provider down", "hint": ""}}


def test_new_namespace_maps_its_own_domain_error_through_extension_seam() -> None:
    response = TestClient(_test_app()).get("/namespace-mapped")

    assert response.status_code == 404
    assert response.json() == {
        "error": {
            "code": "rubric_version_not_found",
            "message": "The requested Rubric Version does not exist.",
            "hint": "Open a Rubric Version from the training page.",
        }
    }


def test_new_namespace_keeps_fallback_envelope_for_unhandled_error() -> None:
    response = TestClient(_test_app()).get("/namespace-unexpected")

    assert response.status_code == 502
    assert response.json() == {
        "error": {
            "code": "review_failed",
            "message": "RuntimeError: artifact store offline",
            "hint": "",
        }
    }


def test_new_namespace_mapped_errors_are_not_logged_as_unexpected(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.ERROR, logger="project_planner.web.conventions")

    client = TestClient(_test_app())
    mapped = client.get("/namespace-mapped")
    unexpected = client.get("/namespace-unexpected")

    assert mapped.status_code == 404
    assert unexpected.status_code == 502
    records = [record for record in caplog.records if record.name == "project_planner.web.conventions"]
    assert len(records) == 1
    assert records[0].getMessage() == "Unexpected backend error in the web API"
    assert records[0].exc_info is not None
    assert records[0].exc_info[0] is RuntimeError


def test_install_error_handlers_keeps_json_envelope_for_http_errors() -> None:
    app = _test_app()

    @app.get("/missing")
    def missing() -> None:
        raise HTTPException(status_code=404, detail="Not there")

    response = TestClient(app).get("/missing")

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "http_error", "message": "Not there", "hint": ""}}


def test_sse_helpers_frame_events_and_set_stream_headers() -> None:
    assert sse_event("progress", {"step": 1}) == 'event: progress\ndata: {"step": 1}\n\n'

    response = TestClient(_test_app()).get("/events")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"
    events: list[tuple[str, dict[str, object]]] = []
    for block in response.text.strip().split("\n\n"):
        lines = block.splitlines()
        name = lines[0].removeprefix("event:").strip()
        data = json.loads("\n".join(line.removeprefix("data:").strip() for line in lines[1:]))
        events.append((name, data))
    assert events == [("progress", {"step": 1}), ("done", {"ok": True})]


def test_cross_origin_guard_accepts_namespace_message() -> None:
    app = FastAPI()
    install_error_handlers(app)

    @app.post("/training-action", dependencies=[Depends(cross_origin_guard("Training actions must be started from the training page."))])
    def training_action() -> dict[str, bool]:
        return {"ok": True}

    response = TestClient(app).post("/training-action", headers={"Sec-Fetch-Site": "cross-site"})

    assert response.status_code == 403
    assert response.json() == {
        "error": {
            "code": "cross_origin",
            "message": "Training actions must be started from the training page.",
            "hint": "",
        }
    }


def test_call_backend_accepts_namespace_fallback_code() -> None:
    app = FastAPI()
    install_error_handlers(app)

    @app.get("/training-failure")
    def training_failure() -> dict[str, bool]:
        return call_backend(lambda: _raise(RuntimeError("provider down")), fallback_code="training_failed")

    response = TestClient(app).get("/training-failure")

    assert response.status_code == 502
    assert response.json() == {"error": {"code": "training_failed", "message": "RuntimeError: provider down", "hint": ""}}
