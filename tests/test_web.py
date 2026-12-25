"""Tests for the FastAPI backend that powers the browser frontend."""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest
from fastapi.testclient import TestClient

import project_planner.web.app as web_app
from project_planner.config import Settings
from project_planner.github import (
    PROJECT_ACCESS_HINT,
    GitHubAccessError,
    GitHubAuthError,
    GitHubError,
    ProjectField,
    ProjectInfo,
    ProjectItem,
)
from project_planner.judge_rules import JudgeRuleSet, RuleFileError
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.quality import QualityAssessment
from project_planner.refinement import (
    ConversationMessage,
    RefinementError,
    RefinementResult,
    RefinementStatus,
)
from project_planner.service import ItemReview, ReviewReport
from project_planner.web import LazyQualityJudge, LazyRefiner, create_app


class _FakeService:
    def __init__(  # noqa: PLR0913 - test double mirrors the service collaborators and error switches
        self,
        project: ProjectInfo | None = None,
        items: tuple[ProjectItem, ...] = (),
        *,
        columns: tuple[str, ...] = ("Backlog", "Ready"),
        error: Exception | None = None,
        review_error: Exception | None = None,
        refine_error: Exception | None = None,
    ) -> None:
        self._project = project or _project()
        self._items = items
        self.columns = columns
        self._error = error
        self._review_error = review_error
        self._refine_error = refine_error
        self.review_calls: list[ProjectItem] = []
        self.refine_calls: list[tuple[ProjectItem, tuple[ConversationMessage, ...]]] = []

    def get_project(self) -> ProjectInfo:
        if self._error is not None:
            raise self._error
        return self._project

    def list_backlog_items(self) -> tuple[ProjectItem, ...]:
        if self._error is not None:
            raise self._error
        return self._items

    def review_item(self, item: ProjectItem) -> ItemReview:
        if self._review_error is not None:
            raise self._review_error
        self.review_calls.append(item)
        return ItemReview(item=item, assessment=_assessment(item))

    def refine_item(self, item: ProjectItem, messages: tuple[ConversationMessage, ...]) -> RefinementResult:
        if self._refine_error is not None:
            raise self._refine_error
        self.refine_calls.append((item, tuple(messages)))
        return RefinementResult(
            message="Q1 - Missing customer state: What should happen if the customer is not found?\nRecommended: Show a clear empty state.",
            status=RefinementStatus(
                is_ready=False,
                score=7,
                open_questions=("What should happen if the customer is not found?",),
                suggested_description="",
            ),
        )

    def review_backlog(
        self,
        *,
        progress: Callable[[ItemReview], None] | None = None,
        on_start: Callable[[ProjectInfo, tuple[ProjectItem, ...]], None] | None = None,
    ) -> ReviewReport:
        if self._error is not None:
            raise self._error
        project = self.get_project()
        items = self.list_backlog_items()
        if on_start is not None:
            on_start(project, items)
        reviews: list[ItemReview] = []
        for item in items:
            review = self.review_item(item)
            reviews.append(review)
            if progress is not None:
                progress(review)
        return ReviewReport(project=project, columns=self.columns, items=tuple(reviews))


class _FakeProjectClient:
    def __init__(self, project: ProjectInfo, items: tuple[ProjectItem, ...]) -> None:
        self._project = project
        self._items = items

    def get_project(self, owner: str, number: int) -> ProjectInfo:
        return self._project

    def get_project_items(
        self,
        owner: str,
        number: int,
        *,
        page_size: int = 100,
        status_field: str = "Status",
    ) -> tuple[ProjectItem, ...]:
        return self._items


def _project() -> ProjectInfo:
    return ProjectInfo(
        id="PVT_example",
        title="project-planner",
        url="https://github.com/users/Afterstone/projects/11",
        public=False,
        closed=False,
        owner_login="Afterstone",
        owner_type="User",
        item_count=4,
        fields=(ProjectField(name="Status", data_type="SINGLE_SELECT", options=("Backlog", "Ready", "Done")),),
    )


def _item(item_id: str, title: str, status: str | None, body: str = "Description") -> ProjectItem:
    return ProjectItem(
        id=item_id,
        item_type="ISSUE",
        title=title,
        body=body,
        url=f"https://github.com/Afterstone/project-planner/issues/{item_id}",
        status=status,
        number=int(item_id) if item_id.isdigit() else None,
        repository="Afterstone/project-planner",
    )


def _item_json(item: ProjectItem) -> dict[str, object]:
    return {
        "id": item.id,
        "item_type": item.item_type,
        "title": item.title,
        "body": item.body,
        "url": item.url,
        "status": item.status,
        "number": item.number,
        "repository": item.repository,
    }


def _assessment(item: ProjectItem) -> QualityAssessment:
    well_written = "good" in item.title
    return QualityAssessment(
        is_well_written=well_written,
        score=4 if well_written else 2,
        feedback="Clear and actionable." if well_written else "Needs acceptance criteria.",
        suggested_description="" if well_written else "Add acceptance criteria.",
    )


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "github_project_token": "ghp_example",
        "github_project_owner": "Afterstone",
        "github_project_number": 11,
        "github_repo": "Afterstone/project-planner",
        "llm_provider": "openrouter",
        "openrouter_api_key": "sk-or-super-secret",
        "openrouter_model": "anthropic/claude-sonnet-5.6",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _client(
    service: _FakeService | None = None,
    *,
    factory_error: Exception | None = None,
    settings: Settings | None = None,
) -> TestClient:
    def factory() -> _FakeService:
        if factory_error is not None:
            raise factory_error
        assert service is not None
        return service

    return TestClient(create_app(settings=settings or _settings(), service_factory=factory))


def _sse_events(body: str) -> list[tuple[str, dict[str, object]]]:
    events: list[tuple[str, dict[str, object]]] = []
    for block in body.strip().split("\n\n"):
        if not block.strip():
            continue
        name = "message"
        data: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                name = line.removeprefix("event:").strip()
            elif line.startswith("data:"):
                data.append(line.removeprefix("data:").strip())
        events.append((name, json.loads("\n".join(data))))
    return events


def _collect_stream_bounded(stream: Iterator[str], *, timeout: float = 2.0) -> list[str]:
    chunks: list[str] = []
    errors: list[Exception] = []
    done = threading.Event()

    def consume() -> None:
        try:
            chunks.extend(stream)
        except Exception as exc:
            errors.append(exc)
        finally:
            done.set()

    consumer = threading.Thread(target=consume, daemon=True)
    consumer.start()
    assert done.wait(timeout), f"review event stream did not finish within {timeout}s"
    consumer.join(timeout)
    if errors:
        raise errors[0]
    return chunks


def test_index_serves_frontend_page() -> None:
    response = _client(_FakeService()).get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "Project Planner" in response.text
    assert "refine-modal" in response.text
    assert "refine-tabs" in response.text
    assert 'data-tab="questions"' in response.text
    assert 'data-tab="proposal"' in response.text
    assert "/static/app.js" in response.text
    assert "/static/styles.css" in response.text


def test_static_assets_are_served() -> None:
    client = _client(_FakeService())

    script = client.get("/static/app.js")
    styles = client.get("/static/styles.css")

    assert script.status_code == 200
    assert "javascript" in script.headers["content-type"]
    assert "EventSource" in script.text
    assert styles.status_code == 200
    assert "text/css" in styles.headers["content-type"]


def test_config_reports_board_repo_llm_and_token_status_without_secrets() -> None:
    client = _client(_FakeService(), settings=_settings())

    response = client.get("/api/config")

    assert response.status_code == 200
    assert response.json() == {
        "board": {"owner": "Afterstone", "number": 11},
        "repo": "Afterstone/project-planner",
        "llm": "openrouter model=anthropic/claude-sonnet-5.6 api_key=set",
        "tokens": {"project": True, "repo": False},
    }
    assert "sk-or-super-secret" not in response.text
    assert "ghp_example" not in response.text


def test_board_returns_project_columns_and_items() -> None:
    items = (_item("1", "A good item", "Backlog"), _item("2", "A vague item", "Ready"))
    client = _client(_FakeService(items=items))

    response = client.get("/api/board")

    assert response.status_code == 200
    body = response.json()
    assert body["project"] == {
        "id": "PVT_example",
        "title": "project-planner",
        "url": "https://github.com/users/Afterstone/projects/11",
        "public": False,
        "closed": False,
        "owner_login": "Afterstone",
        "owner_type": "User",
        "item_count": 4,
        "fields": [{"name": "Status", "data_type": "SINGLE_SELECT", "options": ["Backlog", "Ready", "Done"]}],
    }
    assert body["columns"] == ["Backlog", "Ready"]
    assert body["items"] == [_item_json(item) for item in items]


@pytest.mark.parametrize(
    ("error", "status", "code", "hint"),
    [
        (GitHubAuthError("GITHUB_PROJECT_TOKEN is not set."), 503, "github_auth", ""),
        (GitHubAccessError("Resource not accessible by personal access token"), 502, "github_access", PROJECT_ACCESS_HINT),
        (GitHubError("GitHub API returned HTTP 500."), 502, "github_error", ""),
        (LLMConfigError("OPENROUTER_API_KEY is not set."), 503, "llm_config", ""),
    ],
)
def test_board_maps_backend_errors(error: Exception, status: int, code: str, hint: str) -> None:
    response = _client(_FakeService(error=error)).get("/api/board")

    assert response.status_code == status
    assert response.json() == {"error": {"code": code, "message": str(error), "hint": hint}}


def test_unknown_api_route_uses_json_error_shape() -> None:
    response = _client(_FakeService()).get("/api/nope")

    assert response.status_code == 404
    assert response.json() == {"error": {"code": "http_error", "message": "Not Found", "hint": ""}}


def test_review_item_endpoint_reviews_the_supplied_item() -> None:
    service = _FakeService()
    item = _item("7", "A good item", "Backlog", body="Clear description.")
    payload = {**_item_json(item), "ignored_extra": True}

    response = _client(service).post("/api/items/review", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "item": _item_json(item),
        "assessment": {
            "is_well_written": True,
            "score": 4,
            "feedback": "Clear and actionable.",
            "suggested_description": "",
        },
    }
    assert service.review_calls == [item]


@pytest.mark.parametrize(
    ("error", "status", "code", "message"),
    [
        (LLMConfigError("OPENROUTER_API_KEY is not set."), 503, "llm_config", "OPENROUTER_API_KEY is not set."),
        (RuleFileError("Invalid YAML in judge rules file."), 503, "rules_error", "Invalid YAML in judge rules file."),
        (LLMResponseError("The LLM returned an invalid score: 'great'."), 502, "llm_error", "The LLM returned an invalid score: 'great'."),
        (RuntimeError("provider down"), 502, "review_failed", "RuntimeError: provider down"),
    ],
)
def test_review_item_maps_review_errors(error: Exception, status: int, code: str, message: str) -> None:
    response = _client(_FakeService(review_error=error)).post("/api/items/review", json=_item_json(_item("1", "Item", "Backlog")))

    assert response.status_code == status
    assert response.json() == {"error": {"code": code, "message": message, "hint": ""}}


def test_review_endpoints_reject_cross_site_browser_requests() -> None:
    service = _FakeService(items=(_item("1", "Item", "Backlog"),))
    client = _client(service)
    cross_site = {"Sec-Fetch-Site": "cross-site"}

    post = client.post("/api/items/review", json=_item_json(_item("1", "Item", "Backlog")), headers=cross_site)
    refine = client.post(
        "/api/items/refine",
        json={**_item_json(_item("1", "Item", "Backlog")), "messages": [{"role": "user", "content": "Clarify"}]},
        headers=cross_site,
    )
    stream = client.get("/api/reviews/stream", headers=cross_site)

    assert post.status_code == 403
    assert post.json()["error"]["code"] == "cross_origin"
    assert refine.status_code == 403
    assert refine.json()["error"]["code"] == "cross_origin"
    assert stream.status_code == 403
    assert stream.json()["error"]["code"] == "cross_origin"
    assert service.review_calls == []
    assert service.refine_calls == []

    same_origin = client.get("/api/reviews/stream", headers={"Sec-Fetch-Site": "same-origin"})
    assert same_origin.status_code == 200
    assert [name for name, _ in _sse_events(same_origin.text)] == ["start", "review", "done"]


def test_refine_item_endpoint_continues_conversation_and_returns_status() -> None:
    service = _FakeService()
    item = _item("7", "A vague item", "Backlog", body="Search is slow.")
    messages = [
        {"role": "assistant", "content": "What is the goal?"},
        {"role": "user", "content": "Find customers by email quickly."},
    ]
    payload = {**_item_json(item), "messages": messages, "ignored_extra": True}

    response = _client(service).post("/api/items/refine", json=payload)

    assert response.status_code == 200
    assert response.json() == {
        "message": {
            "role": "assistant",
            "content": "Q1 - Missing customer state: What should happen if the customer is not found?\nRecommended: Show a clear empty state.",
        },
        "status": {
            "is_ready": False,
            "score": 7,
            "open_questions": ["What should happen if the customer is not found?"],
            "suggested_description": "",
        },
    }
    assert service.refine_calls == [
        (
            item,
            (
                ConversationMessage(role="assistant", content="What is the goal?"),
                ConversationMessage(role="user", content="Find customers by email quickly."),
            ),
        )
    ]


def test_refine_item_with_no_messages_starts_conversation() -> None:
    service = _FakeService()
    item = _item("7", "A vague item", "Backlog", body="Search is slow.")

    response = _client(service).post("/api/items/refine", json={**_item_json(item), "messages": []})

    assert response.status_code == 200
    assert response.json()["message"]["role"] == "assistant"
    assert service.refine_calls == [(item, ())]


@pytest.mark.parametrize(
    "messages",
    [
        [{"role": "user", "content": "   "}],
        [{"role": "assistant", "content": "Hello"}],
        [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Thanks"}],
    ],
)
def test_refine_item_rejects_invalid_conversation(messages: list[dict[str, str]]) -> None:
    service = _FakeService()

    response = _client(service).post(
        "/api/items/refine",
        json={**_item_json(_item("1", "Item", "Backlog")), "messages": messages},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_conversation"
    assert service.refine_calls == []


@pytest.mark.parametrize(
    ("error", "status", "code", "message"),
    [
        (LLMConfigError("OPENROUTER_API_KEY is not set."), 503, "llm_config", "OPENROUTER_API_KEY is not set."),
        (RuleFileError("Invalid YAML in judge rules file."), 503, "rules_error", "Invalid YAML in judge rules file."),
        (LLMResponseError("The LLM returned an invalid score: 'great'."), 502, "llm_error", "The LLM returned an invalid score: 'great'."),
        (
            RefinementError("Conversational refinement is not configured for this service."),
            502,
            "llm_error",
            "Conversational refinement is not configured for this service.",
        ),
        (RuntimeError("provider down"), 502, "review_failed", "RuntimeError: provider down"),
    ],
)
def test_refine_item_maps_errors(error: Exception, status: int, code: str, message: str) -> None:
    payload = {
        **_item_json(_item("1", "Item", "Backlog")),
        "messages": [{"role": "user", "content": "Clarify"}],
    }

    response = _client(_FakeService(refine_error=error)).post("/api/items/refine", json=payload)

    assert response.status_code == status
    assert response.json() == {"error": {"code": code, "message": message, "hint": ""}}


def test_review_event_stream_starts_configured_daemon_worker_and_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    items = (_item("1", "A good item", "Backlog"),)
    service = _FakeService(items=items)
    real_thread = threading.Thread
    captured: dict[str, object] = {}

    class _RecordingThread:
        def __init__(
            self,
            *,
            target: object,
            args: object,
            name: str | None = None,
            daemon: bool | None = None,
        ) -> None:
            captured.update({"target": target, "args": args, "name": name, "daemon": daemon})
            assert target is web_app._run_review
            assert isinstance(args, tuple)
            self._thread = real_thread(
                target=cast("Callable[..., object]", target),
                args=cast("tuple[object, ...]", args),
                name=name,
                daemon=daemon,
            )

        def start(self) -> None:
            self._thread.start()

    def factory() -> _FakeService:
        return service

    monkeypatch.setattr(web_app, "threading", SimpleNamespace(Thread=_RecordingThread, Event=threading.Event))

    chunks = _collect_stream_bounded(web_app._review_event_stream(factory))

    events = _sse_events("".join(chunks))
    assert [name for name, _ in events] == ["start", "review", "done"]
    assert captured["target"] is web_app._run_review
    assert captured["daemon"] is True
    assert captured["name"] == "project-planner-review"
    args = cast("tuple[object, ...]", captured["args"])
    assert len(args) == 3
    assert args[0] is factory
    assert isinstance(args[1], queue.Queue)
    assert isinstance(args[2], threading.Event)


def test_review_event_stream_reports_failed_worker_within_timeout() -> None:
    error = LLMConfigError("OPENROUTER_API_KEY is not set.")

    def factory() -> _FakeService:
        raise error

    chunks = _collect_stream_bounded(web_app._review_event_stream(factory))

    assert _sse_events("".join(chunks)) == [("failed", {"error": {"code": "llm_config", "message": str(error), "hint": ""}})]


def test_review_stream_emits_start_review_and_done_events() -> None:
    items = (_item("1", "A good item", "Backlog"), _item("2", "A vague item", "Ready"))
    client = _client(_FakeService(items=items))

    response = client.get("/api/reviews/stream")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"

    events = _sse_events(response.text)
    assert [name for name, _ in events] == ["start", "review", "review", "done"]

    start = events[0][1]
    assert start["total"] == 2
    assert start["columns"] == ["Backlog", "Ready"]
    assert start["project"]["title"] == "project-planner"
    assert start["items"] == [_item_json(item) for item in items]

    first_review = events[1][1]
    assert first_review["item"] == _item_json(items[0])
    assert first_review["assessment"] == {
        "is_well_written": True,
        "score": 4,
        "feedback": "Clear and actionable.",
        "suggested_description": "",
    }

    second_review = events[2][1]
    assert second_review["item"] == _item_json(items[1])
    assert second_review["assessment"] == {
        "is_well_written": False,
        "score": 2,
        "feedback": "Needs acceptance criteria.",
        "suggested_description": "Add acceptance criteria.",
    }

    assert events[3][1] == {
        "project": start["project"],
        "columns": ["Backlog", "Ready"],
        "total": 2,
        "well_written_count": 1,
        "needs_work_count": 1,
    }


def test_review_stream_with_no_items_emits_start_and_done() -> None:
    response = _client(_FakeService(items=())).get("/api/reviews/stream")

    events = _sse_events(response.text)

    assert [name for name, _ in events] == ["start", "done"]
    assert events[0][1]["total"] == 0
    assert events[0][1]["items"] == []
    assert events[1][1]["total"] == 0
    assert events[1][1]["well_written_count"] == 0
    assert events[1][1]["needs_work_count"] == 0


def test_review_stream_reports_factory_error_as_failed_event() -> None:
    error = LLMConfigError("OPENROUTER_API_KEY is not set.")

    response = _client(factory_error=error).get("/api/reviews/stream")

    assert response.status_code == 200
    assert _sse_events(response.text) == [("failed", {"error": {"code": "llm_config", "message": str(error), "hint": ""}})]


@pytest.mark.parametrize(
    ("error", "code", "hint"),
    [
        (GitHubAccessError("Resource not accessible by personal access token"), "github_access", PROJECT_ACCESS_HINT),
        (RuntimeError("provider down"), "review_failed", ""),
    ],
)
def test_review_stream_reports_review_errors_as_failed_event(error: Exception, code: str, hint: str) -> None:
    response = _client(_FakeService(error=error)).get("/api/reviews/stream")

    events = _sse_events(response.text)

    assert len(events) == 1
    name, data = events[0]
    assert name == "failed"
    assert data["error"]["code"] == code
    assert data["error"]["hint"] == hint


def test_lazy_judge_builds_lm_only_on_first_review(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[object] = []
    assessments = [
        QualityAssessment(is_well_written=True, score=5, feedback="Great.", suggested_description=""),
        QualityAssessment(is_well_written=False, score=2, feedback="Vague.", suggested_description="Clarify."),
    ]

    calls: list[dict[str, object]] = []

    class _FakeJudge:
        def __init__(self, *, lm: object, rules: object) -> None:
            self._lm = lm
            self._rules = rules

        def judge(self, *, title: str, description: str) -> QualityAssessment:
            calls.append({"title": title, "description": description})
            return assessments.pop(0)

    def _fake_build_lm(settings: object) -> object:
        lm = object()
        built.append(lm)
        return lm

    monkeypatch.setattr(web_app, "build_lm", _fake_build_lm)
    monkeypatch.setattr(web_app, "ItemQualityJudge", _FakeJudge)

    judge = LazyQualityJudge(_settings())
    assert built == []

    first = judge.judge(title="First", description="One")
    second = judge.judge(title="Second", description="Two")

    assert first.is_well_written is True
    assert second.is_well_written is False
    assert len(built) == 1
    assert calls == [
        {"title": "First", "description": "One"},
        {"title": "Second", "description": "Two"},
    ]


def test_lazy_judge_uses_configured_rules_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = tmp_path / "judge_rules.yaml"
    rules_file.write_text(
        "rules:\n  - id: custom-web-judge\n    title: Custom web judge\n    instruction: Check the custom web rule.\n",
        encoding="utf-8",
    )
    settings = _settings(judge_rules_file=rules_file)
    captured: dict[str, object] = {}
    loaded_paths: list[Path | str | None] = []
    real_load_rule_set = web_app.load_rule_set

    class _RecordingJudge:
        def __init__(self, *, lm: object, rules: object) -> None:
            captured["lm"] = lm
            captured["rules"] = rules

        def judge(self, *, title: str, description: str) -> QualityAssessment:
            return QualityAssessment(is_well_written=True, score=5, feedback="Clear.", suggested_description="")

    def _recording_load_rule_set(path: Path | str | None = None) -> JudgeRuleSet:
        loaded_paths.append(path)
        return real_load_rule_set(path)

    monkeypatch.setattr(web_app, "load_rule_set", _recording_load_rule_set)
    monkeypatch.setattr(web_app, "build_lm", lambda settings: object())
    monkeypatch.setattr(web_app, "ItemQualityJudge", _RecordingJudge)

    judge = LazyQualityJudge(settings)
    assessment = judge.judge(title="Item", description="Body")

    assert assessment.is_well_written is True
    assert loaded_paths == [rules_file]
    rules = captured["rules"]
    assert getattr(rules, "ids", None) == ("custom-web-judge",)


def test_lazy_refiner_builds_lm_only_on_first_conversation_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[object] = []
    results = [
        RefinementResult(
            message="First reply",
            status=RefinementStatus(is_ready=False, score=4, open_questions=("Who is this for?",), suggested_description="Draft."),
        ),
        RefinementResult(
            message="Second reply",
            status=RefinementStatus(is_ready=True, score=10, open_questions=(), suggested_description="Final."),
        ),
    ]

    calls: list[dict[str, object]] = []

    class _FakeRefiner:
        def __init__(self, *, lm: object, rules: object) -> None:
            self._lm = lm
            self._rules = rules

        def refine(self, *, title: str, description: str, messages: object) -> RefinementResult:
            calls.append({"title": title, "description": description, "messages": messages})
            return results.pop(0)

    def _fake_build_lm(settings: object) -> object:
        lm = object()
        built.append(lm)
        return lm

    monkeypatch.setattr(web_app, "build_lm", _fake_build_lm)
    monkeypatch.setattr(web_app, "ItemRefiner", _FakeRefiner)

    refiner = LazyRefiner(_settings())
    assert built == []

    messages = [ConversationMessage(role="user", content="Clarify")]
    first = refiner.refine(title="First", description="One", messages=messages)
    second = refiner.refine(title="Second", description="Two", messages=messages)

    assert first.message == "First reply"
    assert second.status.is_ready is True
    assert len(built) == 1
    assert calls == [
        {"title": "First", "description": "One", "messages": messages},
        {"title": "Second", "description": "Two", "messages": messages},
    ]


def test_lazy_refiner_uses_configured_rules_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = tmp_path / "refinement_rules.yaml"
    rules_file.write_text(
        "rules:\n  - id: custom-web-refiner\n    title: Custom web refiner\n    instruction: Check the custom refinement rule.\n",
        encoding="utf-8",
    )
    settings = _settings(judge_rules_file=rules_file)
    captured: dict[str, object] = {}
    loaded_paths: list[Path | str | None] = []
    real_load_rule_set = web_app.load_rule_set

    class _RecordingRefiner:
        def __init__(self, *, lm: object, rules: object) -> None:
            captured["lm"] = lm
            captured["rules"] = rules

        def refine(self, *, title: str, description: str, messages: object) -> RefinementResult:
            return RefinementResult(
                message="What should happen next?",
                status=RefinementStatus(is_ready=False, score=3, open_questions=("What should happen next?",), suggested_description=""),
            )

    def _recording_load_rule_set(path: Path | str | None = None) -> JudgeRuleSet:
        loaded_paths.append(path)
        return real_load_rule_set(path)

    monkeypatch.setattr(web_app, "load_rule_set", _recording_load_rule_set)
    monkeypatch.setattr(web_app, "build_lm", lambda settings: object())
    monkeypatch.setattr(web_app, "ItemRefiner", _RecordingRefiner)

    refiner = LazyRefiner(settings)
    result = refiner.refine(
        title="Item",
        description="Body",
        messages=[ConversationMessage(role="user", content="Clarify")],
    )

    assert result.message == "What should happen next?"
    assert loaded_paths == [rules_file]
    rules = captured["rules"]
    assert getattr(rules, "ids", None) == ("custom-web-refiner",)


def test_board_loads_without_llm_credentials_and_review_reports_missing_config(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(openrouter_api_key=None, openrouter_model="anthropic/claude-sonnet-5.6")
    item = _item("1", "A good item", "Backlog")
    fake_client = _FakeProjectClient(_project(), (item,))
    monkeypatch.setattr(web_app, "project_client_from_settings", lambda settings: fake_client)
    client = TestClient(create_app(settings=settings))

    board = client.get("/api/board")
    review = client.post("/api/items/review", json=_item_json(item))

    assert board.status_code == 200
    assert [entry["id"] for entry in board.json()["items"]] == ["1"]
    assert review.status_code == 503
    assert review.json()["error"]["code"] == "llm_config"
    assert "OPENROUTER_API_KEY" in review.json()["error"]["message"]


def test_default_service_factory_wires_refiner_for_refine_endpoint(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = tmp_path / "judge_rules.yaml"
    rules_file.write_text(
        "rules:\n  - id: custom-default-refiner\n    title: Custom default refiner\n    instruction: Check the custom default rule.\n",
        encoding="utf-8",
    )
    settings = _settings(judge_rules_file=rules_file)
    fake_client = _FakeProjectClient(_project(), ())
    sentinel_lm = object()
    refine_calls: list[dict[str, object]] = []

    class _StubRefiner:
        def __init__(self, *, lm: object, rules: object) -> None:
            assert lm is sentinel_lm
            assert getattr(rules, "ids", None) == ("custom-default-refiner",)

        def refine(self, *, title: str, description: str, messages: object) -> RefinementResult:
            refine_calls.append({"title": title, "description": description, "messages": messages})
            return RefinementResult(
                message="What should happen on timeout?",
                status=RefinementStatus(
                    is_ready=False,
                    score=3,
                    open_questions=("What should happen on timeout?",),
                    suggested_description="",
                ),
            )

    monkeypatch.setattr(web_app, "project_client_from_settings", lambda settings: fake_client)
    monkeypatch.setattr(web_app, "build_lm", lambda settings: sentinel_lm)
    monkeypatch.setattr(web_app, "ItemRefiner", _StubRefiner)
    client = TestClient(create_app(settings=settings))
    item = _item("7", "A vague item", "Backlog", body="Search is slow.")
    messages = [ConversationMessage(role="user", content="Find customers by email quickly.")]

    response = client.post(
        "/api/items/refine",
        json={**_item_json(item), "messages": [{"role": "user", "content": "Find customers by email quickly."}]},
    )

    assert response.status_code == 200
    assert response.json() == {
        "message": {"role": "assistant", "content": "What should happen on timeout?"},
        "status": {
            "is_ready": False,
            "score": 3,
            "open_questions": ["What should happen on timeout?"],
            "suggested_description": "",
        },
    }
    assert refine_calls == [{"title": "A vague item", "description": "Search is slow.", "messages": messages}]


def test_default_service_factory_uses_configured_owner_and_board(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(github_project_token="ghp_example", github_project_owner="OtherOwner", github_project_number=42)
    item = _item("1", "A good item", "Backlog")
    calls: list[tuple[str, int]] = []
    built_with: list[Settings | None] = []

    class _RecordingProjectClient:
        def get_project(self, owner: str, number: int) -> ProjectInfo:
            calls.append((owner, number))
            return _project()

        def get_project_items(
            self,
            owner: str,
            number: int,
            *,
            page_size: int = 100,
            status_field: str = "Status",
        ) -> tuple[ProjectItem, ...]:
            calls.append((owner, number))
            return (item,)

    def _fake_project_client(settings_arg: Settings | None = None) -> _RecordingProjectClient:
        built_with.append(settings_arg)
        return _RecordingProjectClient()

    monkeypatch.setattr(web_app, "project_client_from_settings", _fake_project_client)
    client = TestClient(create_app(settings=settings))

    response = client.get("/api/board")

    assert response.status_code == 200
    assert built_with == [settings]
    assert calls == [("OtherOwner", 42), ("OtherOwner", 42)]
    assert [entry["id"] for entry in response.json()["items"]] == ["1"]


def test_default_service_factory_reports_missing_project_token() -> None:
    response = TestClient(create_app(settings=_settings(github_project_token=None))).get("/api/board")

    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "github_auth"
    assert "GITHUB_PROJECT_TOKEN" in body["error"]["message"]
