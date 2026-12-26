"""Tests for Projects (v2) item fetching, pagination, and status filtering."""

from __future__ import annotations

from typing import cast

import pytest
import requests
from hypothesis import example, given
from hypothesis import strategies as st
from hypothesis.strategies import DrawFn

from project_planner.github import GitHubClient, GitHubError, ProjectItem, filter_items_by_status


class _FakeResponse:
    def __init__(self, status_code: int, payload: object | None = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


class _FakeSession:
    def __init__(self, *responses: _FakeResponse | Exception) -> None:
        self._responses = list(responses)
        self.post_calls: list[dict[str, object]] = []

    def post(self, url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float) -> _FakeResponse:
        self.post_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        assert self._responses, f"unexpected POST {url}"
        response = self._responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _client(session: _FakeSession) -> GitHubClient:
    return GitHubClient("test-token", env_var="GITHUB_PROJECT_TOKEN", session=cast("requests.Session", session))


def _field_values(status: str | None, *, field_name: str = "Status") -> dict[str, object]:
    nodes: list[object] = [{}]
    if status is not None:
        nodes.append({"name": status, "field": {"name": field_name}})
    return {"nodes": nodes}


def _issue_node(  # noqa: PLR0913
    *,
    item_id: str = "PVTI_issue",
    number: int = 1,
    title: str = "Add login",
    body: str = "Users need to log in.",
    url: str = "https://github.com/Afterstone/project-planner/issues/1",
    repository: str = "Afterstone/project-planner",
    status: str | None = "Backlog",
    field_name: str = "Status",
) -> dict[str, object]:
    return {
        "id": item_id,
        "type": "ISSUE",
        "content": {
            "number": number,
            "title": title,
            "body": body,
            "url": url,
            "repository": {"nameWithOwner": repository},
        },
        "fieldValues": _field_values(status, field_name=field_name),
    }


def _draft_node(
    *,
    item_id: str = "PVTI_draft",
    title: str = "Draft idea",
    body: str = "Sketch the onboarding flow.",
    status: str | None = "Ready",
) -> dict[str, object]:
    return {
        "id": item_id,
        "type": "DRAFT_ISSUE",
        "content": {"title": title, "body": body},
        "fieldValues": _field_values(status),
    }


def _page(nodes: list[dict[str, object]], *, has_next: bool = False, end_cursor: object = None) -> dict[str, object]:
    return {
        "data": {
            "repositoryOwner": {
                "__typename": "User",
                "login": "Afterstone",
                "projectV2": {
                    "items": {
                        "pageInfo": {"hasNextPage": has_next, "endCursor": end_cursor},
                        "nodes": nodes,
                    }
                },
            }
        }
    }


_STATUS_ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ -_/"
_STATUS_NAMES = ("Backlog", "BACKLOG", "Ready", "ready", "In review", "Done")
_ITEM_STATUS = st.one_of(st.none(), st.sampled_from(_STATUS_NAMES), st.text(alphabet=_STATUS_ALPHABET, max_size=8))
_WANTED_STATUS = st.one_of(st.sampled_from(_STATUS_NAMES), st.text(alphabet=_STATUS_ALPHABET, max_size=8))
_CURSOR_TEXT = st.from_regex(r"[a-z0-9]{1,8}", fullmatch=True)


@st.composite
def _project_items(draw: DrawFn) -> ProjectItem:
    return ProjectItem(
        id=draw(st.from_regex(r"item-[a-z0-9]{1,6}", fullmatch=True)),
        item_type=draw(st.sampled_from(("ISSUE", "DRAFT_ISSUE", "PULL_REQUEST"))),
        title=draw(st.text(max_size=8)),
        body=draw(st.text(max_size=8)),
        url=draw(st.text(max_size=8)),
        status=draw(_ITEM_STATUS),
    )


@st.composite
def _valid_pagination_case(draw: DrawFn) -> tuple[list[dict[str, object]], list[str], int, str, list[str]]:
    page_count = draw(st.integers(min_value=1, max_value=5))
    node_counts = draw(st.lists(st.integers(min_value=0, max_value=3), min_size=page_count, max_size=page_count))
    cursors: list[str] = []
    if page_count > 1:
        cursors = draw(st.lists(_CURSOR_TEXT, unique=True, min_size=page_count - 1, max_size=page_count - 1))
    page_size = draw(st.integers(min_value=1, max_value=100))
    status_field = draw(st.sampled_from(("Status", "Stage")))
    pages: list[dict[str, object]] = []
    expected_ids: list[str] = []
    for page_index, node_count in enumerate(node_counts):
        nodes: list[dict[str, object]] = []
        for node_index in range(node_count):
            item_id = f"PVTI_{page_index}_{node_index}"
            nodes.append(
                _issue_node(
                    item_id=item_id,
                    number=node_index + 1,
                    title=f"Item {item_id}",
                    body=f"Body {item_id}",
                    url=f"https://example.test/{item_id}",
                    repository="Afterstone/project-planner",
                    status="Backlog" if node_index % 2 == 0 else "Ready",
                    field_name=status_field,
                )
            )
            expected_ids.append(item_id)
        has_next = page_index < page_count - 1
        pages.append(_page(nodes, has_next=has_next, end_cursor=cursors[page_index] if has_next else None))
    return pages, cursors, page_size, status_field, expected_ids


@st.composite
def _repeated_cursor_pages(draw: DrawFn) -> list[dict[str, object]]:
    prefix_count = draw(st.integers(min_value=0, max_value=3))
    repeated_cursor = draw(_CURSOR_TEXT)
    page_count = prefix_count + 2
    node_counts = draw(st.lists(st.integers(min_value=0, max_value=2), min_size=page_count, max_size=page_count))
    page_cursors = [
        *(f"prior-{index}-{draw(st.integers(min_value=0, max_value=999))}" for index in range(prefix_count)),
        repeated_cursor,
        repeated_cursor,
    ]
    pages: list[dict[str, object]] = []
    for page_index, node_count in enumerate(node_counts):
        nodes = [_issue_node(item_id=f"PVTI_repeat_{page_index}_{node_index}") for node_index in range(node_count)]
        pages.append(_page(nodes, has_next=True, end_cursor=page_cursors[page_index]))
    return pages


_INVALID_CURSORS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.lists(st.integers(), max_size=2),
    st.dictionaries(st.text(max_size=3), st.integers(), max_size=2),
    st.just(""),
)


def test_get_project_items_reads_every_page_and_item_description() -> None:
    first_page = _page([_issue_node()], has_next=True, end_cursor="cursor-1")
    second_page = _page([_draft_node()], has_next=False, end_cursor="cursor-2")
    session = _FakeSession(_FakeResponse(200, first_page), _FakeResponse(200, second_page))
    client = _client(session)

    items = client.get_project_items("Afterstone", 11)

    assert len(items) == 2

    issue = items[0]
    assert issue.id == "PVTI_issue"
    assert issue.item_type == "ISSUE"
    assert issue.title == "Add login"
    assert issue.body == "Users need to log in."
    assert issue.description == "Users need to log in."
    assert issue.url == "https://github.com/Afterstone/project-planner/issues/1"
    assert issue.status == "Backlog"
    assert issue.number == 1
    assert issue.repository == "Afterstone/project-planner"

    draft = items[1]
    assert draft.id == "PVTI_draft"
    assert draft.item_type == "DRAFT_ISSUE"
    assert draft.title == "Draft idea"
    assert draft.body == "Sketch the onboarding flow."
    assert draft.url == ""
    assert draft.status == "Ready"
    assert draft.number is None
    assert draft.repository is None

    assert len(session.post_calls) == 2
    first_variables = cast("dict[str, object]", cast("dict[str, object]", session.post_calls[0]["json"])["variables"])
    second_variables = cast("dict[str, object]", cast("dict[str, object]", session.post_calls[1]["json"])["variables"])
    assert first_variables == {"owner": "Afterstone", "number": 11, "cursor": None, "pageSize": 100}
    assert second_variables == {"owner": "Afterstone", "number": 11, "cursor": "cursor-1", "pageSize": 100}

    for call in session.post_calls:
        payload = cast("dict[str, object]", call["json"])
        query = payload["query"]
        assert isinstance(query, str)
        assert "items(first: $pageSize" in query
        assert "ProjectItemFields" in query


@given(case=_valid_pagination_case())
def test_get_project_items_follows_generated_pagination_chain(
    case: tuple[list[dict[str, object]], list[str], int, str, list[str]],
) -> None:
    pages, cursors, page_size, status_field, expected_ids = case
    session = _FakeSession(*(_FakeResponse(200, page) for page in pages))
    client = _client(session)

    items = client.get_project_items("Afterstone", 11, page_size=page_size, status_field=status_field)

    assert [item.id for item in items] == expected_ids
    assert len(session.post_calls) == len(pages)
    expected_variables = [
        {
            "owner": "Afterstone",
            "number": 11,
            "cursor": None if page_index == 0 else cursors[page_index - 1],
            "pageSize": page_size,
        }
        for page_index in range(len(pages))
    ]
    actual_variables = [cast("dict[str, object]", cast("dict[str, object]", call["json"])["variables"]) for call in session.post_calls]
    assert actual_variables == expected_variables


def test_get_project_items_uses_configured_page_size_and_status_field() -> None:
    session = _FakeSession(_FakeResponse(200, _page([_issue_node(status="Ready", field_name="Stage")])))
    client = _client(session)

    items = client.get_project_items("Afterstone", 11, page_size=25, status_field="Stage")

    assert [item.status for item in items] == ["Ready"]
    variables = cast("dict[str, object]", cast("dict[str, object]", session.post_calls[0]["json"])["variables"])
    assert variables["pageSize"] == 25


def test_get_project_items_handles_item_without_readable_content() -> None:
    redacted = {"id": "PVTI_redacted", "type": "REDACTED", "content": None, "fieldValues": _field_values("Backlog")}
    session = _FakeSession(_FakeResponse(200, _page([redacted])))
    client = _client(session)

    (item,) = client.get_project_items("Afterstone", 11)

    assert item.id == "PVTI_redacted"
    assert item.item_type == "REDACTED"
    assert item.title == ""
    assert item.body == ""
    assert item.url == ""
    assert item.status == "Backlog"
    assert item.number is None
    assert item.repository is None


def test_get_project_items_without_status_has_none_status() -> None:
    session = _FakeSession(_FakeResponse(200, _page([_issue_node(status=None)])))
    client = _client(session)

    (item,) = client.get_project_items("Afterstone", 11)

    assert item.status is None


@given(invalid_cursor=_INVALID_CURSORS, node_count=st.integers(min_value=0, max_value=3))
@example(invalid_cursor=None, node_count=1)
@example(invalid_cursor="", node_count=0)
@example(invalid_cursor=123, node_count=2)
def test_pagination_requires_cursor_when_more_pages_exist(invalid_cursor: object, node_count: int) -> None:
    nodes = [_issue_node(item_id=f"PVTI_{index}") for index in range(node_count)]
    session = _FakeSession(_FakeResponse(200, _page(nodes, has_next=True, end_cursor=invalid_cursor)))
    client = _client(session)

    with pytest.raises(GitHubError, match="did not return a cursor"):
        client.get_project_items("Afterstone", 11)

    assert len(session.post_calls) == 1


@given(pages=_repeated_cursor_pages())
@example(
    pages=[
        _page([_issue_node()], has_next=True, end_cursor="same"),
        _page([_issue_node(item_id="PVTI_issue_2")], has_next=True, end_cursor="same"),
    ]
)
def test_pagination_rejects_repeated_cursor(pages: list[dict[str, object]]) -> None:
    session = _FakeSession(*(_FakeResponse(200, page) for page in pages))
    client = _client(session)

    with pytest.raises(GitHubError, match="repeated pagination cursor"):
        client.get_project_items("Afterstone", 11)

    assert len(session.post_calls) == len(pages)


@given(page_size=st.one_of(st.integers(min_value=-1000, max_value=0), st.integers(min_value=101, max_value=10_000)))
@example(page_size=101)
@example(page_size=0)
@example(page_size=-1)
def test_page_size_is_validated_before_requesting(page_size: int) -> None:
    session = _FakeSession()
    client = _client(session)

    with pytest.raises(GitHubError, match="page_size must be between 1 and 100"):
        client.get_project_items("Afterstone", 11, page_size=page_size)

    assert session.post_calls == []


def test_get_project_items_reports_missing_project() -> None:
    payload: dict[str, object] = {"data": {"repositoryOwner": {"__typename": "User", "login": "Afterstone", "projectV2": None}}}
    client = _client(_FakeSession(_FakeResponse(200, payload)))

    with pytest.raises(GitHubError, match="not found or is not visible"):
        client.get_project_items("Afterstone", 11)


def test_get_project_items_reports_missing_owner() -> None:
    client = _client(_FakeSession(_FakeResponse(200, {"data": {"repositoryOwner": None}})))

    with pytest.raises(GitHubError, match="was not found"):
        client.get_project_items("nobody", 11)


def test_get_project_items_propagates_network_failure() -> None:
    client = _client(_FakeSession(requests.ConnectionError("offline")))

    with pytest.raises(GitHubError, match="Could not reach GitHub"):
        client.get_project_items("Afterstone", 11)


def _item(item_id: str, status: str | None) -> ProjectItem:
    return ProjectItem(
        id=item_id,
        item_type="ISSUE",
        title=item_id,
        body="Description",
        url="",
        status=status,
    )


@given(items=st.lists(_project_items(), max_size=8), statuses=st.lists(_WANTED_STATUS, max_size=4))
@example(
    items=[
        _item("backlog-item", "Backlog"),
        _item("done-item", "Done"),
        _item("ready-item", "ready"),
        _item("no-status", None),
        _item("review-item", "In review"),
        _item("backlog-2", "BACKLOG"),
    ],
    statuses=["Backlog", "Ready"],
)
def test_filter_items_by_status_matches_case_insensitively_and_preserves_order(items: list[ProjectItem], statuses: list[str]) -> None:
    filtered = filter_items_by_status(items, statuses)
    wanted = {status.casefold() for status in statuses}
    expected = tuple(item for item in items if item.status is not None and item.status.casefold() in wanted)

    assert filtered == expected
    assert filter_items_by_status(filtered, statuses) == filtered
    assert filter_items_by_status(items, statuses + statuses) == filtered
    assert filter_items_by_status(items, [status.upper() for status in statuses]) == filtered
    assert filter_items_by_status(items, [status.lower() for status in statuses]) == filtered
    assert all(item.status is not None for item in filtered)
    if not statuses:
        assert filtered == ()
