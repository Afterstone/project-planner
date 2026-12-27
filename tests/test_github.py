"""Tests for the GitHub Projects (v2) GraphQL client and repository REST helpers."""

from __future__ import annotations

import copy
from typing import cast

import pytest
import requests

from project_planner.config import Settings
from project_planner.github import (
    API_URL,
    GRAPHQL_URL,
    GitHubAccessError,
    GitHubAuthError,
    GitHubClient,
    GitHubError,
    project_client_from_settings,
    repo_client_from_settings,
)

_PROJECT_PAYLOAD: dict[str, object] = {
    "data": {
        "repositoryOwner": {
            "__typename": "User",
            "login": "Afterstone",
            "projectV2": {
                "id": "PVT_example",
                "title": "project-planner",
                "url": "https://github.com/users/Afterstone/projects/11",
                "public": False,
                "closed": False,
                "fields": {
                    "nodes": [
                        {"name": "Title", "dataType": "TITLE"},
                        {"name": "Status", "dataType": "SINGLE_SELECT", "options": [{"name": "Backlog"}, {"name": "Ready"}]},
                        {"name": "Estimate", "dataType": "NUMBER"},
                    ]
                },
                "items": {"totalCount": 3},
            },
        }
    }
}

_REPO_PAYLOAD: dict[str, object] = {
    "full_name": "Afterstone/project-planner",
    "html_url": "https://github.com/Afterstone/project-planner",
    "private": True,
    "default_branch": "main",
    "has_issues": True,
    "open_issues_count": 4,
}


class _FakeResponse:
    def __init__(self, status_code: int, payload: object | None = None) -> None:
        self.status_code = status_code
        self._payload = payload

    def json(self) -> object:
        if self._payload is None:
            raise ValueError("no JSON")
        return self._payload


class _FakeSession:
    def __init__(
        self,
        *,
        post_response: _FakeResponse | Exception | None = None,
        get_responses: list[_FakeResponse | Exception] | None = None,
    ) -> None:
        self._post_response = post_response
        self._get_responses = list(get_responses or [])
        self.post_calls: list[dict[str, object]] = []
        self.get_calls: list[dict[str, object]] = []

    def post(self, url: str, *, headers: dict[str, str], json: dict[str, object], timeout: float) -> _FakeResponse:
        self.post_calls.append({"url": url, "headers": headers, "json": json, "timeout": timeout})
        if isinstance(self._post_response, Exception):
            raise self._post_response
        assert self._post_response is not None
        return self._post_response

    def get(
        self,
        url: str,
        *,
        headers: dict[str, str],
        params: dict[str, str | int] | None,
        timeout: float,
    ) -> _FakeResponse:
        self.get_calls.append({"url": url, "headers": headers, "params": params, "timeout": timeout})
        assert self._get_responses, f"unexpected GET {url}"
        response = self._get_responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


def _client(session: _FakeSession, token: str = "test-token", env_var: str = "GitHub token") -> GitHubClient:
    return GitHubClient(token, env_var=env_var, session=cast("requests.Session", session))


def test_get_project_parses_board_metadata() -> None:
    session = _FakeSession(post_response=_FakeResponse(200, _PROJECT_PAYLOAD))
    client = _client(session)

    project = client.get_project("Afterstone", 11)

    assert project.id == "PVT_example"
    assert project.title == "project-planner"
    assert project.url == "https://github.com/users/Afterstone/projects/11"
    assert project.public is False
    assert project.closed is False
    assert project.owner_login == "Afterstone"
    assert project.owner_type == "User"
    assert project.item_count == 3
    assert [field.name for field in project.fields] == ["Title", "Status", "Estimate"]
    assert project.fields[1].data_type == "SINGLE_SELECT"
    assert project.fields[1].options == ("Backlog", "Ready")
    assert project.fields[2].options == ()

    call = session.post_calls[0]
    payload = cast("dict[str, object]", call["json"])
    assert call["url"] == GRAPHQL_URL
    assert call["headers"] == {"Authorization": "Bearer test-token"}
    assert call["timeout"] == 20.0
    assert isinstance(payload["query"], str)
    assert payload["variables"] == {"owner": "Afterstone", "number": 11}


def test_get_project_parses_true_public_and_closed_flags() -> None:
    payload = copy.deepcopy(_PROJECT_PAYLOAD)
    data = cast("dict[str, object]", payload["data"])
    owner = cast("dict[str, object]", data["repositoryOwner"])
    project = cast("dict[str, object]", owner["projectV2"])
    project["public"] = True
    project["closed"] = True
    client = _client(_FakeSession(post_response=_FakeResponse(200, payload)))

    parsed = client.get_project("Afterstone", 11)

    assert parsed.public is True
    assert parsed.closed is True


def test_forbidden_error_raises_access_error() -> None:
    payload = {
        "data": {"repositoryOwner": None},
        "errors": [
            {
                "type": "FORBIDDEN",
                "path": ["repositoryOwner", "projectV2"],
                "message": "Resource not accessible by personal access token",
            }
        ],
    }
    client = _client(_FakeSession(post_response=_FakeResponse(200, payload)))

    with pytest.raises(GitHubAccessError, match="Resource not accessible by personal access token"):
        client.get_project("Afterstone", 11)


@pytest.mark.parametrize(
    ("errors", "expected_error"),
    [
        ([{"type": "FORBIDDEN", "message": "Operation blocked"}], GitHubAccessError),
        ([{"type": "INSUFFICIENT_SCOPES", "message": "Operation blocked"}], GitHubAccessError),
        ([{"message": "Resource not accessible by token"}], GitHubAccessError),
        ([{"message": "Bad credentials"}], GitHubAccessError),
        ([{"message": "Resource Not Accessible"}], GitHubAccessError),
        ([{"message": "BAD CREDENTIALS"}], GitHubAccessError),
        ([{"type": "OTHER", "message": "Something else"}], GitHubError),
        (["not an object", {"type": "OTHER", "message": "Something else"}], GitHubError),
        ([{"message": 42}, {"type": "OTHER", "message": "Something else"}], GitHubError),
    ],
)
def test_graphql_errors_are_classified_by_type_text_and_case(errors: list[object], expected_error: type[GitHubError]) -> None:
    payload: dict[str, object] = {"data": {"repositoryOwner": None}, "errors": errors}
    client = _client(_FakeSession(post_response=_FakeResponse(200, payload)))

    with pytest.raises(expected_error) as exc_info:
        client.get_project("Afterstone", 11)

    assert type(exc_info.value) is expected_error


def test_http_401_raises_auth_error_naming_the_env_var() -> None:
    client = _client(
        _FakeSession(post_response=_FakeResponse(401, {"message": "Bad credentials"})),
        env_var="GITHUB_PROJECT_TOKEN",
    )

    with pytest.raises(GitHubAuthError, match="GITHUB_PROJECT_TOKEN"):
        client.get_project("Afterstone", 11)


def test_unexpected_http_status_raises_github_error() -> None:
    client = _client(_FakeSession(post_response=_FakeResponse(500, {"message": "boom"})))

    with pytest.raises(GitHubError, match="HTTP 500"):
        client.get_project("Afterstone", 11)


@pytest.mark.parametrize(
    ("status_code", "expected_error"),
    [
        (403, GitHubAccessError),
        (404, GitHubAccessError),
        (405, GitHubError),
    ],
)
def test_http_access_statuses_map_to_access_error_and_405_is_generic(status_code: int, expected_error: type[GitHubError]) -> None:
    client = _client(_FakeSession(post_response=_FakeResponse(status_code, {"message": "denied"})))

    with pytest.raises(expected_error) as exc_info:
        client.get_project("Afterstone", 11)

    assert type(exc_info.value) is expected_error
    assert f"HTTP {status_code}" in str(exc_info.value)


def test_network_failure_raises_github_error() -> None:
    client = _client(_FakeSession(post_response=requests.ConnectionError("offline")))

    with pytest.raises(GitHubError, match="Could not reach GitHub"):
        client.get_project("Afterstone", 11)


def test_missing_project_raises_github_error() -> None:
    payload: dict[str, object] = {"data": {"repositoryOwner": {"__typename": "User", "login": "Afterstone", "projectV2": None}}}
    client = _client(_FakeSession(post_response=_FakeResponse(200, payload)))

    with pytest.raises(GitHubError, match="not found or is not visible"):
        client.get_project("Afterstone", 11)


def test_missing_owner_raises_github_error() -> None:
    client = _client(_FakeSession(post_response=_FakeResponse(200, {"data": {"repositoryOwner": None}})))

    with pytest.raises(GitHubError, match="was not found"):
        client.get_project("nobody", 11)


def test_get_repository_fetches_metadata_and_verifies_issue_access() -> None:
    session = _FakeSession(
        get_responses=[
            _FakeResponse(200, _REPO_PAYLOAD),
            _FakeResponse(200, [{"number": 1, "title": "Example issue"}]),
        ]
    )
    client = _client(session, env_var="GITHUB_REPO_TOKEN")

    repo = client.get_repository("Afterstone/project-planner")

    assert repo.full_name == "Afterstone/project-planner"
    assert repo.html_url == "https://github.com/Afterstone/project-planner"
    assert repo.private is True
    assert repo.default_branch == "main"
    assert repo.has_issues is True
    assert repo.open_issues_count == 4

    assert [call["url"] for call in session.get_calls] == [
        f"{API_URL}/repos/Afterstone/project-planner",
        f"{API_URL}/repos/Afterstone/project-planner/issues",
    ]
    assert session.get_calls[0]["headers"] == {
        "Authorization": "Bearer test-token",
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    assert session.get_calls[1]["params"] == {"state": "all", "per_page": 1}
    assert [call["timeout"] for call in session.get_calls] == [20.0, 20.0]


def test_client_forwards_configured_timeout_to_graphql_and_rest() -> None:
    session = _FakeSession(
        post_response=_FakeResponse(200, {"data": {}}),
        get_responses=[_FakeResponse(200, _REPO_PAYLOAD)],
    )
    client = GitHubClient("test-token", session=cast("requests.Session", session), timeout=5.0)

    client.graphql("query { viewer { login } }")
    client.rest_get("/repos/Afterstone/project-planner")

    assert session.post_calls[0]["timeout"] == 5.0
    assert session.get_calls[0]["timeout"] == 5.0


def test_get_repository_reports_missing_issue_permission() -> None:
    session = _FakeSession(
        get_responses=[
            _FakeResponse(200, _REPO_PAYLOAD),
            _FakeResponse(403, {"message": "Resource not accessible by personal access token"}),
        ]
    )
    client = _client(session)

    with pytest.raises(GitHubAccessError, match="HTTP 403"):
        client.get_repository("Afterstone/project-planner")


def test_get_repository_rejects_malformed_name() -> None:
    client = _client(_FakeSession())

    with pytest.raises(GitHubError, match="owner/name"):
        client.get_repository("not-a-repo")


@pytest.mark.parametrize("full_name", ["owner/", "owner/name/extra", "/"])
def test_get_repository_rejects_names_with_empty_or_extra_path_segments(full_name: str) -> None:
    session = _FakeSession(get_responses=[_FakeResponse(200, _REPO_PAYLOAD)])
    client = _client(session)

    with pytest.raises(GitHubError, match="owner/name"):
        client.get_repository(full_name, verify_issues=False)

    assert session.get_calls == []


def test_rest_401_raises_auth_error_naming_the_env_var() -> None:
    session = _FakeSession(get_responses=[_FakeResponse(401, {"message": "Bad credentials"})])
    client = _client(session, env_var="GITHUB_REPO_TOKEN")

    with pytest.raises(GitHubAuthError, match="GITHUB_REPO_TOKEN"):
        client.get_repository("Afterstone/project-planner")


def test_client_requires_non_blank_token() -> None:
    with pytest.raises(GitHubAuthError, match="GitHub token"):
        GitHubClient("   ")


def test_project_client_from_settings() -> None:
    settings = Settings(_env_file=None, github_project_token="ghp_example")

    client = project_client_from_settings(settings)

    assert isinstance(client, GitHubClient)


def test_project_client_requires_project_token() -> None:
    with pytest.raises(GitHubAuthError, match="GITHUB_PROJECT_TOKEN"):
        project_client_from_settings(Settings(_env_file=None, github_project_token=None))


def test_repo_client_from_settings() -> None:
    settings = Settings(_env_file=None, github_repo_token="github_pat_example")

    client = repo_client_from_settings(settings)

    assert isinstance(client, GitHubClient)


def test_repo_client_requires_repo_token() -> None:
    with pytest.raises(GitHubAuthError, match="GITHUB_REPO_TOKEN"):
        repo_client_from_settings(Settings(_env_file=None, github_repo_token=None))
