"""Minimal GitHub Projects (v2) client built on the GraphQL API."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import requests
from pydantic import SecretStr

from project_planner.config import Settings, get_settings

__all__ = [
    "API_URL",
    "GRAPHQL_URL",
    "GitHubAccessError",
    "GitHubAuthError",
    "GitHubClient",
    "GitHubError",
    "ProjectField",
    "ProjectInfo",
    "RepositoryInfo",
    "project_client_from_settings",
    "repo_client_from_settings",
]

API_URL = "https://api.github.com"
GRAPHQL_URL = f"{API_URL}/graphql"
_HTTP_OK = 200
_HTTP_UNAUTHORIZED = 401

GraphQLScalar = str | int | float | bool | None
GraphQLVariables = Mapping[str, GraphQLScalar]

_PROJECT_QUERY = """
query($owner: String!, $number: Int!) {
  repositoryOwner(login: $owner) {
    __typename
    login
    ... on User { projectV2(number: $number) { ...ProjectFields } }
    ... on Organization { projectV2(number: $number) { ...ProjectFields } }
  }
}

fragment ProjectFields on ProjectV2 {
  id
  title
  url
  public
  closed
  fields(first: 50) {
    nodes {
      ... on ProjectV2Field { name dataType }
      ... on ProjectV2SingleSelectField { name dataType options { name } }
      ... on ProjectV2IterationField { name dataType }
    }
  }
  items(first: 1) {
    totalCount
  }
}
"""


class GitHubError(RuntimeError):
    """Raised when a GitHub API request fails or returns an unexpected response."""


class GitHubAuthError(GitHubError):
    """Raised when the GitHub token is missing, invalid, or rejected."""


class GitHubAccessError(GitHubError):
    """Raised when the token is valid but lacks access to the requested resource."""


@dataclass(frozen=True)
class ProjectField:
    """A field configured on a Projects (v2) board."""

    name: str
    data_type: str
    options: tuple[str, ...] = ()


@dataclass(frozen=True)
class ProjectInfo:
    """Basic metadata for a Projects (v2) board."""

    id: str
    title: str
    url: str
    public: bool
    closed: bool
    owner_login: str
    owner_type: str
    item_count: int
    fields: tuple[ProjectField, ...]


@dataclass(frozen=True)
class RepositoryInfo:
    """Basic metadata for a GitHub repository."""

    full_name: str
    html_url: str
    private: bool
    default_branch: str
    has_issues: bool
    open_issues_count: int


def _as_dict(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _as_list(value: object) -> list[object]:
    return value if isinstance(value, list) else []


def _error_from(errors: object) -> GitHubError:
    messages: list[str] = []
    error_types: set[str] = set()
    for error in _as_list(errors):
        if not isinstance(error, dict):
            continue
        message = error.get("message")
        if isinstance(message, str) and message:
            messages.append(message)
        error_type = error.get("type")
        if isinstance(error_type, str):
            error_types.add(error_type)

    message = "; ".join(messages) or "Unknown GitHub GraphQL error"
    lowered = message.lower()
    if error_types & {"FORBIDDEN", "INSUFFICIENT_SCOPES"} or "not accessible" in lowered or "bad credentials" in lowered:
        return GitHubAccessError(message)
    return GitHubError(message)


def _parse_project(project: dict[str, object], *, owner_login: str, owner_type: str) -> ProjectInfo:
    fields: list[ProjectField] = []
    for node in _as_list(_as_dict(project.get("fields")).get("nodes")):
        if not isinstance(node, dict) or not isinstance(node.get("name"), str):
            continue
        options = tuple(option["name"] for option in _as_list(node.get("options")) if isinstance(option, dict) and isinstance(option.get("name"), str))
        fields.append(
            ProjectField(
                name=node["name"],
                data_type=str(node.get("dataType") or "UNKNOWN"),
                options=options,
            )
        )

    total = _as_dict(project.get("items")).get("totalCount")
    return ProjectInfo(
        id=str(project.get("id") or ""),
        title=str(project.get("title") or ""),
        url=str(project.get("url") or ""),
        public=bool(project.get("public")),
        closed=bool(project.get("closed")),
        owner_login=owner_login,
        owner_type=owner_type,
        item_count=total if isinstance(total, int) else 0,
        fields=tuple(fields),
    )


class GitHubClient:
    """Thin GitHub client for the GraphQL (Projects v2) and REST APIs.

    The client is bound to a single token. Use :func:`project_client_from_settings` for
    Projects (v2) operations and :func:`repo_client_from_settings` for repository operations.
    """

    def __init__(
        self,
        token: str,
        *,
        env_var: str = "GitHub token",
        session: requests.Session | None = None,
        timeout: float = 20.0,
    ) -> None:
        token = token.strip()
        if not token:
            raise GitHubAuthError(f"{env_var} is not set. Add it to .env.")
        self._token = token
        self._env_var = env_var
        self._session = session or requests.Session()
        self._timeout = timeout

    def _raise_for_status(self, response: requests.Response) -> None:
        if response.status_code == _HTTP_OK:
            return
        detail = f"HTTP {response.status_code}"
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("message"), str):
            detail = f"{detail}: {payload['message']}"
        if response.status_code == _HTTP_UNAUTHORIZED:
            raise GitHubAuthError(f"GitHub rejected {self._env_var} ({detail}). Check the token in .env.")
        if response.status_code in {403, 404}:
            raise GitHubAccessError(f"GitHub returned {detail}.")
        raise GitHubError(f"GitHub API returned {detail}.")

    def graphql(self, query: str, variables: GraphQLVariables | None = None) -> dict[str, object]:
        """Execute a GraphQL query and return the ``data`` object."""
        try:
            response = self._session.post(
                GRAPHQL_URL,
                headers={"Authorization": f"Bearer {self._token}"},
                json={"query": query, "variables": variables or {}},
                timeout=self._timeout,
            )
        except requests.RequestException as exc:
            raise GitHubError(f"Could not reach GitHub: {exc}") from exc

        self._raise_for_status(response)
        try:
            payload = response.json()
        except ValueError as exc:
            raise GitHubError("GitHub returned a non-JSON response.") from exc
        if not isinstance(payload, dict):
            raise GitHubError("GitHub returned an unexpected response.")

        errors = payload.get("errors")
        if errors:
            raise _error_from(errors)

        data = payload.get("data")
        if not isinstance(data, dict):
            raise GitHubError("GitHub response did not contain any data.")
        return data

    def rest_get(self, path: str, params: Mapping[str, str | int] | None = None) -> object:
        """Send an authenticated REST GET request and return the parsed JSON body."""
        url = path if path.startswith(("http://", "https://")) else f"{API_URL}{path}"
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        try:
            response = self._session.get(url, headers=headers, params=params, timeout=self._timeout)
        except requests.RequestException as exc:
            raise GitHubError(f"Could not reach GitHub: {exc}") from exc

        self._raise_for_status(response)
        try:
            return response.json()
        except ValueError as exc:
            raise GitHubError("GitHub returned a non-JSON response.") from exc

    def get_project(self, owner: str, number: int) -> ProjectInfo:
        """Return metadata for the Projects (v2) board ``owner``/``number``."""
        data = self.graphql(_PROJECT_QUERY, {"owner": owner, "number": number})
        owner_data = data.get("repositoryOwner")
        if not isinstance(owner_data, dict):
            raise GitHubError(f"GitHub owner {owner!r} was not found.")

        project = owner_data.get("projectV2")
        if not isinstance(project, dict):
            raise GitHubError(f"Project #{number} for {owner!r} was not found or is not visible to this token.")

        return _parse_project(
            project,
            owner_login=str(owner_data.get("login") or owner),
            owner_type=str(owner_data.get("__typename") or ""),
        )

    def get_repository(self, full_name: str, *, verify_issues: bool = True) -> RepositoryInfo:
        """Return metadata for ``owner/name``.

        With ``verify_issues`` (the default) this also calls the repository issues endpoint,
        which proves the token can read issues and not just public repository metadata.
        """
        full_name = full_name.strip().strip("/")
        owner, separator, name = full_name.partition("/")
        if not owner or not separator or not name or "/" in name:
            raise GitHubError(f"Repository must be in 'owner/name' form, got {full_name!r}.")

        data = self.rest_get(f"/repos/{full_name}")
        if not isinstance(data, dict):
            raise GitHubError("GitHub returned an unexpected repository response.")

        if verify_issues:
            issues = self.rest_get(f"/repos/{full_name}/issues", params={"state": "all", "per_page": 1})
            if not isinstance(issues, list):
                raise GitHubError("GitHub returned an unexpected issues response.")

        open_issues = data.get("open_issues_count")
        return RepositoryInfo(
            full_name=str(data.get("full_name") or full_name),
            html_url=str(data.get("html_url") or ""),
            private=bool(data.get("private")),
            default_branch=str(data.get("default_branch") or ""),
            has_issues=bool(data.get("has_issues")),
            open_issues_count=open_issues if isinstance(open_issues, int) else 0,
        )


def _client_from_secret(secret: SecretStr | None, *, env_var: str, hint: str) -> GitHubClient:
    token = secret.get_secret_value().strip() if secret else ""
    if not token:
        raise GitHubAuthError(f"{env_var} is not set. {hint}")
    return GitHubClient(token, env_var=env_var)


def project_client_from_settings(settings: Settings | None = None) -> GitHubClient:
    """Build a client for Projects (v2) using the classic ``GITHUB_PROJECT_TOKEN``."""
    settings = settings or get_settings()
    return _client_from_secret(
        settings.github_project_token,
        env_var="GITHUB_PROJECT_TOKEN",
        hint="Create a classic PAT with the 'project' scope and add it to .env.",
    )


def repo_client_from_settings(settings: Settings | None = None) -> GitHubClient:
    """Build a client for repository operations using the fine-grained ``GITHUB_REPO_TOKEN``."""
    settings = settings or get_settings()
    return _client_from_secret(
        settings.github_repo_token,
        env_var="GITHUB_REPO_TOKEN",
        hint="Create a fine-grained PAT with access to the repository and Issues: Read, then add it to .env.",
    )
