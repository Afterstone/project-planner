"""GitHub client built on the GraphQL (Projects v2) and REST APIs."""

from __future__ import annotations

from collections.abc import Iterator, Mapping

import requests
from pydantic import SecretStr

from project_planner.config import Settings, get_settings
from project_planner.github.errors import GitHubAccessError, GitHubAuthError, GitHubError
from project_planner.github.models import DEFAULT_STATUS_FIELD, ProjectField, ProjectInfo, ProjectItem, RepositoryInfo

__all__ = [
    "API_URL",
    "GRAPHQL_URL",
    "GitHubClient",
    "project_client_from_settings",
    "repo_client_from_settings",
]

API_URL = "https://api.github.com"
GRAPHQL_URL = f"{API_URL}/graphql"
_HTTP_OK = 200
_HTTP_UNAUTHORIZED = 401
_MAX_PAGE_SIZE = 100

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

_PROJECT_ITEMS_QUERY = """
query($owner: String!, $number: Int!, $cursor: String, $pageSize: Int!) {
  repositoryOwner(login: $owner) {
    __typename
    login
    ... on User { projectV2(number: $number) { items(first: $pageSize, after: $cursor) { ...ProjectItemConnection } } }
    ... on Organization { projectV2(number: $number) { items(first: $pageSize, after: $cursor) { ...ProjectItemConnection } } }
  }
}

fragment ProjectItemConnection on ProjectV2ItemConnection {
  pageInfo {
    hasNextPage
    endCursor
  }
  nodes {
    ...ProjectItemFields
  }
}

fragment ProjectItemFields on ProjectV2Item {
  id
  type
  content {
    ... on Issue { number title body url repository { nameWithOwner } }
    ... on PullRequest { number title body url repository { nameWithOwner } }
    ... on DraftIssue { title body }
  }
  fieldValues(first: 50) {
    nodes {
      ... on ProjectV2ItemFieldSingleSelectValue {
        name
        field {
          ... on ProjectV2SingleSelectField { name }
        }
      }
    }
  }
}
"""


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


def _parse_status(node: dict[str, object], *, status_field: str) -> str | None:
    for value in _as_list(_as_dict(node.get("fieldValues")).get("nodes")):
        if not isinstance(value, dict):
            continue
        field = _as_dict(value.get("field"))
        if field.get("name") != status_field:
            continue
        name = value.get("name")
        if isinstance(name, str) and name:
            return name
    return None


def _parse_project_item(node: dict[str, object], *, status_field: str = DEFAULT_STATUS_FIELD) -> ProjectItem:
    content = _as_dict(node.get("content"))
    repository = _as_dict(content.get("repository"))
    number = content.get("number")
    repository_name = repository.get("nameWithOwner")
    return ProjectItem(
        id=str(node.get("id") or ""),
        item_type=str(node.get("type") or "UNKNOWN"),
        title=str(content.get("title") or ""),
        body=str(content.get("body") or ""),
        url=str(content.get("url") or ""),
        status=_parse_status(node, status_field=status_field),
        number=number if isinstance(number, int) else None,
        repository=repository_name if isinstance(repository_name, str) and repository_name else None,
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
        owner_data, project = self._get_project_node(owner, number)
        return _parse_project(
            project,
            owner_login=str(owner_data.get("login") or owner),
            owner_type=str(owner_data.get("__typename") or ""),
        )

    def _get_project_node(
        self,
        owner: str,
        number: int,
        query: str = _PROJECT_QUERY,
        variables: GraphQLVariables | None = None,
    ) -> tuple[dict[str, object], dict[str, object]]:
        data = self.graphql(query, {"owner": owner, "number": number, **(variables or {})})
        owner_data = data.get("repositoryOwner")
        if not isinstance(owner_data, dict):
            raise GitHubError(f"GitHub owner {owner!r} was not found.")
        project = owner_data.get("projectV2")
        if not isinstance(project, dict):
            raise GitHubError(f"Project #{number} for {owner!r} was not found or is not visible to this token.")
        return owner_data, project

    def iter_project_items(
        self,
        owner: str,
        number: int,
        *,
        page_size: int = _MAX_PAGE_SIZE,
        status_field: str = DEFAULT_STATUS_FIELD,
    ) -> Iterator[ProjectItem]:
        """Yield every item on the Projects (v2) board, following pagination.

        Each item's description (``body``) is read from its linked issue, pull request, or
        draft issue. ``status_field`` selects which single-select field becomes
        :attr:`ProjectItem.status`.
        """
        if not 1 <= page_size <= _MAX_PAGE_SIZE:
            raise GitHubError(f"page_size must be between 1 and {_MAX_PAGE_SIZE}, got {page_size}.")
        return self._iter_project_items(owner, number, page_size=page_size, status_field=status_field)

    def _iter_project_items(
        self,
        owner: str,
        number: int,
        *,
        page_size: int,
        status_field: str,
    ) -> Iterator[ProjectItem]:
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            _, project = self._get_project_node(
                owner,
                number,
                query=_PROJECT_ITEMS_QUERY,
                variables={"cursor": cursor, "pageSize": page_size},
            )
            items = _as_dict(project.get("items"))
            for node in _as_list(items.get("nodes")):
                if isinstance(node, dict):
                    yield _parse_project_item(node, status_field=status_field)

            page_info = _as_dict(items.get("pageInfo"))
            if not page_info.get("hasNextPage"):
                break
            end_cursor = page_info.get("endCursor")
            if not isinstance(end_cursor, str) or not end_cursor:
                raise GitHubError("GitHub reported more project items but did not return a cursor.")
            if end_cursor in seen_cursors:
                raise GitHubError("GitHub returned a repeated pagination cursor for project items.")
            seen_cursors.add(end_cursor)
            cursor = end_cursor

    def get_project_items(
        self,
        owner: str,
        number: int,
        *,
        page_size: int = _MAX_PAGE_SIZE,
        status_field: str = DEFAULT_STATUS_FIELD,
    ) -> tuple[ProjectItem, ...]:
        """Return every item on the Projects (v2) board ``owner``/``number``."""
        return tuple(self.iter_project_items(owner, number, page_size=page_size, status_field=status_field))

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
