"""Domain models for GitHub Projects (v2) boards and repositories."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

__all__ = [
    "DEFAULT_STATUS_FIELD",
    "REVIEW_COLUMNS",
    "ProjectField",
    "ProjectInfo",
    "ProjectItem",
    "RepositoryInfo",
    "filter_items_by_status",
]

#: Name of the single-select field that stores an item's board column.
DEFAULT_STATUS_FIELD = "Status"

#: Columns whose items are considered part of the reviewable backlog.
REVIEW_COLUMNS: tuple[str, ...] = ("Backlog", "Ready")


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


@dataclass(frozen=True)
class ProjectItem:
    """An item on a Projects (v2) board.

    ``body`` is the text description of the linked issue, pull request, or draft issue.
    Items without readable content (for example ``REDACTED`` items) have an empty title
    and body. ``status`` is the value of the board's Status field, or ``None`` when the
    item has no status.
    """

    id: str
    item_type: str
    title: str
    body: str
    url: str
    status: str | None
    number: int | None = None
    repository: str | None = None

    @property
    def description(self) -> str:
        """Alias for :attr:`body` using the backlog wording."""
        return self.body


def filter_items_by_status(items: Iterable[ProjectItem], statuses: Iterable[str]) -> tuple[ProjectItem, ...]:
    """Return ``items`` whose status matches one of ``statuses`` (case-insensitively).

    Order is preserved. Items without a status are dropped.
    """
    wanted = {status.casefold() for status in statuses}
    return tuple(item for item in items if item.status is not None and item.status.casefold() in wanted)
