"""Shared application service for reviewing GitHub backlog items.

The CLI and the browser frontend talk to this module instead of calling GitHub or DSPy
directly. It returns structured dataclasses and performs no presentation itself.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from project_planner.config import Settings, get_settings
from project_planner.github import (
    DEFAULT_STATUS_FIELD,
    REVIEW_COLUMNS,
    ProjectInfo,
    ProjectItem,
    filter_items_by_status,
    project_client_from_settings,
)
from project_planner.quality import QualityAssessment
from project_planner.refinement import ConversationMessage, RefinementError, RefinementResult
from project_planner.reviewers import LLMReviewers

__all__ = [
    "BacklogService",
    "ItemReview",
    "ProjectClient",
    "QualityJudge",
    "RefinementAssistant",
    "ReviewReport",
    "service_from_settings",
]


class ProjectClient(Protocol):
    """GitHub operations the service depends on."""

    def get_project(self, owner: str, number: int) -> ProjectInfo: ...

    def get_project_items(
        self,
        owner: str,
        number: int,
        *,
        page_size: int = 100,
        status_field: str = DEFAULT_STATUS_FIELD,
    ) -> tuple[ProjectItem, ...]: ...


class QualityJudge(Protocol):
    """Quality check the service depends on."""

    def judge(self, *, title: str, description: str) -> QualityAssessment: ...


class RefinementAssistant(Protocol):
    """Conversational refinement helper the service depends on."""

    def refine(
        self,
        *,
        title: str,
        description: str,
        messages: Sequence[ConversationMessage],
    ) -> RefinementResult: ...


@dataclass(frozen=True)
class ItemReview:
    """A backlog item paired with its quality assessment."""

    item: ProjectItem
    assessment: QualityAssessment


@dataclass(frozen=True)
class ReviewReport:
    """Structured result of reviewing all items in the configured columns."""

    project: ProjectInfo
    columns: tuple[str, ...]
    items: tuple[ItemReview, ...]

    @property
    def well_written_count(self) -> int:
        return sum(1 for review in self.items if review.assessment.is_well_written)

    @property
    def needs_work_count(self) -> int:
        return len(self.items) - self.well_written_count


class BacklogService:
    """Fetch backlog items and review their descriptions with DSPy.

    The service has no CLI or UI code: the CLI and the browser frontend both call
    :meth:`get_project`, :meth:`list_backlog_items`, :meth:`review_item`, and
    :meth:`review_backlog`, then render the returned dataclasses however they like.
    """

    def __init__(  # noqa: PLR0913 - constructor collects the collaborators and board settings
        self,
        project_client: ProjectClient,
        judge: QualityJudge,
        *,
        owner: str,
        number: int,
        columns: Iterable[str] = REVIEW_COLUMNS,
        refiner: RefinementAssistant | None = None,
    ) -> None:
        self._project_client = project_client
        self._judge = judge
        self._owner = owner
        self._number = number
        self._columns = tuple(columns)
        self._refiner = refiner

    @property
    def owner(self) -> str:
        return self._owner

    @property
    def number(self) -> int:
        return self._number

    @property
    def columns(self) -> tuple[str, ...]:
        return self._columns

    def get_project(self) -> ProjectInfo:
        """Return metadata for the configured board."""
        return self._project_client.get_project(self._owner, self._number)

    def list_backlog_items(self) -> tuple[ProjectItem, ...]:
        """Return every board item whose status is one of the configured columns."""
        items = self._project_client.get_project_items(self._owner, self._number)
        return filter_items_by_status(items, self._columns)

    def review_item(self, item: ProjectItem) -> ItemReview:
        """Review a single item's title and text description."""
        assessment = self._judge.judge(title=item.title, description=item.body)
        return ItemReview(item=item, assessment=assessment)

    def refine_item(self, item: ProjectItem, messages: Sequence[ConversationMessage]) -> RefinementResult:
        """Continue a refinement conversation about a single item."""
        if self._refiner is None:
            raise RefinementError("Conversational refinement is not configured for this service.")
        return self._refiner.refine(title=item.title, description=item.body, messages=messages)

    def review_backlog(
        self,
        *,
        progress: Callable[[ItemReview], None] | None = None,
        on_start: Callable[[ProjectInfo, tuple[ProjectItem, ...]], None] | None = None,
    ) -> ReviewReport:
        """Review every item in the configured columns.

        ``on_start`` (if given) is called with the project and the items about to be reviewed
        before the first LLM call, which lets a UI show progress totals. ``progress`` (if
        given) is called with each completed :class:`ItemReview`, which lets a UI stream
        results while the LLM calls run.
        """
        project = self._project_client.get_project(self._owner, self._number)
        items = self.list_backlog_items()
        if on_start is not None:
            on_start(project, items)
        reviews: list[ItemReview] = []
        for item in items:
            review = self.review_item(item)
            reviews.append(review)
            if progress is not None:
                progress(review)
        return ReviewReport(project=project, columns=self._columns, items=tuple(reviews))


def service_from_settings(
    settings: Settings | None = None,
    *,
    judge: QualityJudge | None = None,
    refiner: RefinementAssistant | None = None,
) -> BacklogService:
    """Build the shared service for the board and LLM configured in ``settings``.

    Without an injected ``judge``, the judge rules and LLM are loaded eagerly through one
    :class:`LLMReviewers` assembly shared by quality review and refinement.
    """
    settings = settings or get_settings()
    project_client = project_client_from_settings(settings)
    if judge is None:
        reviewers = LLMReviewers(settings)
        reviewers.ensure()
        judge = reviewers.quality_judge
        if refiner is None:
            refiner = reviewers.item_refiner
    return BacklogService(
        project_client,
        judge,
        owner=settings.github_project_owner,
        number=settings.github_project_number,
        refiner=refiner,
    )
