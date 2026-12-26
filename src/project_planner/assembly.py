"""Single composition seam that wires settings into a BacklogService."""

from __future__ import annotations

from project_planner.config import Settings
from project_planner.github import project_client_from_settings
from project_planner.reviewers import LLMReviewers
from project_planner.service import BacklogService, ProjectClient, QualityJudge, RefinementAssistant

__all__ = ["ReviewAssembly"]


class ReviewAssembly:
    """Wire settings into a :class:`BacklogService`, eagerly or lazily as the caller chooses."""

    def __init__(
        self,
        settings: Settings,
        *,
        eager: bool,
        judge: QualityJudge | None = None,
        refiner: RefinementAssistant | None = None,
    ) -> None:
        self._settings = settings
        self._judge = judge
        self._refiner = refiner
        self._project_client: ProjectClient | None = None
        self._reviewers = None if judge is not None else LLMReviewers(settings)
        if eager:
            self._project_client = project_client_from_settings(settings)
            if self._reviewers is not None:
                self._reviewers.ensure()

    def service(self) -> BacklogService:
        """Return a service wired to the configured board and LLM reviewers."""
        project_client = self._project_client
        if project_client is None:
            project_client = project_client_from_settings(self._settings)
        if self._judge is not None:
            judge: QualityJudge = self._judge
            refiner: RefinementAssistant | None = self._refiner
        else:
            reviewers = self._reviewers
            if reviewers is None:
                raise RuntimeError("ReviewAssembly requires either an injected judge or LLM reviewers.")
            judge = reviewers
            refiner = self._refiner if self._refiner is not None else reviewers
        return BacklogService(
            project_client,
            judge,
            owner=self._settings.github_project_owner,
            number=self._settings.github_project_number,
            refiner=refiner,
        )
