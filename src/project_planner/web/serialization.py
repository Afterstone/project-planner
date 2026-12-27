"""JSON serialization and error mapping for the web API."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from project_planner.github import PROJECT_ACCESS_HINT, GitHubAccessError, GitHubAuthError, GitHubError, ProjectField, ProjectInfo, ProjectItem
from project_planner.judge_rules import JudgeRulesError
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.quality import QualityAssessment
from project_planner.refinement import RefinementError, RefinementResult
from project_planner.service import ItemReview, ReviewReport

__all__ = [
    "COMMON_ERROR_RULES",
    "DASHBOARD_ERROR_RULES",
    "EXPECTED_BACKEND_ERRORS",
    "HTTP_BAD_GATEWAY",
    "HTTP_BAD_REQUEST",
    "HTTP_NOT_FOUND",
    "HTTP_SERVICE_UNAVAILABLE",
    "ErrorRule",
    "error_body",
    "error_payload",
    "expected_error_types",
    "serialize_assessment",
    "serialize_item",
    "serialize_project",
    "serialize_refinement",
    "serialize_report_summary",
    "serialize_review",
]

HTTP_BAD_REQUEST = 400
HTTP_NOT_FOUND = 404
HTTP_BAD_GATEWAY = 502
HTTP_SERVICE_UNAVAILABLE = 503


def serialize_field(field: ProjectField) -> dict[str, object]:
    return {"name": field.name, "data_type": field.data_type, "options": list(field.options)}


def serialize_project(project: ProjectInfo) -> dict[str, object]:
    return {
        "id": project.id,
        "title": project.title,
        "url": project.url,
        "public": project.public,
        "closed": project.closed,
        "owner_login": project.owner_login,
        "owner_type": project.owner_type,
        "item_count": project.item_count,
        "fields": [serialize_field(field) for field in project.fields],
    }


def serialize_item(item: ProjectItem) -> dict[str, object]:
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


def serialize_assessment(assessment: QualityAssessment) -> dict[str, object]:
    return {
        "is_well_written": assessment.is_well_written,
        "score": assessment.score,
        "feedback": assessment.feedback,
        "suggested_description": assessment.suggested_description,
    }


def serialize_review(review: ItemReview) -> dict[str, object]:
    return {"item": serialize_item(review.item), "assessment": serialize_assessment(review.assessment)}


def serialize_refinement(result: RefinementResult) -> dict[str, object]:
    return {
        "message": {"role": "assistant", "content": result.message},
        "status": {
            "is_ready": result.status.is_ready,
            "score": result.status.score,
            "open_questions": list(result.status.open_questions),
            "suggested_description": result.status.suggested_description,
        },
    }


def serialize_report_summary(report: ReviewReport) -> dict[str, object]:
    return {
        "project": serialize_project(report.project),
        "columns": list(report.columns),
        "total": len(report.items),
        "well_written_count": report.well_written_count,
        "needs_work_count": report.needs_work_count,
    }


def error_body(code: str, message: str, hint: str = "") -> dict[str, object]:
    """Return the readable error envelope shared by every web route namespace."""
    return {"error": {"code": code, "message": message, "hint": hint}}


@dataclass(frozen=True, slots=True)
class ErrorRule:
    """Map matching domain exceptions to one readable HTTP error response.

    Rules are checked in order, so a rule for a subclass must precede a rule for its base
    class. ``message`` defaults to ``str(exc)``; a route namespace can set it when the domain
    exception text is not suitable for browser display.
    """

    error_types: tuple[type[Exception], ...]
    status_code: int
    code: str
    hint: str = ""
    message: str | None = None

    def matches(self, exc: Exception) -> bool:
        return isinstance(exc, self.error_types)

    def payload(self, exc: Exception) -> tuple[int, dict[str, object]]:
        message = self.message if self.message is not None else str(exc)
        return self.status_code, error_body(self.code, message, self.hint)


COMMON_ERROR_RULES: tuple[ErrorRule, ...] = (
    ErrorRule((JudgeRulesError,), HTTP_SERVICE_UNAVAILABLE, "rules_error"),
    ErrorRule((LLMConfigError,), HTTP_SERVICE_UNAVAILABLE, "llm_config"),
    ErrorRule((LLMResponseError,), HTTP_BAD_GATEWAY, "llm_error"),
)

DASHBOARD_ERROR_RULES: tuple[ErrorRule, ...] = (
    ErrorRule((GitHubAuthError,), HTTP_SERVICE_UNAVAILABLE, "github_auth"),
    ErrorRule((GitHubAccessError,), HTTP_BAD_GATEWAY, "github_access", PROJECT_ACCESS_HINT),
    ErrorRule((GitHubError,), HTTP_BAD_GATEWAY, "github_error"),
    *COMMON_ERROR_RULES,
    ErrorRule((RefinementError,), HTTP_BAD_GATEWAY, "llm_error"),
)


def expected_error_types(error_mapping: Sequence[ErrorRule]) -> tuple[type[Exception], ...]:
    """Return every exception type handled by an error mapping, in rule order."""
    return tuple(error_type for rule in error_mapping for error_type in rule.error_types)


EXPECTED_BACKEND_ERRORS: tuple[type[Exception], ...] = expected_error_types(DASHBOARD_ERROR_RULES)


def _mapped_error_payload(exc: Exception, error_mapping: Sequence[ErrorRule]) -> tuple[int, dict[str, object]] | None:
    for rule in error_mapping:
        if rule.matches(exc):
            return rule.payload(exc)
    return None


def error_payload(
    exc: Exception,
    *,
    error_mapping: Sequence[ErrorRule] = DASHBOARD_ERROR_RULES,
    fallback_code: str = "review_failed",
) -> tuple[int, dict[str, object]]:
    """Return the HTTP status and JSON body describing an error raised by a backend call.

    Known domain errors map to specific codes and statuses through ``error_mapping``. A route
    namespace passes its own :class:`ErrorRule` sequence without editing the dashboard mapping;
    the dashboard keeps using :data:`DASHBOARD_ERROR_RULES` by default. Anything not matched by
    the mapping is reported as ``review_failed``, which keeps unexpected provider errors (for
    example an LLM authentication failure) readable in the browser instead of collapsing into a
    bare 500 response.
    """
    known = _mapped_error_payload(exc, error_mapping)
    if known is not None:
        return known
    return HTTP_BAD_GATEWAY, error_body(fallback_code, f"{type(exc).__name__}: {exc}")
