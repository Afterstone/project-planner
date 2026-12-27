"""JSON serialization and error mapping for the web API."""

from __future__ import annotations

from project_planner.github import PROJECT_ACCESS_HINT, GitHubAccessError, GitHubAuthError, GitHubError, ProjectField, ProjectInfo, ProjectItem
from project_planner.judge_rules import JudgeRulesError
from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.quality import QualityAssessment
from project_planner.refinement import RefinementError, RefinementResult
from project_planner.service import ItemReview, ReviewReport

__all__ = [
    "EXPECTED_BACKEND_ERRORS",
    "error_body",
    "error_payload",
    "serialize_assessment",
    "serialize_item",
    "serialize_project",
    "serialize_refinement",
    "serialize_report_summary",
    "serialize_review",
]

_HTTP_BAD_GATEWAY = 502
_HTTP_SERVICE_UNAVAILABLE = 503
EXPECTED_BACKEND_ERRORS: tuple[type[Exception], ...] = (
    GitHubError,
    JudgeRulesError,
    LLMConfigError,
    LLMResponseError,
    RefinementError,
)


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


def _known_error_payload(exc: Exception) -> tuple[int, dict[str, object]] | None:
    if isinstance(exc, GitHubError):
        if isinstance(exc, GitHubAuthError):
            status, code, hint = _HTTP_SERVICE_UNAVAILABLE, "github_auth", ""
        elif isinstance(exc, GitHubAccessError):
            status, code, hint = _HTTP_BAD_GATEWAY, "github_access", PROJECT_ACCESS_HINT
        else:
            status, code, hint = _HTTP_BAD_GATEWAY, "github_error", ""
        return status, error_body(code, str(exc), hint)
    if isinstance(exc, (JudgeRulesError, LLMConfigError)):
        code = "rules_error" if isinstance(exc, JudgeRulesError) else "llm_config"
        return _HTTP_SERVICE_UNAVAILABLE, error_body(code, str(exc))
    if isinstance(exc, (LLMResponseError, RefinementError)):
        return _HTTP_BAD_GATEWAY, error_body("llm_error", str(exc))
    return None


def error_payload(exc: Exception, *, fallback_code: str = "review_failed") -> tuple[int, dict[str, object]]:
    """Return the HTTP status and JSON body describing an error raised by a backend call.

    Known domain errors map to specific codes and statuses. Anything else is reported under
    ``fallback_code`` (``review_failed`` by default), which keeps unexpected provider errors
    (for example an LLM authentication failure) readable in the browser instead of collapsing
    into a bare 500 response.
    """
    known = _known_error_payload(exc)
    if known is not None:
        return known
    return _HTTP_BAD_GATEWAY, error_body(fallback_code, f"{type(exc).__name__}: {exc}")
