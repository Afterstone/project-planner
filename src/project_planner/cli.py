"""Command-line entry point for project-planner."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from pydantic import SecretStr

from project_planner.config import Settings, get_settings
from project_planner.github import (
    GitHubAccessError,
    GitHubAuthError,
    GitHubError,
    project_client_from_settings,
    repo_client_from_settings,
)
from project_planner.llm import LLMConfigError, build_lm, describe_llm
from project_planner.service import ItemReview, service_from_settings

_PROJECT_ACCESS_HINT = (
    "Fine-grained PATs cannot access Projects owned by a user account. "
    "For a user-owned board, use a classic PAT with the 'project' scope (add 'repo' if items come from private "
    "repositories), or a token from `gh auth login`. For an organization-owned board, the fine-grained PAT needs "
    "the organization 'Projects' permission."
)

_REPO_ACCESS_HINT = "The fine-grained token needs access to this repository with 'Issues: Read'. Check GITHUB_REPO_TOKEN and GITHUB_REPO in .env."


def _is_set(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value().strip())


def _print_summary(settings: Settings) -> None:
    project_token = "set" if _is_set(settings.github_project_token) else "not set"
    repo_token = "set" if _is_set(settings.github_repo_token) else "not set"
    print(f"Board          : {settings.github_project_owner} #{settings.github_project_number}")
    print(f"Repo           : {settings.github_repo}")
    print(f"GitHub tokens  : project={project_token}, repo={repo_token}")
    print(f"LLM            : {describe_llm(settings)}")


def _response_text(response: object) -> str:
    if isinstance(response, list):
        response = response[0] if response else ""
    if isinstance(response, dict):
        content = response.get("content") or response.get("text")
        return str(content) if content is not None else str(response)
    return str(response)


def _check_github_project(settings: Settings) -> int:
    """Check Projects (v2) access with the classic token. Returns 0 (ok), 1 (failed) or 2 (not configured)."""
    try:
        client = project_client_from_settings(settings)
        project = client.get_project(settings.github_project_owner, settings.github_project_number)
    except GitHubAuthError as exc:
        print(f"GitHub project : not configured — {exc}", file=sys.stderr)
        return 2
    except GitHubAccessError as exc:
        print(f"GitHub project : FAILED — {exc}", file=sys.stderr)
        print(f"  {_PROJECT_ACCESS_HINT}", file=sys.stderr)
        return 1
    except GitHubError as exc:
        print(f"GitHub project : FAILED — {exc}", file=sys.stderr)
        return 1

    item_word = "item" if project.item_count == 1 else "items"
    print(f"GitHub project : OK — {project.title!r} ({project.item_count} {item_word}, {len(project.fields)} fields)")
    return 0


def _check_github_repo(settings: Settings) -> int:
    """Check repository access with the fine-grained token. Returns 0 (ok), 1 (failed) or 2 (not configured)."""
    try:
        client = repo_client_from_settings(settings)
        repo = client.get_repository(settings.github_repo)
    except GitHubAuthError as exc:
        print(f"GitHub repo    : not configured — {exc}", file=sys.stderr)
        return 2
    except GitHubAccessError as exc:
        print(f"GitHub repo    : FAILED — {exc}", file=sys.stderr)
        print(f"  {_REPO_ACCESS_HINT}", file=sys.stderr)
        return 1
    except GitHubError as exc:
        print(f"GitHub repo    : FAILED — {exc}", file=sys.stderr)
        return 1

    visibility = "private" if repo.private else "public"
    print(f"GitHub repo    : OK — {repo.full_name} ({visibility}, {repo.open_issues_count} open issues/PRs)")
    return 0


def _check_llm(settings: Settings) -> int:
    """Send a tiny prompt to the configured LLM. Returns 0 (ok), 1 (failed) or 2 (not configured)."""
    try:
        lm = build_lm(settings)
    except LLMConfigError as exc:
        print(f"LLM            : not configured — {exc}", file=sys.stderr)
        return 2

    try:
        response = lm("Reply with exactly one word: OK")
    except Exception as exc:
        print(f"LLM            : FAILED — {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(f"LLM            : OK — {_response_text(response).strip()}")
    return 0


def _print_review(review: ItemReview) -> None:
    assessment = review.assessment
    item = review.item
    verdict = "WELL WRITTEN" if assessment.is_well_written else "NEEDS WORK"
    label = f"#{item.number}" if item.number is not None else "draft"
    status = item.status or "no status"
    print(f"[{status}] {label} {item.title or '(untitled)'} — {verdict} ({assessment.score}/5)")
    if item.url:
        print(f"  {item.url}")
    print(f"  Feedback: {assessment.feedback}")
    if assessment.suggested_description:
        print("  Suggested description:")
        for line in assessment.suggested_description.splitlines() or [""]:
            print(f"    {line}")
    print()


def _review_progress(review: ItemReview) -> None:
    _print_review(review)
    sys.stdout.flush()


def _report_review_error(exc: Exception) -> int:
    if isinstance(exc, GitHubAuthError):
        print(f"GitHub project : not configured — {exc}", file=sys.stderr)
        return 2
    if isinstance(exc, GitHubAccessError):
        print(f"GitHub project : FAILED — {exc}", file=sys.stderr)
        print(f"  {_PROJECT_ACCESS_HINT}", file=sys.stderr)
        return 1
    if isinstance(exc, GitHubError):
        print(f"GitHub project : FAILED — {exc}", file=sys.stderr)
        return 1
    print(f"Review failed  : {type(exc).__name__}: {exc}", file=sys.stderr)
    return 1


def _cmd_review(settings: Settings) -> int:
    try:
        service = service_from_settings(settings)
    except (GitHubAuthError, LLMConfigError) as exc:
        label = "GitHub project" if isinstance(exc, GitHubAuthError) else "LLM"
        print(f"{label:<15}: not configured — {exc}", file=sys.stderr)
        return 2

    try:
        report = service.review_backlog(progress=_review_progress)
    except Exception as exc:
        return _report_review_error(exc)

    if not report.items:
        columns = ", ".join(report.columns)
        print(f"No items in {columns} for {report.project.title!r}.")
        return 0

    item_word = "item" if len(report.items) == 1 else "items"
    print(
        f"Reviewed {len(report.items)} {item_word} in {', '.join(report.columns)}: "
        f"{report.well_written_count} well written, {report.needs_work_count} need work."
    )
    return 0


def _cmd_check(args: argparse.Namespace, settings: Settings) -> int:
    _print_summary(settings)
    if args.offline:
        return 0

    sys.stdout.flush()
    project_status = _check_github_project(settings)
    sys.stdout.flush()
    repo_status = _check_github_repo(settings)
    sys.stdout.flush()
    llm_status = _check_llm(settings)
    return max(project_status, repo_status, llm_status)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="project-planner",
        description="DSPy-backed quality checks for GitHub Projects (v2) backlog items.",
    )
    subparsers = parser.add_subparsers(dest="command")

    check = subparsers.add_parser("check", help="Show configuration and verify GitHub and LLM access.")
    check.add_argument(
        "--offline",
        action="store_true",
        help="Only print configuration; do not call GitHub or the LLM.",
    )

    subparsers.add_parser(
        "review",
        help="Review Backlog and Ready item descriptions with DSPy and report writing quality.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        raise SystemExit(_cmd_check(args, get_settings()))
    if args.command == "review":
        raise SystemExit(_cmd_review(get_settings()))

    parser.print_help()


if __name__ == "__main__":
    main()
