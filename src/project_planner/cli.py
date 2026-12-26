"""Command-line entry point for project-planner."""

from __future__ import annotations

import sys
from collections.abc import Sequence

import click
from pydantic import SecretStr

from project_planner.assembly import ReviewAssembly
from project_planner.config import Settings, get_settings
from project_planner.github import (
    PROJECT_ACCESS_HINT,
    REPO_ACCESS_HINT,
    GitHubAccessError,
    GitHubAuthError,
    GitHubError,
    project_client_from_settings,
    repo_client_from_settings,
)
from project_planner.judge_rules import JudgeRulesError, load_rule_set, resolve_rules_path
from project_planner.llm import LLMConfigError, build_lm, describe_llm
from project_planner.service import ItemReview


def _is_set(secret: SecretStr | None) -> bool:
    return bool(secret and secret.get_secret_value().strip())


def _print_summary(settings: Settings) -> None:
    project_token = "set" if _is_set(settings.github_project_token) else "not set"
    repo_token = "set" if _is_set(settings.github_repo_token) else "not set"
    click.echo(f"Board          : {settings.github_project_owner} #{settings.github_project_number}")
    click.echo(f"Repo           : {settings.github_repo}")
    click.echo(f"GitHub tokens  : project={project_token}, repo={repo_token}")
    click.echo(f"LLM            : {describe_llm(settings)}")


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
        click.echo(f"GitHub project : not configured — {exc}", err=True)
        return 2
    except GitHubAccessError as exc:
        click.echo(f"GitHub project : FAILED — {exc}", err=True)
        click.echo(f"  {PROJECT_ACCESS_HINT}", err=True)
        return 1
    except GitHubError as exc:
        click.echo(f"GitHub project : FAILED — {exc}", err=True)
        return 1

    item_word = "item" if project.item_count == 1 else "items"
    click.echo(f"GitHub project : OK — {project.title!r} ({project.item_count} {item_word}, {len(project.fields)} fields)")
    return 0


def _check_github_repo(settings: Settings) -> int:
    """Check repository access with the fine-grained token. Returns 0 (ok), 1 (failed) or 2 (not configured)."""
    try:
        client = repo_client_from_settings(settings)
        repo = client.get_repository(settings.github_repo)
    except GitHubAuthError as exc:
        click.echo(f"GitHub repo    : not configured — {exc}", err=True)
        return 2
    except GitHubAccessError as exc:
        click.echo(f"GitHub repo    : FAILED — {exc}", err=True)
        click.echo(f"  {REPO_ACCESS_HINT}", err=True)
        return 1
    except GitHubError as exc:
        click.echo(f"GitHub repo    : FAILED — {exc}", err=True)
        return 1

    visibility = "private" if repo.private else "public"
    click.echo(f"GitHub repo    : OK — {repo.full_name} ({visibility}, {repo.open_issues_count} open issues/PRs)")
    return 0


def _check_llm(settings: Settings) -> int:
    """Send a tiny prompt to the configured LLM. Returns 0 (ok), 1 (failed) or 2 (not configured)."""
    try:
        lm = build_lm(settings)
    except LLMConfigError as exc:
        click.echo(f"LLM            : not configured — {exc}", err=True)
        return 2

    try:
        response = lm("Reply with exactly one word: OK")
    except Exception as exc:
        click.echo(f"LLM            : FAILED — {type(exc).__name__}: {exc}", err=True)
        return 1

    click.echo(f"LLM            : OK — {_response_text(response).strip()}")
    return 0


def _print_review(review: ItemReview) -> None:
    assessment = review.assessment
    item = review.item
    verdict = "WELL WRITTEN" if assessment.is_well_written else "NEEDS WORK"
    label = f"#{item.number}" if item.number is not None else "draft"
    status = item.status or "no status"
    click.echo(f"[{status}] {label} {item.title or '(untitled)'} — {verdict} ({assessment.score}/5)")
    if item.url:
        click.echo(f"  {item.url}")
    click.echo(f"  Feedback: {assessment.feedback}")
    if assessment.suggested_description:
        click.echo("  Suggested description:")
        for line in assessment.suggested_description.splitlines() or [""]:
            click.echo(f"    {line}")
    click.echo()


def _review_progress(review: ItemReview) -> None:
    _print_review(review)
    sys.stdout.flush()


def _report_review_error(exc: Exception) -> int:
    if isinstance(exc, GitHubAuthError):
        click.echo(f"GitHub project : not configured — {exc}", err=True)
        return 2
    if isinstance(exc, GitHubAccessError):
        click.echo(f"GitHub project : FAILED — {exc}", err=True)
        click.echo(f"  {PROJECT_ACCESS_HINT}", err=True)
        return 1
    if isinstance(exc, GitHubError):
        click.echo(f"GitHub project : FAILED — {exc}", err=True)
        return 1
    click.echo(f"Review failed  : {type(exc).__name__}: {exc}", err=True)
    return 1


def _cmd_review(settings: Settings) -> int:
    try:
        service = ReviewAssembly(settings, eager=True).service()
    except (GitHubAuthError, JudgeRulesError, LLMConfigError) as exc:
        if isinstance(exc, GitHubAuthError):
            label = "GitHub project"
        elif isinstance(exc, JudgeRulesError):
            label = "Judge rules"
        else:
            label = "LLM"
        click.echo(f"{label:<15}: not configured — {exc}", err=True)
        return 2

    try:
        report = service.review_backlog(progress=_review_progress)
    except Exception as exc:
        return _report_review_error(exc)

    if not report.items:
        columns = ", ".join(report.columns)
        click.echo(f"No items in {columns} for {report.project.title!r}.")
        return 0

    item_word = "item" if len(report.items) == 1 else "items"
    click.echo(
        f"Reviewed {len(report.items)} {item_word} in {', '.join(report.columns)}: "
        f"{report.well_written_count} well written, {report.needs_work_count} need work."
    )
    return 0


def _cmd_check(settings: Settings, *, offline: bool) -> int:
    _print_summary(settings)
    if offline:
        return 0

    sys.stdout.flush()
    project_status = _check_github_project(settings)
    sys.stdout.flush()
    repo_status = _check_github_repo(settings)
    sys.stdout.flush()
    llm_status = _check_llm(settings)
    return max(project_status, repo_status, llm_status)


@click.group(
    name="project-planner",
    help="DSPy-backed quality checks for GitHub Projects (v2) backlog items.",
    context_settings={"help_option_names": ["-h", "--help"]},
    invoke_without_command=True,
)
@click.pass_context
def cli(ctx: click.Context) -> None:
    """DSPy-backed quality checks for GitHub Projects (v2) backlog items."""
    if ctx.invoked_subcommand is None:
        click.echo(ctx.get_help())


@cli.command()
@click.option(
    "--offline",
    is_flag=True,
    help="Only print configuration; do not call GitHub or the LLM.",
)
@click.pass_context
def check(ctx: click.Context, *, offline: bool) -> None:
    """Show configuration and verify GitHub and LLM access."""
    ctx.exit(_cmd_check(get_settings(), offline=offline))


@cli.command()
@click.pass_context
def review(ctx: click.Context) -> None:
    """Review Backlog and Ready item descriptions with DSPy and report writing quality."""
    ctx.exit(_cmd_review(get_settings()))


@cli.command()
@click.pass_context
def rules(ctx: click.Context) -> None:
    """Load and list the judge rules used for quality reviews."""
    settings = get_settings()
    try:
        rule_set = load_rule_set(settings.judge_rules_file)
    except JudgeRulesError as exc:
        click.echo(f"Judge rules    : FAILED — {exc}", err=True)
        ctx.exit(2)
        return

    rules_path = resolve_rules_path(settings.judge_rules_file)
    source = str(rules_path) if rules_path is not None else "built-in defaults"
    enabled_count = len(rule_set.enabled_rules)
    click.echo(f"Judge rules ({source}) — {enabled_count} enabled of {len(rule_set)}:")
    for index, rule in enumerate(rule_set, start=1):
        state = "on" if rule.enabled else "off"
        click.echo(f"  {index}. [{state}] {rule.title} ({rule.id})")
        click.echo(f"     {rule.instruction}")
    ctx.exit(0)


@cli.command()
@click.option("--host", default="127.0.0.1", show_default=True, help="Interface to bind.")
@click.option("--port", default=8000, type=click.IntRange(1, 65535), show_default=True, help="Port to listen on.")
@click.option(
    "--dev/--production",
    "dev",
    default=None,
    help="Run in development mode (hot reload) or production mode. Defaults to ENVIRONMENT (production unless set to development).",
)
@click.option(
    "--reload/--no-reload",
    "reload_override",
    default=None,
    help="Override hot reloading explicitly.",
)
def serve(host: str, port: int, *, dev: bool | None, reload_override: bool | None) -> None:
    """Serve the browser frontend locally."""
    import uvicorn  # noqa: PLC0415

    from project_planner.web import create_app  # noqa: PLC0415

    settings = get_settings()
    if dev is not None:
        reload = dev
    else:
        reload = settings.environment == "development"
    if reload_override is not None:
        reload = reload_override

    click.echo(f"project-planner web UI: http://{host}:{port}")
    if reload:
        uvicorn.run("project_planner.web:create_app", factory=True, host=host, port=port, reload=True)
    else:
        uvicorn.run(create_app(settings), host=host, port=port)


def main(argv: Sequence[str] | None = None) -> None:
    """Run the project-planner command line."""
    cli.main(args=argv, prog_name="project-planner")


if __name__ == "__main__":
    main()
