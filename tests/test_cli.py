"""Tests for the project-planner command line."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest
import uvicorn
from click.testing import CliRunner, Result
from fastapi import FastAPI

from project_planner import cli
from project_planner.config import Settings
from project_planner.github import GitHubAccessError, GitHubAuthError, ProjectInfo, ProjectItem, RepositoryInfo
from project_planner.judge_rules import JudgeRulesError
from project_planner.llm import LLMConfigError
from project_planner.quality import QualityAssessment
from project_planner.service import ItemReview, ReviewReport


class _FakeProjectClient:
    def __init__(self, project: ProjectInfo | None = None, error: Exception | None = None) -> None:
        self._project = project
        self._error = error

    def get_project(self, owner: str, number: int) -> ProjectInfo:
        if self._error is not None:
            raise self._error
        assert self._project is not None
        return self._project


class _FakeRepoClient:
    def __init__(self, repo: RepositoryInfo | None = None, error: Exception | None = None) -> None:
        self._repo = repo
        self._error = error

    def get_repository(self, full_name: str, *, verify_issues: bool = True) -> RepositoryInfo:
        if self._error is not None:
            raise self._error
        assert self._repo is not None
        return self._repo


class _FakeLM:
    def __call__(self, prompt: str) -> list[str]:
        return ["OK"]


class _FailingLM:
    def __call__(self, prompt: str) -> list[str]:
        raise RuntimeError("boom")


def _project() -> ProjectInfo:
    return ProjectInfo(
        id="PVT_example",
        title="project-planner",
        url="https://github.com/users/Afterstone/projects/11",
        public=False,
        closed=False,
        owner_login="Afterstone",
        owner_type="User",
        item_count=0,
        fields=(),
    )


def _repo() -> RepositoryInfo:
    return RepositoryInfo(
        full_name="Afterstone/project-planner",
        html_url="https://github.com/Afterstone/project-planner",
        private=False,
        default_branch="main",
        has_issues=True,
        open_issues_count=3,
    )


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "github_project_token": "ghp_example",
        "github_repo_token": "github_pat_example",
        "llm_provider": "lmstudio",
        "lmstudio_model": "qwen/qwen3-8b",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _invoke(argv: list[str]) -> Result:
    return CliRunner().invoke(cli.cli, argv)


def test_check_offline_prints_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, llm_provider="lmstudio", lmstudio_model="qwen/qwen3-8b")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    result = _invoke(["check", "--offline"])

    assert result.exit_code == 0
    assert "Board          : Afterstone #11" in result.stdout
    assert "Repo           : Afterstone/project-planner" in result.stdout
    assert "GitHub tokens  : project=not set, repo=not set" in result.stdout
    assert "lmstudio model=qwen/qwen3-8b" in result.stdout
    assert result.stderr == ""


def test_check_success_reports_project_repo_and_llm(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(project=_project()))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(repo=_repo()))
    monkeypatch.setattr(cli, "build_lm", lambda settings: _FakeLM())

    result = _invoke(["check"])

    assert result.exit_code == 0
    assert "GitHub tokens  : project=set, repo=set" in result.stdout
    assert "GitHub project : OK — 'project-planner' (0 items, 0 fields)" in result.stdout
    assert "GitHub repo    : OK — Afterstone/project-planner (public, 3 open issues/PRs)" in result.stdout
    assert "LLM            : OK — OK" in result.stdout
    assert result.stderr == ""


def test_check_forwards_configured_board_repo_and_prompt_to_collaborators(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(github_project_owner="OtherOwner", github_project_number=42, github_repo="Other/repo")
    project_calls: list[tuple[str, int]] = []
    repo_calls: list[str] = []
    prompts: list[str] = []

    class _RecordingProjectClient:
        def get_project(self, owner: str, number: int) -> ProjectInfo:
            project_calls.append((owner, number))
            return _project()

    class _RecordingRepoClient:
        def get_repository(self, full_name: str, *, verify_issues: bool = True) -> RepositoryInfo:
            repo_calls.append(full_name)
            return _repo()

    class _RecordingLM:
        def __call__(self, prompt: str) -> list[str]:
            prompts.append(prompt)
            return ["OK"]

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _RecordingProjectClient())
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _RecordingRepoClient())
    monkeypatch.setattr(cli, "build_lm", lambda settings: _RecordingLM())

    result = _invoke(["check"])

    assert result.exit_code == 0
    assert project_calls == [("OtherOwner", 42)]
    assert repo_calls == ["Other/repo"]
    assert prompts == ["Reply with exactly one word: OK"]


def test_check_reports_missing_configuration(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(
        github_project_token=None,
        github_repo_token=None,
        llm_provider="openrouter",
        openrouter_api_key=None,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    result = _invoke(["check"])

    assert result.exit_code == 2
    assert "GITHUB_PROJECT_TOKEN" in result.stderr
    assert "GITHUB_REPO_TOKEN" in result.stderr
    assert "OPENROUTER_API_KEY" in result.stderr


def test_check_reports_llm_failure_when_github_checks_succeed(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(project=_project()))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(repo=_repo()))
    monkeypatch.setattr(cli, "build_lm", lambda settings: _FailingLM())

    result = _invoke(["check"])

    assert result.exit_code == 1
    assert "GitHub project : OK — 'project-planner' (0 items, 0 fields)" in result.stdout
    assert "GitHub repo    : OK — Afterstone/project-planner (public, 3 open issues/PRs)" in result.stdout
    assert "LLM            : FAILED — RuntimeError: boom" in result.stderr


def test_check_reports_missing_llm_configuration_when_github_checks_succeed(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(llm_provider="openrouter", openrouter_api_key=None)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(project=_project()))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(repo=_repo()))

    result = _invoke(["check"])

    assert result.exit_code == 2
    assert "GitHub project : OK — 'project-planner' (0 items, 0 fields)" in result.stdout
    assert "GitHub repo    : OK — Afterstone/project-planner (public, 3 open issues/PRs)" in result.stdout
    assert "LLM            : not configured —" in result.stderr
    assert "OPENROUTER_API_KEY" in result.stderr


def test_check_reports_project_access_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    error = GitHubAccessError("Resource not accessible by personal access token")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(error=error))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(repo=_repo()))
    monkeypatch.setattr(cli, "build_lm", lambda settings: _FakeLM())

    result = _invoke(["check"])

    assert result.exit_code == 1
    assert "GitHub project : FAILED — Resource not accessible by personal access token" in result.stderr
    assert "Fine-grained PATs cannot access Projects owned by a user account" in result.stderr
    assert "GitHub repo    : OK — Afterstone/project-planner" in result.stdout
    assert "LLM            : OK — OK" in result.stdout


def test_check_reports_repo_access_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    error = GitHubAccessError("GitHub returned HTTP 403: Resource not accessible by personal access token.")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(project=_project()))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(error=error))
    monkeypatch.setattr(cli, "build_lm", lambda settings: _FakeLM())

    result = _invoke(["check"])

    assert result.exit_code == 1
    assert "GitHub project : OK — 'project-planner'" in result.stdout
    assert "GitHub repo    : FAILED — GitHub returned HTTP 403" in result.stderr
    assert "Issues: Read" in result.stderr
    assert "LLM            : OK — OK" in result.stdout


class _FakeService:
    def __init__(self, report: ReviewReport | None = None, error: Exception | None = None) -> None:
        self._report = report
        self._error = error

    def review_backlog(self, *, progress: Callable[[ItemReview], None] | None = None) -> ReviewReport:
        if self._error is not None:
            raise self._error
        assert self._report is not None
        for review in self._report.items:
            if progress is not None:
                progress(review)
        return self._report


def _review(  # noqa: PLR0913
    *,
    title: str = "Add login",
    status: str | None = "Backlog",
    number: int | None = 1,
    well_written: bool = False,
    score: int = 2,
    feedback: str = "Needs acceptance criteria.",
    suggested: str = "Add acceptance criteria.",
) -> ItemReview:
    url = f"https://github.com/Afterstone/project-planner/issues/{number}" if number is not None else ""
    item = ProjectItem(
        id="PVTI_example",
        item_type="ISSUE",
        title=title,
        body="Description body",
        url=url,
        status=status,
        number=number,
        repository="Afterstone/project-planner",
    )
    assessment = QualityAssessment(
        is_well_written=well_written,
        score=score,
        feedback=feedback,
        suggested_description=suggested,
    )
    return ItemReview(item=item, assessment=assessment)


def _report(*items: ItemReview) -> ReviewReport:
    return ReviewReport(project=_project(), columns=("Backlog", "Ready"), items=items)


class _FakeAssembly:
    def __init__(self, service: _FakeService) -> None:
        self._service = service

    def service(self) -> _FakeService:
        return self._service


def _patch_assembly(monkeypatch: pytest.MonkeyPatch, service: _FakeService) -> None:
    monkeypatch.setattr(cli, "ReviewAssembly", lambda settings, *, eager: _FakeAssembly(service))


def test_review_builds_the_assembly_eagerly(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    calls: list[tuple[Settings, bool]] = []

    class _RecordingAssembly:
        def __init__(self, settings_arg: Settings, *, eager: bool) -> None:
            calls.append((settings_arg, eager))

        def service(self) -> _FakeService:
            return _FakeService(report=_report())

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "ReviewAssembly", _RecordingAssembly)

    result = _invoke(["review"])

    assert result.exit_code == 0
    assert calls == [(settings, True)]


def test_review_prints_assessments_and_summary(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    needs_work = _review()
    draft = _review(
        title="Polish docs",
        status="Ready",
        number=None,
        well_written=True,
        score=5,
        feedback="Clear and actionable.",
        suggested="",
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    _patch_assembly(monkeypatch, _FakeService(report=_report(needs_work, draft)))

    result = _invoke(["review"])

    assert result.exit_code == 0
    assert "[Backlog] #1 Add login — NEEDS WORK (2/5)" in result.stdout
    assert "https://github.com/Afterstone/project-planner/issues/1" in result.stdout
    assert "  Feedback: Needs acceptance criteria." in result.stdout
    assert "  Suggested description:" in result.stdout
    assert "    Add acceptance criteria." in result.stdout
    assert "[Ready] draft Polish docs — WELL WRITTEN (5/5)" in result.stdout
    assert "  Feedback: Clear and actionable." in result.stdout
    assert result.stdout.count("Suggested description:") == 1
    assert "Reviewed 2 items in Backlog, Ready: 1 well written, 1 need work." in result.stdout
    assert result.stderr == ""


def test_review_handles_item_without_status(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    review = _review(title="Untitled", status=None, number=None, suggested="")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    _patch_assembly(monkeypatch, _FakeService(report=_report(review)))

    result = _invoke(["review"])

    assert result.exit_code == 0
    assert "[no status] draft Untitled — NEEDS WORK (2/5)" in result.stdout


def test_review_reports_no_items(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    _patch_assembly(monkeypatch, _FakeService(report=_report()))

    result = _invoke(["review"])

    assert result.exit_code == 0
    assert "No items in Backlog, Ready for 'project-planner'." in result.stdout
    assert result.stderr == ""


@pytest.mark.parametrize(
    ("error", "label"),
    [
        (GitHubAuthError("GITHUB_PROJECT_TOKEN is not set."), "GitHub project : not configured"),
        (JudgeRulesError("Invalid YAML in judge rules file."), "Judge rules    : not configured"),
        (LLMConfigError("OPENROUTER_API_KEY is not set."), "LLM            : not configured"),
    ],
)
def test_review_reports_missing_configuration(
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    label: str,
) -> None:
    settings = _settings()

    def _raise(settings: Settings, *, eager: bool) -> _FakeService:
        raise error

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "ReviewAssembly", _raise)

    result = _invoke(["review"])

    assert result.exit_code == 2
    assert label in result.stderr


def test_review_reports_project_access_denied(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    error = GitHubAccessError("Resource not accessible by personal access token")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    _patch_assembly(monkeypatch, _FakeService(error=error))

    result = _invoke(["review"])

    assert result.exit_code == 1
    assert "GitHub project : FAILED — Resource not accessible by personal access token" in result.stderr
    assert "Fine-grained PATs cannot access Projects owned by a user account" in result.stderr


def test_review_reports_llm_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    _patch_assembly(monkeypatch, _FakeService(error=RuntimeError("boom")))

    result = _invoke(["review"])

    assert result.exit_code == 1
    assert "Review failed  : RuntimeError: boom" in result.stderr


def test_rules_lists_active_rules(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        """
rules:
  - id: first-rule
    title: First rule
    instruction: First instruction.
  - id: second-rule
    title: Second rule
    instruction: Second instruction.
    enabled: false
""",
        encoding="utf-8",
    )
    settings = _settings(judge_rules_file=rules_file)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    result = _invoke(["rules"])

    assert result.exit_code == 0
    assert "first-rule" in result.stdout
    assert "[on] First rule" in result.stdout
    assert "[off] Second rule" in result.stdout
    assert "1 enabled of 2" in result.stdout
    assert result.stderr == ""


def test_rules_reports_invalid_rules_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text("rules: [\n", encoding="utf-8")
    settings = _settings(judge_rules_file=rules_file)
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    result = _invoke(["rules"])

    assert result.exit_code == 2
    assert "Judge rules    : FAILED" in result.stderr


def test_no_command_prints_help() -> None:
    result = _invoke([])

    assert result.exit_code == 0
    assert "Usage: project-planner" in result.stdout
    assert "check" in result.stdout
    assert "review" in result.stdout
    assert "rules" in result.stdout
    assert "serve" in result.stdout


@pytest.mark.parametrize(
    ("argv", "expected_host", "expected_port"),
    [
        (["serve"], "127.0.0.1", 8000),
        (["serve", "--host", "0.0.0.0", "--port", "9001"], "0.0.0.0", 9001),
    ],
)
def test_serve_starts_uvicorn_with_the_web_app(
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    expected_host: str,
    expected_port: int,
) -> None:
    settings = _settings()
    calls: list[dict[str, object]] = []

    def _fake_run(app: object, *, host: str, port: int, **kwargs: object) -> None:
        calls.append({"app": app, "host": host, "port": port, **kwargs})

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    result = _invoke(argv)

    assert result.exit_code == 0
    assert f"http://{expected_host}:{expected_port}" in result.stdout
    assert len(calls) == 1
    assert calls[0]["host"] == expected_host
    assert calls[0]["port"] == expected_port
    app = calls[0]["app"]
    assert isinstance(app, FastAPI)
    assert app.title == "project-planner"
    assert "reload" not in calls[0]


@pytest.mark.parametrize("argv", [["serve", "--dev"], ["serve"]])
def test_serve_dev_mode_enables_hot_reload(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    settings = _settings(environment="development")
    calls: list[dict[str, object]] = []

    def _fake_run(app: object, *, host: str, port: int, **kwargs: object) -> None:
        calls.append({"app": app, "host": host, "port": port, **kwargs})

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    result = _invoke(argv)

    assert result.exit_code == 0
    assert calls[0]["app"] == "project_planner.web:create_app"
    assert calls[0]["factory"] is True
    assert calls[0]["reload"] is True


@pytest.mark.parametrize(
    "argv",
    [
        ["serve", "--production"],
        ["serve", "--no-reload"],
    ],
)
def test_serve_production_mode_disables_hot_reload(monkeypatch: pytest.MonkeyPatch, argv: list[str]) -> None:
    settings = _settings()
    calls: list[dict[str, object]] = []

    def _fake_run(app: object, *, host: str, port: int, **kwargs: object) -> None:
        calls.append({"app": app, "host": host, "port": port, **kwargs})

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    result = _invoke(argv)

    assert result.exit_code == 0
    assert len(calls) == 1
    assert isinstance(calls[0]["app"], FastAPI)
    assert "reload" not in calls[0]


def test_serve_production_environment_disables_hot_reload(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(environment="production")
    calls: list[dict[str, object]] = []

    def _fake_run(app: object, *, host: str, port: int, **kwargs: object) -> None:
        calls.append({"app": app, "host": host, "port": port, **kwargs})

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    result = _invoke(["serve"])

    assert result.exit_code == 0
    assert len(calls) == 1
    assert isinstance(calls[0]["app"], FastAPI)
    assert "reload" not in calls[0]


def test_serve_dev_flag_overrides_production_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = _settings(environment="production")
    calls: list[dict[str, object]] = []

    def _fake_run(app: object, *, host: str, port: int, **kwargs: object) -> None:
        calls.append({"app": app, "host": host, "port": port, **kwargs})

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(uvicorn, "run", _fake_run)

    result = _invoke(["serve", "--dev"])

    assert result.exit_code == 0
    assert calls[0]["reload"] is True


def test_serve_rejects_invalid_port() -> None:
    result = _invoke(["serve", "--port", "70000"])

    assert result.exit_code == 2
    assert "Invalid value for '--port'" in result.stderr


def test_command_help_describes_options() -> None:
    result = _invoke(["check", "--help"])

    assert result.exit_code == 0
    assert "--offline" in result.stdout
    assert "Show configuration and verify GitHub and LLM access." in result.stdout
