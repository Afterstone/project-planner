"""Tests for the project-planner command line."""

from __future__ import annotations

from collections.abc import Callable

import pytest

from project_planner import cli
from project_planner.config import Settings
from project_planner.github import GitHubAccessError, GitHubAuthError, ProjectInfo, ProjectItem, RepositoryInfo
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


def _exit_code(argv: list[str]) -> int:
    with pytest.raises(SystemExit) as exc_info:
        cli.main(argv)
    assert isinstance(exc_info.value.code, int)
    return exc_info.value.code


def test_check_offline_prints_summary(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = Settings(_env_file=None, llm_provider="lmstudio", lmstudio_model="qwen/qwen3-8b")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    assert _exit_code(["check", "--offline"]) == 0

    output = capsys.readouterr().out
    assert "Board          : Afterstone #11" in output
    assert "Repo           : Afterstone/project-planner" in output
    assert "GitHub tokens  : project=not set, repo=not set" in output
    assert "lmstudio model=qwen/qwen3-8b" in output


def test_check_success_reports_project_repo_and_llm(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(project=_project()))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(repo=_repo()))
    monkeypatch.setattr(cli, "build_lm", lambda settings: _FakeLM())

    assert _exit_code(["check"]) == 0

    captured = capsys.readouterr()
    assert "GitHub tokens  : project=set, repo=set" in captured.out
    assert "GitHub project : OK — 'project-planner' (0 items, 0 fields)" in captured.out
    assert "GitHub repo    : OK — Afterstone/project-planner (public, 3 open issues/PRs)" in captured.out
    assert "LLM            : OK — OK" in captured.out
    assert captured.err == ""


def test_check_reports_missing_configuration(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings(
        github_project_token=None,
        github_repo_token=None,
        llm_provider="openrouter",
        openrouter_api_key=None,
    )
    monkeypatch.setattr(cli, "get_settings", lambda: settings)

    assert _exit_code(["check"]) == 2

    captured = capsys.readouterr()
    assert "GITHUB_PROJECT_TOKEN" in captured.err
    assert "GITHUB_REPO_TOKEN" in captured.err
    assert "OPENROUTER_API_KEY" in captured.err


def test_check_reports_project_access_denied(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings()
    error = GitHubAccessError("Resource not accessible by personal access token")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(error=error))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(repo=_repo()))
    monkeypatch.setattr(cli, "build_lm", lambda settings: _FakeLM())

    assert _exit_code(["check"]) == 1

    captured = capsys.readouterr()
    assert "GitHub project : FAILED — Resource not accessible by personal access token" in captured.err
    assert "Fine-grained PATs cannot access Projects owned by a user account" in captured.err
    assert "GitHub repo    : OK — Afterstone/project-planner" in captured.out
    assert "LLM            : OK — OK" in captured.out


def test_check_reports_repo_access_denied(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings()
    error = GitHubAccessError("GitHub returned HTTP 403: Resource not accessible by personal access token.")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "project_client_from_settings", lambda settings: _FakeProjectClient(project=_project()))
    monkeypatch.setattr(cli, "repo_client_from_settings", lambda settings: _FakeRepoClient(error=error))
    monkeypatch.setattr(cli, "build_lm", lambda settings: _FakeLM())

    assert _exit_code(["check"]) == 1

    captured = capsys.readouterr()
    assert "GitHub project : OK — 'project-planner'" in captured.out
    assert "GitHub repo    : FAILED — GitHub returned HTTP 403" in captured.err
    assert "Issues: Read" in captured.err
    assert "LLM            : OK — OK" in captured.out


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


def test_review_prints_assessments_and_summary(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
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
    monkeypatch.setattr(cli, "service_from_settings", lambda settings: _FakeService(report=_report(needs_work, draft)))

    assert _exit_code(["review"]) == 0

    captured = capsys.readouterr()
    assert "[Backlog] #1 Add login — NEEDS WORK (2/5)" in captured.out
    assert "https://github.com/Afterstone/project-planner/issues/1" in captured.out
    assert "  Feedback: Needs acceptance criteria." in captured.out
    assert "  Suggested description:" in captured.out
    assert "    Add acceptance criteria." in captured.out
    assert "[Ready] draft Polish docs — WELL WRITTEN (5/5)" in captured.out
    assert "  Feedback: Clear and actionable." in captured.out
    assert captured.out.count("Suggested description:") == 1
    assert "Reviewed 2 items in Backlog, Ready: 1 well written, 1 need work." in captured.out
    assert captured.err == ""


def test_review_handles_item_without_status(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings()
    review = _review(title="Untitled", status=None, number=None, suggested="")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "service_from_settings", lambda settings: _FakeService(report=_report(review)))

    assert _exit_code(["review"]) == 0

    assert "[no status] draft Untitled — NEEDS WORK (2/5)" in capsys.readouterr().out


def test_review_reports_no_items(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "service_from_settings", lambda settings: _FakeService(report=_report()))

    assert _exit_code(["review"]) == 0

    captured = capsys.readouterr()
    assert "No items in Backlog, Ready for 'project-planner'." in captured.out
    assert captured.err == ""


@pytest.mark.parametrize(
    ("error", "label"),
    [
        (GitHubAuthError("GITHUB_PROJECT_TOKEN is not set."), "GitHub project : not configured"),
        (LLMConfigError("OPENROUTER_API_KEY is not set."), "LLM            : not configured"),
    ],
)
def test_review_reports_missing_configuration(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    error: Exception,
    label: str,
) -> None:
    settings = _settings()

    def _raise(settings: Settings) -> _FakeService:
        raise error

    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "service_from_settings", _raise)

    assert _exit_code(["review"]) == 2

    assert label in capsys.readouterr().err


def test_review_reports_project_access_denied(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings()
    error = GitHubAccessError("Resource not accessible by personal access token")
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "service_from_settings", lambda settings: _FakeService(error=error))

    assert _exit_code(["review"]) == 1

    captured = capsys.readouterr()
    assert "GitHub project : FAILED — Resource not accessible by personal access token" in captured.err
    assert "Fine-grained PATs cannot access Projects owned by a user account" in captured.err


def test_review_reports_llm_failure(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    settings = _settings()
    monkeypatch.setattr(cli, "get_settings", lambda: settings)
    monkeypatch.setattr(cli, "service_from_settings", lambda settings: _FakeService(error=RuntimeError("boom")))

    assert _exit_code(["review"]) == 1

    assert "Review failed  : RuntimeError: boom" in capsys.readouterr().err


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main([])

    output = capsys.readouterr().out
    assert "usage: project-planner" in output
    assert "check" in output
    assert "review" in output
