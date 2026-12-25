"""Tests for the project-planner command line."""

from __future__ import annotations

import pytest

from project_planner import cli
from project_planner.config import Settings
from project_planner.github import GitHubAccessError, ProjectInfo, RepositoryInfo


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


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    cli.main([])

    output = capsys.readouterr().out
    assert "usage: project-planner" in output
    assert "check" in output
