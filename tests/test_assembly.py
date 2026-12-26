"""Tests for the single composition seam that wires settings into a BacklogService."""

from __future__ import annotations

from pathlib import Path

import dspy
import pytest

import project_planner.reviewers as reviewers_module
from project_planner.assembly import ReviewAssembly
from project_planner.config import Settings
from project_planner.github import GitHubAuthError, ProjectInfo, ProjectItem
from project_planner.judge_rules import JudgeRulesError
from project_planner.llm import LLMConfigError
from project_planner.quality import QualityAssessment
from project_planner.refinement import ConversationMessage, RefinementError, RefinementResult, RefinementStatus


class _DspyBoundary:
    """Records DSPy predictions and LM contexts so real reviewers run without network calls."""

    def __init__(self) -> None:
        self.signatures: list[dspy.Signature] = []
        self.contexts: list[dict[str, object]] = []
        self.predictor_calls: list[dict[str, object]] = []


def _stub_dspy(monkeypatch: pytest.MonkeyPatch) -> _DspyBoundary:
    boundary = _DspyBoundary()

    class _FakePredict:
        def __init__(self, signature: dspy.Signature) -> None:
            boundary.signatures.append(signature)

        def __call__(self, **kwargs: object) -> object:
            boundary.predictor_calls.append(kwargs)
            if "conversation" in kwargs:
                return dspy.Prediction(
                    reply="What should happen next?",
                    score=8,
                    is_ready=True,
                    open_questions="",
                    suggested_description="Refined description.",
                )
            return dspy.Prediction(is_well_written=True, score=4, feedback="Clear.", suggested_description="")

    class _RecordingContext:
        def __init__(self, **kwargs: object) -> None:
            boundary.contexts.append(kwargs)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    monkeypatch.setattr(dspy, "Predict", _FakePredict)
    monkeypatch.setattr(dspy, "context", _RecordingContext)
    return boundary


class _FakeProjectClient:
    def __init__(self, project: ProjectInfo, items: list[ProjectItem]) -> None:
        self._project = project
        self._items = items
        self.project_calls: list[tuple[str, int]] = []
        self.item_calls: list[dict[str, object]] = []

    def get_project(self, owner: str, number: int) -> ProjectInfo:
        self.project_calls.append((owner, number))
        return self._project

    def get_project_items(
        self,
        owner: str,
        number: int,
        *,
        page_size: int = 100,
        status_field: str = "Status",
    ) -> tuple[ProjectItem, ...]:
        self.item_calls.append({"owner": owner, "number": number, "page_size": page_size, "status_field": status_field})
        return tuple(self._items)


class _FakeJudge:
    def __init__(self) -> None:
        self.calls: list[dict[str, str]] = []

    def judge(self, *, title: str, description: str) -> QualityAssessment:
        self.calls.append({"title": title, "description": description})
        return QualityAssessment(is_well_written=True, score=4, feedback="Looks good.", suggested_description="")


class _FakeRefiner:
    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []

    def refine(
        self,
        *,
        title: str,
        description: str,
        messages: tuple[ConversationMessage, ...],
    ) -> RefinementResult:
        self.calls.append({"title": title, "description": description, "messages": tuple(messages)})
        return RefinementResult(
            message="What should happen on timeout?",
            status=RefinementStatus(
                is_ready=False,
                score=3,
                open_questions=("What should happen on timeout?",),
                suggested_description="Updated description.",
            ),
        )


def _project() -> ProjectInfo:
    return ProjectInfo(
        id="PVT_example",
        title="project-planner",
        url="https://github.com/users/Afterstone/projects/11",
        public=False,
        closed=False,
        owner_login="Afterstone",
        owner_type="User",
        item_count=4,
        fields=(),
    )


def _item(item_id: str, title: str, status: str | None, body: str = "Description") -> ProjectItem:
    return ProjectItem(
        id=item_id,
        item_type="ISSUE",
        title=title,
        body=body,
        url=f"https://github.com/Afterstone/project-planner/issues/{item_id}",
        status=status,
        number=int(item_id) if item_id.isdigit() else None,
        repository="Afterstone/project-planner",
    )


def _write_rules(path: Path, *, rule_id: str = "clear-goal", instruction: str = "State the goal clearly.") -> Path:
    path.write_text(f"rules:\n  - id: {rule_id}\n    title: Rule {rule_id}\n    instruction: {instruction}\n", encoding="utf-8")
    return path


def test_assembly_services_configured_board(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_example",
        github_project_owner="OtherOwner",
        github_project_number=42,
    )
    fake_client = _FakeProjectClient(_project(), [_item("1", "Backlog item", "Backlog")])
    built_settings: list[Settings] = []

    def _fake_project_client(settings_arg: Settings | None = None) -> _FakeProjectClient:
        assert settings_arg is not None
        built_settings.append(settings_arg)
        return fake_client

    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", _fake_project_client)

    service = ReviewAssembly(settings, eager=False, judge=_FakeJudge()).service()
    items = service.list_backlog_items()

    assert built_settings == [settings]
    assert [item.id for item in items] == ["1"]
    assert fake_client.item_calls == [{"owner": "OtherOwner", "number": 42, "page_size": 100, "status_field": "Status"}]


def test_lazy_assembly_defers_and_shares_one_reviewer_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    rules_file = _write_rules(tmp_path / "rules.yaml")
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_example",
        llm_provider="lmstudio",
        lmstudio_model="qwen/qwen3-8b",
        judge_rules_file=rules_file,
    )
    fake_client = _FakeProjectClient(_project(), [])
    built_settings: list[Settings] = []
    sentinel_lm = object()

    def _fake_build_lm(settings_arg: Settings) -> object:
        built_settings.append(settings_arg)
        return sentinel_lm

    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", lambda settings: fake_client)
    monkeypatch.setattr(reviewers_module, "build_lm", _fake_build_lm)
    assembly = ReviewAssembly(settings, eager=False)

    assert built_settings == []
    first = assembly.service()
    second = assembly.service()
    assert built_settings == []

    item = _item("7", "A good item", "Backlog", body="Body text")
    review = first.review_item(item)
    messages = (ConversationMessage(role="user", content="Clarify the goal."),)
    refinement = second.refine_item(item, messages)

    assert built_settings == [settings]
    assert review.assessment.is_well_written is True
    assert refinement.status.is_ready is True
    assert boundary.contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]
    assert len(boundary.signatures) == 2
    assert boundary.predictor_calls == [
        {"title": "A good item", "description": "Body text"},
        {
            "title": "A good item",
            "description": "Body text",
            "conversation": "Reviewer: Clarify the goal.",
        },
    ]


def test_eager_assembly_validates_and_builds_shared_reviewers_before_use(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    rules_file = _write_rules(tmp_path / "rules.yaml", rule_id="custom", instruction="Check custom.")
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_example",
        github_project_owner="OtherOwner",
        github_project_number=42,
        llm_provider="lmstudio",
        lmstudio_model="qwen/qwen3-8b",
        judge_rules_file=rules_file,
    )
    fake_client = _FakeProjectClient(_project(), [])
    sentinel_lm = object()
    events: list[str] = []

    def _fake_project_client(settings_arg: Settings | None = None) -> _FakeProjectClient:
        assert settings_arg == settings
        events.append("project")
        return fake_client

    def _fake_build_lm(settings_arg: Settings) -> object:
        assert settings_arg == settings
        events.append("lm")
        return sentinel_lm

    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", _fake_project_client)
    monkeypatch.setattr(reviewers_module, "build_lm", _fake_build_lm)

    assembly = ReviewAssembly(settings, eager=True)
    assert events == ["project", "lm"]

    rules_file.write_text(
        "rules:\n  - id: changed\n    title: Changed\n    instruction: Changed instruction.\n",
        encoding="utf-8",
    )
    service = assembly.service()
    assert events == ["project", "lm"]

    item = _item("7", "A good item", "Backlog", body="Body text")
    review = service.review_item(item)
    refinement = service.refine_item(item, (ConversationMessage(role="user", content="Clarify the goal."),))

    assert events == ["project", "lm"]
    assert review.item == item
    assert review.assessment.is_well_written is True
    assert refinement.status.is_ready is True
    assert boundary.contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]
    assert len(boundary.signatures) == 2
    assert all("Check custom." in signature.instructions for signature in boundary.signatures)
    assert all("Changed instruction." not in signature.instructions for signature in boundary.signatures)
    assert boundary.predictor_calls == [
        {"title": "A good item", "description": "Body text"},
        {
            "title": "A good item",
            "description": "Body text",
            "conversation": "Reviewer: Clarify the goal.",
        },
    ]


def test_lazy_assembly_builds_a_project_client_per_service_call(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, github_project_token="ghp_example")
    fake_client = _FakeProjectClient(_project(), [])
    built: list[Settings] = []

    def _fake_project_client(settings_arg: Settings | None = None) -> _FakeProjectClient:
        assert settings_arg is not None
        built.append(settings_arg)
        return fake_client

    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", _fake_project_client)
    assembly = ReviewAssembly(settings, eager=False, judge=_FakeJudge())

    assembly.service()
    assembly.service()

    assert built == [settings, settings]


def test_eager_assembly_checks_rules_before_missing_llm_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text("rules: [\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_example",
        judge_rules_file=rules_file,
        llm_provider="openrouter",
        openrouter_api_key=None,
        openrouter_model="anthropic/claude-sonnet-5.6",
    )
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", lambda settings: fake_client)

    with pytest.raises(JudgeRulesError, match="Invalid YAML"):
        ReviewAssembly(settings, eager=True)


def test_eager_assembly_reports_invalid_rules_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text("rules: [\n", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_example",
        judge_rules_file=rules_file,
        llm_provider="lmstudio",
        lmstudio_model="qwen/qwen3-8b",
    )
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", lambda settings: fake_client)

    with pytest.raises(JudgeRulesError, match="Invalid YAML"):
        ReviewAssembly(settings, eager=True)


def test_eager_assembly_judge_injection_bypasses_the_assembly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing_rules = tmp_path / "missing-rules.yaml"
    settings = Settings(_env_file=None, github_project_token="ghp_example", judge_rules_file=missing_rules)
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", lambda settings: fake_client)
    judge = _FakeJudge()

    service = ReviewAssembly(settings, eager=True, judge=judge).service()
    review = service.review_item(_item("7", "A good item", "Backlog", body="Body text"))

    assert review.assessment.is_well_written is True
    assert judge.calls == [{"title": "A good item", "description": "Body text"}]
    with pytest.raises(RefinementError, match="not configured"):
        service.refine_item(_item("7", "A good item", "Backlog"), (ConversationMessage(role="user", content="Clarify."),))


def test_assembly_accepts_refiner_override(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, github_project_token="ghp_example")
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", lambda settings: fake_client)
    refiner = _FakeRefiner()

    service = ReviewAssembly(settings, eager=True, judge=_FakeJudge(), refiner=refiner).service()
    item = _item("7", "Vague item", "Backlog", body="Body text")
    messages = (ConversationMessage(role="user", content="Clarify the goal."),)
    result = service.refine_item(item, messages)

    assert result.message == "What should happen on timeout?"
    assert refiner.calls == [{"title": "Vague item", "description": "Body text", "messages": messages}]


def test_eager_assembly_requires_project_token() -> None:
    settings = Settings(_env_file=None, github_project_token=None)

    with pytest.raises(GitHubAuthError, match="GITHUB_PROJECT_TOKEN"):
        ReviewAssembly(settings, eager=True, judge=_FakeJudge())


def test_lazy_assembly_defers_missing_project_token_to_service() -> None:
    settings = Settings(_env_file=None, github_project_token=None)
    assembly = ReviewAssembly(settings, eager=False, judge=_FakeJudge())

    with pytest.raises(GitHubAuthError, match="GITHUB_PROJECT_TOKEN"):
        assembly.service()


def test_eager_assembly_defers_missing_llm_config_only_until_construction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rules_file = _write_rules(tmp_path / "rules.yaml")
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_example",
        llm_provider="openrouter",
        openrouter_api_key=None,
        openrouter_model="anthropic/claude-sonnet-5.6",
        judge_rules_file=rules_file,
    )
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.assembly.project_client_from_settings", lambda settings: fake_client)

    with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
        ReviewAssembly(settings, eager=True)
