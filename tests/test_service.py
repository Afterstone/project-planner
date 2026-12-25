"""Tests for the shared backlog review service."""

from __future__ import annotations

from pathlib import Path

import dspy
import pytest

import project_planner.reviewers as reviewers_module
from project_planner.config import Settings
from project_planner.github import GitHubAuthError, ProjectInfo, ProjectItem
from project_planner.judge_rules import JudgeRulesError
from project_planner.quality import QualityAssessment
from project_planner.refinement import ConversationMessage, RefinementError, RefinementResult, RefinementStatus
from project_planner.service import BacklogService, service_from_settings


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
        well_written = "good" in title
        return QualityAssessment(
            is_well_written=well_written,
            score=4 if well_written else 2,
            feedback="Looks good." if well_written else "Needs acceptance criteria.",
            suggested_description="" if well_written else "Add acceptance criteria.",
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


def _service(
    items: list[ProjectItem],
    *,
    columns: tuple[str, ...] = ("Backlog", "Ready"),
) -> tuple[BacklogService, _FakeProjectClient, _FakeJudge]:
    client = _FakeProjectClient(_project(), items)
    judge = _FakeJudge()
    return BacklogService(client, judge, owner="Afterstone", number=11, columns=columns), client, judge


def test_get_project_delegates_to_project_client() -> None:
    service, client, _ = _service([])

    project = service.get_project()

    assert project == _project()
    assert client.project_calls == [("Afterstone", 11)]


def test_review_backlog_reports_start_before_the_first_review() -> None:
    items = [_item("1", "A good item", "Backlog"), _item("2", "A vague item", "Ready")]
    service, _, judge = _service(items)
    started: list[tuple[str, tuple[str, ...], int]] = []

    report = service.review_backlog(
        on_start=lambda project, start_items: started.append((project.title, tuple(item.id for item in start_items), len(judge.calls)))
    )

    assert started == [("project-planner", ("1", "2"), 0)]
    assert [review.item.id for review in report.items] == ["1", "2"]
    assert len(judge.calls) == 2


def test_list_backlog_items_fetches_every_item_and_filters_columns() -> None:
    items = [
        _item("1", "Backlog item", "Backlog"),
        _item("2", "In progress item", "In progress"),
        _item("3", "Ready item", "ready"),
        _item("4", "Done item", "Done"),
        _item("5", "No status item", None),
    ]
    service, client, _ = _service(items)

    result = service.list_backlog_items()

    assert [item.id for item in result] == ["1", "3"]
    assert client.item_calls == [{"owner": "Afterstone", "number": 11, "page_size": 100, "status_field": "Status"}]


def test_list_backlog_items_honors_custom_columns() -> None:
    items = [_item("1", "Backlog item", "Backlog"), _item("3", "Ready item", "Ready")]
    service, _, _ = _service(items, columns=("Ready",))

    result = service.list_backlog_items()

    assert [item.id for item in result] == ["3"]


def test_review_backlog_reviews_each_item_description_and_streams_progress() -> None:
    items = [
        _item("1", "A good item", "Backlog", body="Clear description with acceptance criteria."),
        _item("2", "A vague item", "Ready", body="Do the thing."),
        _item("3", "Done item", "Done", body="Ignore me."),
    ]
    service, client, judge = _service(items)
    progress: list[str] = []

    report = service.review_backlog(progress=lambda review: progress.append(review.item.id))

    assert client.project_calls == [("Afterstone", 11)]
    assert report.project == _project()
    assert report.columns == ("Backlog", "Ready")
    assert [review.item.id for review in report.items] == ["1", "2"]
    assert [review.assessment.is_well_written for review in report.items] == [True, False]
    assert report.well_written_count == 1
    assert report.needs_work_count == 1
    assert progress == ["1", "2"]
    assert judge.calls == [
        {"title": "A good item", "description": "Clear description with acceptance criteria."},
        {"title": "A vague item", "description": "Do the thing."},
    ]


def test_review_backlog_with_no_matching_items() -> None:
    service, _, judge = _service([_item("1", "Done item", "Done")])

    report = service.review_backlog()

    assert report.items == ()
    assert report.well_written_count == 0
    assert report.needs_work_count == 0
    assert judge.calls == []


def test_review_item_reviews_a_single_item() -> None:
    service, _, judge = _service([])
    item = _item("7", "A good item", "Backlog", body="Body text")

    review = service.review_item(item)

    assert review.item == item
    assert review.assessment.is_well_written is True
    assert judge.calls == [{"title": "A good item", "description": "Body text"}]


def test_service_from_settings_uses_configured_board(monkeypatch: pytest.MonkeyPatch) -> None:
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

    monkeypatch.setattr("project_planner.service.project_client_from_settings", _fake_project_client)

    service = service_from_settings(settings, judge=_FakeJudge())
    items = service.list_backlog_items()

    assert built_settings == [settings]
    assert [item.id for item in items] == ["1"]
    assert fake_client.item_calls == [{"owner": "OtherOwner", "number": 42, "page_size": 100, "status_field": "Status"}]


def test_service_from_settings_builds_lm_judge_when_not_injected(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_example",
        llm_provider="lmstudio",
        lmstudio_model="qwen/qwen3-8b",
    )
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.service.project_client_from_settings", lambda settings: fake_client)

    service = service_from_settings(settings)

    assert isinstance(service, BacklogService)
    assert service.owner == "Afterstone"
    assert service.number == 11


def test_service_from_settings_builds_shared_reviewers_eagerly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text(
        "rules:\n  - id: custom\n    title: Custom\n    instruction: Check custom.\n",
        encoding="utf-8",
    )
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
    built_settings: list[Settings] = []

    def _fake_build_lm(settings_arg: Settings) -> object:
        built_settings.append(settings_arg)
        return sentinel_lm

    monkeypatch.setattr("project_planner.service.project_client_from_settings", lambda settings: fake_client)
    monkeypatch.setattr(reviewers_module, "build_lm", _fake_build_lm)

    service = service_from_settings(settings)
    assert built_settings == [settings]

    rules_file.write_text(
        "rules:\n  - id: changed\n    title: Changed\n    instruction: Changed instruction.\n",
        encoding="utf-8",
    )
    item = _item("7", "A good item", "Backlog", body="Body text")
    review = service.review_item(item)
    refinement = service.refine_item(item, (ConversationMessage(role="user", content="Clarify the goal."),))

    assert built_settings == [settings]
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


def test_service_from_settings_checks_rules_before_missing_llm_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr("project_planner.service.project_client_from_settings", lambda settings: fake_client)

    with pytest.raises(JudgeRulesError, match="Invalid YAML"):
        service_from_settings(settings)


def test_service_from_settings_judge_injection_bypasses_the_assembly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    missing_rules = tmp_path / "missing-rules.yaml"
    settings = Settings(_env_file=None, github_project_token="ghp_example", judge_rules_file=missing_rules)
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.service.project_client_from_settings", lambda settings: fake_client)
    judge = _FakeJudge()

    service = service_from_settings(settings, judge=judge)
    review = service.review_item(_item("7", "A good item", "Backlog", body="Body text"))

    assert review.assessment.is_well_written is True
    assert judge.calls == [{"title": "A good item", "description": "Body text"}]
    with pytest.raises(RefinementError, match="not configured"):
        service.refine_item(_item("7", "A good item", "Backlog"), (ConversationMessage(role="user", content="Clarify."),))


def test_service_from_settings_accepts_refiner_override(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, github_project_token="ghp_example")
    fake_client = _FakeProjectClient(_project(), [])
    monkeypatch.setattr("project_planner.service.project_client_from_settings", lambda settings: fake_client)
    refiner = _FakeRefiner()

    service = service_from_settings(settings, judge=_FakeJudge(), refiner=refiner)
    item = _item("7", "Vague item", "Backlog", body="Body text")
    messages = (ConversationMessage(role="user", content="Clarify the goal."),)
    result = service.refine_item(item, messages)

    assert result.message == "What should happen on timeout?"
    assert refiner.calls == [{"title": "Vague item", "description": "Body text", "messages": messages}]


def test_service_from_settings_reports_invalid_rules_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
    monkeypatch.setattr("project_planner.service.project_client_from_settings", lambda settings: fake_client)

    with pytest.raises(JudgeRulesError, match="Invalid YAML"):
        service_from_settings(settings)


def test_service_from_settings_requires_project_token() -> None:
    settings = Settings(_env_file=None, github_project_token=None)

    with pytest.raises(GitHubAuthError, match="GITHUB_PROJECT_TOKEN"):
        service_from_settings(settings, judge=_FakeJudge())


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


def test_refine_item_delegates_to_configured_refiner() -> None:
    refiner = _FakeRefiner()
    client = _FakeProjectClient(_project(), [])
    service = BacklogService(client, _FakeJudge(), owner="Afterstone", number=11, refiner=refiner)
    item = _item("7", "Vague item", "Backlog", body="Body text")
    messages = (
        ConversationMessage(role="assistant", content="What is the goal?"),
        ConversationMessage(role="user", content="Reduce checkout failures."),
    )

    result = service.refine_item(item, messages)

    assert result.message == "What should happen on timeout?"
    assert refiner.calls == [{"title": "Vague item", "description": "Body text", "messages": messages}]


def test_refine_item_requires_a_refiner() -> None:
    service, _, _ = _service([])

    with pytest.raises(RefinementError, match="not configured"):
        service.refine_item(
            _item("7", "Item", "Backlog"),
            (ConversationMessage(role="user", content="Clarify the goal."),),
        )
