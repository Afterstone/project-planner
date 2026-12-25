"""Tests for the lazily assembled, shared LLM reviewers."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import dspy
import pytest

import project_planner.reviewers as reviewers_module
from project_planner.config import Settings
from project_planner.judge_rules import RuleFileError
from project_planner.llm import LLMConfigError
from project_planner.quality import QualityAssessment
from project_planner.refinement import RefinementResult, RefinementStatus, format_conversation
from project_planner.reviewers import LLMReviewers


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
            return dspy.Prediction(
                is_well_written=True,
                score=4,
                feedback="Clear.",
                suggested_description="",
            )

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


def _settings(**overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "github_project_token": "ghp_example",
        "llm_provider": "lmstudio",
        "lmstudio_model": "qwen/qwen3-8b",
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _write_rules(path: Path, *, rule_id: str, instruction: str) -> Path:
    path.write_text(
        f"rules:\n  - id: {rule_id}\n    title: Rule {rule_id}\n    instruction: {instruction}\n",
        encoding="utf-8",
    )
    return path


def test_quality_judge_handle_builds_lazily_and_reuses_the_build(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    built_settings: list[Settings] = []
    sentinel_lm = object()

    def _fake_build_lm(settings: Settings) -> object:
        built_settings.append(settings)
        return sentinel_lm

    monkeypatch.setattr(reviewers_module, "build_lm", _fake_build_lm)
    rules_file = _write_rules(tmp_path / "rules.yaml", rule_id="clear-goal", instruction="State the goal clearly.")
    settings = _settings(judge_rules_file=rules_file)

    reviewers = LLMReviewers(settings)
    judge = reviewers.quality_judge
    assert built_settings == []

    first = judge.judge(title="Add login", description="Users need to log in.")
    second = judge.judge(title="Add login", description="Users need to log in.")

    assert first == QualityAssessment(is_well_written=True, score=4, feedback="Clear.", suggested_description="")
    assert second == first
    assert built_settings == [settings]
    assert boundary.contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]
    assert len(boundary.signatures) == 2
    assert all("State the goal clearly." in signature.instructions for signature in boundary.signatures)
    assert boundary.predictor_calls == [
        {"title": "Add login", "description": "Users need to log in."},
        {"title": "Add login", "description": "Users need to log in."},
    ]


def test_refiner_shares_the_judges_lm_and_rule_snapshot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    built_settings: list[Settings] = []
    sentinel_lm = object()

    def _fake_build_lm(settings: Settings) -> object:
        built_settings.append(settings)
        return sentinel_lm

    monkeypatch.setattr(reviewers_module, "build_lm", _fake_build_lm)
    rules_file = _write_rules(tmp_path / "rules.yaml", rule_id="first-rule", instruction="First instruction.")
    settings = _settings(judge_rules_file=rules_file)

    reviewers = LLMReviewers(settings)
    reviewers.quality_judge.judge(title="Add login", description="Users need to log in.")
    _write_rules(rules_file, rule_id="second-rule", instruction="Second instruction.")

    result = reviewers.item_refiner.refine(title="Add login", description="Users need to log in.", messages=[])

    assert result == RefinementResult(
        message="What should happen next?",
        status=RefinementStatus(
            is_ready=True,
            score=8,
            open_questions=(),
            suggested_description="Refined description.",
        ),
    )
    assert built_settings == [settings]
    assert boundary.contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]
    assert len(boundary.signatures) == 2
    assert all("First instruction." in signature.instructions for signature in boundary.signatures)
    assert all("Second instruction." not in signature.instructions for signature in boundary.signatures)
    assert boundary.predictor_calls == [
        {"title": "Add login", "description": "Users need to log in."},
        {
            "title": "Add login",
            "description": "Users need to log in.",
            "conversation": format_conversation([]),
        },
    ]


def test_ensure_builds_eagerly_and_is_idempotent(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    built_settings: list[Settings] = []
    sentinel_lm = object()

    def _fake_build_lm(settings: Settings) -> object:
        built_settings.append(settings)
        return sentinel_lm

    monkeypatch.setattr(reviewers_module, "build_lm", _fake_build_lm)
    rules_file = _write_rules(tmp_path / "rules.yaml", rule_id="clear-goal", instruction="State the goal clearly.")
    settings = _settings(judge_rules_file=rules_file)

    reviewers = LLMReviewers(settings)
    assert built_settings == []

    reviewers.ensure()
    reviewers.ensure()

    assert built_settings == [settings]
    reviewers.quality_judge.judge(title="Add login", description="Users need to log in.")
    reviewers.item_refiner.refine(title="Add login", description="Users need to log in.", messages=[])
    assert built_settings == [settings]
    assert boundary.contexts == [{"lm": sentinel_lm}, {"lm": sentinel_lm}]


def test_invalid_rules_fail_before_the_lm_is_built(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[Settings] = []

    def _recording_build_lm(settings: Settings) -> object:
        built.append(settings)
        return object()

    monkeypatch.setattr(reviewers_module, "build_lm", _recording_build_lm)
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text("rules: [\n", encoding="utf-8")
    reviewers = LLMReviewers(_settings(judge_rules_file=rules_file))

    with pytest.raises(RuleFileError, match="Invalid YAML"):
        reviewers.ensure()

    assert built == []


def test_rules_error_wins_when_llm_config_is_also_missing(tmp_path: Path) -> None:
    rules_file = tmp_path / "rules.yaml"
    rules_file.write_text("rules: [\n", encoding="utf-8")
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key=None,
        openrouter_model="anthropic/claude-sonnet-5.6",
        judge_rules_file=rules_file,
    )
    reviewers = LLMReviewers(settings)

    with pytest.raises(RuleFileError, match="Invalid YAML"):
        reviewers.ensure()


def test_missing_llm_config_fails_after_the_rules_validate(tmp_path: Path) -> None:
    rules_file = _write_rules(tmp_path / "rules.yaml", rule_id="clear-goal", instruction="State the goal clearly.")
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key=None,
        openrouter_model="anthropic/claude-sonnet-5.6",
        judge_rules_file=rules_file,
    )
    reviewers = LLMReviewers(settings)

    with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
        reviewers.ensure()


def test_failed_build_is_retried_on_the_next_call(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    built_settings: list[Settings] = []
    sentinel_lm = object()

    def _fake_build_lm(settings: Settings) -> object:
        built_settings.append(settings)
        return sentinel_lm

    monkeypatch.setattr(reviewers_module, "build_lm", _fake_build_lm)
    rules_file = tmp_path / "rules.yaml"
    settings = _settings(judge_rules_file=rules_file)
    reviewers = LLMReviewers(settings)

    with pytest.raises(RuleFileError):
        reviewers.ensure()
    assert built_settings == []

    _write_rules(rules_file, rule_id="clear-goal", instruction="State the goal clearly.")
    reviewers.ensure()
    assessment = reviewers.quality_judge.judge(title="Add login", description="Users need to log in.")

    assert assessment.score == 4
    assert built_settings == [settings]
    assert len(boundary.signatures) == 2


def test_concurrent_first_calls_build_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    boundary = _stub_dspy(monkeypatch)
    built_settings: list[Settings] = []
    sentinel_lm = object()
    count_lock = threading.Lock()

    def _slow_build_lm(settings: Settings) -> object:
        time.sleep(0.05)
        with count_lock:
            built_settings.append(settings)
        return sentinel_lm

    monkeypatch.setattr(reviewers_module, "build_lm", _slow_build_lm)
    rules_file = _write_rules(tmp_path / "rules.yaml", rule_id="clear-goal", instruction="State the goal clearly.")
    settings = _settings(judge_rules_file=rules_file)
    reviewers = LLMReviewers(settings)
    barrier = threading.Barrier(4)
    errors: list[Exception] = []

    def _judge() -> None:
        barrier.wait()
        try:
            reviewers.quality_judge.judge(title="Add login", description="Users need to log in.")
        except Exception as exc:
            errors.append(exc)

    def _refine() -> None:
        barrier.wait()
        try:
            reviewers.item_refiner.refine(title="Add login", description="Users need to log in.", messages=[])
        except Exception as exc:
            errors.append(exc)

    threads = [
        threading.Thread(target=_judge),
        threading.Thread(target=_judge),
        threading.Thread(target=_refine),
        threading.Thread(target=_refine),
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)

    assert errors == []
    assert built_settings == [settings]
    assert len(boundary.contexts) == 4
