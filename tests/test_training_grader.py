"""Tests for the strong-model Grader program without live LLM calls."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from types import SimpleNamespace

import dspy
import pytest
from rubric_dimension_helpers import dimension
from triage_helpers import RecordingPredictor

from project_planner.llm import LLMConfigError
from project_planner.llm_response import LLMResponseError
from project_planner.training import (
    GradingDimensionResult,
    GradingDimensionSignature,
    GradingFormatAdherenceSignature,
    ProjectBoardItem,
    Provenance,
    RubricDimension,
    RubricVersion,
    StrongGrader,
)

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


def _rubric(*dimensions: RubricDimension) -> RubricVersion:
    return RubricVersion(
        id=1,
        version_number=1,
        dimensions=dimensions or (dimension("Clarity"), dimension("Scope")),
        is_active=True,
        created_at=_CREATED_AT,
    )


def _item(item_type: str = "issue") -> ProjectBoardItem:
    return ProjectBoardItem(
        id=11,
        item_type=item_type,
        title="Add login",
        description="Users need to log in with email.",
        provenance=Provenance.SYNTHETIC,
        provenance_metadata={},
        rubric_version_id=1,
        target_quality_profile=None,
        generation_run_id=1,
        created_at=_CREATED_AT,
    )


def test_strong_grader_fans_out_predictors_in_parallel_and_maps_results_to_rubric_order() -> None:
    barrier = threading.Barrier(2, timeout=2)
    scope_finished = threading.Event()
    calls: list[dict[str, str]] = []

    def predictor_factory(rubric_dimension: RubricDimension) -> object:
        def predict(**kwargs: str) -> object:
            calls.append(kwargs)
            if rubric_dimension.name == "Clarity":
                barrier.wait()
                assert scope_finished.wait(timeout=2)
                return SimpleNamespace(score=4, feedback=" Clarify the goal. ")
            barrier.wait()
            try:
                return SimpleNamespace(score="8", feedback=" Scope is clear. ")
            finally:
                scope_finished.set()

        return predict

    grader = StrongGrader(predictor_factory=predictor_factory)  # type: ignore[arg-type]

    evaluation = grader.evaluate(_item(), _rubric(dimension("Clarity"), dimension("Scope")))

    assert evaluation.dimensions == (
        GradingDimensionResult(name="Clarity", score=4, feedback="Clarify the goal."),
        GradingDimensionResult(name="Scope", score=8, feedback="Scope is clear."),
    )
    assert evaluation.format_adherence is None
    assert calls == [
        {"title": "Add login", "description": "Users need to log in with email.", "item_type": "issue"},
        {"title": "Add login", "description": "Users need to log in with email.", "item_type": "issue"},
    ]


def test_strong_grader_checks_format_adherence_for_user_story_items() -> None:
    format_calls: list[dict[str, str]] = []
    format_predictor = RecordingPredictor(SimpleNamespace(passes_format="no"), format_calls)
    grader = StrongGrader(
        predictor_factory=lambda rubric_dimension: RecordingPredictor(SimpleNamespace(score=7, feedback="Solid.")),
        format_predictor=format_predictor,
    )

    evaluation = grader.evaluate(_item("User Story"), _rubric(dimension("Clarity")))

    assert evaluation.format_adherence is False
    assert evaluation.dimensions == (GradingDimensionResult(name="Clarity", score=7, feedback="Solid."),)
    assert format_calls == [
        {
            "title": "Add login",
            "description": "Users need to log in with email.",
            "item_type": "user_story",
            "expected_form": "User Story",
        }
    ]


def test_strong_grader_skips_format_adherence_when_item_type_has_no_expected_form() -> None:
    def fail_format(**kwargs: object) -> object:
        raise AssertionError(f"Format predictor should not be called: {kwargs}")

    grader = StrongGrader(
        predictor_factory=lambda rubric_dimension: RecordingPredictor(SimpleNamespace(score=6, feedback="Okay.")),
        format_predictor=fail_format,  # type: ignore[arg-type]
    )

    evaluation = grader.evaluate(_item("bug"), _rubric(dimension("Clarity")))

    assert evaluation.format_adherence is None
    assert evaluation.dimensions == (GradingDimensionResult(name="Clarity", score=6, feedback="Okay."),)


def test_strong_grader_builds_default_dspy_predictors_from_grading_signatures(monkeypatch: pytest.MonkeyPatch) -> None:
    constructed: list[tuple[object, object]] = []

    class _CapturingPredictor:
        def __init__(self, signature: object) -> None:
            self.signature = signature
            constructed.append((self, signature))

        def __call__(self, **kwargs: object) -> object:
            if self.signature is GradingFormatAdherenceSignature:
                return SimpleNamespace(passes_format=True)
            return SimpleNamespace(score=9, feedback="Strong result.")

    monkeypatch.setattr(dspy, "Predict", _CapturingPredictor)
    grader = StrongGrader()

    evaluation = grader.evaluate(_item("user_story"), _rubric(dimension("Clarity", descriptor="Clear wording", prefix="Clear")))

    dimension_signature = constructed[0][1]
    assert isinstance(dimension_signature, type)
    assert dimension_signature is not GradingDimensionSignature
    assert dimension_signature is not GradingFormatAdherenceSignature
    assert "Dimension: Clarity" in dimension_signature.instructions
    assert "Descriptor: Clear wording" in dimension_signature.instructions
    assert "1. Clear anchor 1" in dimension_signature.instructions
    assert constructed[1][1] is GradingFormatAdherenceSignature
    assert evaluation.dimensions == (GradingDimensionResult(name="Clarity", score=9, feedback="Strong result."),)
    assert evaluation.format_adherence is True


def test_strong_grader_uses_lm_context_and_builds_lm_lazily_once(monkeypatch: pytest.MonkeyPatch) -> None:
    sentinel_lm = object()
    built: list[object] = []
    contexts: list[dict[str, object]] = []

    class _RecordingContext:
        def __init__(self, **kwargs: object) -> None:
            contexts.append(kwargs)

        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: object) -> None:
            return None

    def factory() -> object:
        built.append(sentinel_lm)
        return sentinel_lm

    monkeypatch.setattr(dspy, "context", _RecordingContext)
    grader = StrongGrader(
        predictor_factory=lambda rubric_dimension: RecordingPredictor(SimpleNamespace(score=5, feedback="Fine.")),
        lm_factory=factory,  # type: ignore[arg-type]
    )

    grader.evaluate(_item(), _rubric(dimension("Clarity"), dimension("Scope")))
    grader.evaluate(_item(), _rubric(dimension("Clarity"), dimension("Scope")))

    assert built == [sentinel_lm]
    assert contexts == [{"lm": sentinel_lm}] * 4


def test_strong_grader_surfaces_config_error_before_calling_predictors() -> None:
    factory_calls: list[RubricDimension] = []

    def predictor_factory(rubric_dimension: RubricDimension) -> object:
        factory_calls.append(rubric_dimension)
        return RecordingPredictor(SimpleNamespace(score=5, feedback="Fine."))

    def lm_factory() -> object:
        raise LLMConfigError("Strong LLM role: LLM_STRONG_MODEL is not set.")

    grader = StrongGrader(predictor_factory=predictor_factory, lm_factory=lm_factory)  # type: ignore[arg-type]

    with pytest.raises(LLMConfigError, match="LLM_STRONG_MODEL is not set"):
        grader.evaluate(_item(), _rubric(dimension("Clarity")))

    assert factory_calls == []


@pytest.mark.parametrize(
    ("prediction", "expected_message"),
    [
        (SimpleNamespace(feedback="No score."), "missing: score"),
        (SimpleNamespace(score="great", feedback="Bad score."), "invalid score"),
        (SimpleNamespace(score=True, feedback="Bool score."), "invalid score"),
        (SimpleNamespace(score=5), "missing: feedback"),
    ],
)
def test_strong_grader_reports_malformed_dimension_output(prediction: object, expected_message: str) -> None:
    grader = StrongGrader(predictor_factory=lambda rubric_dimension: RecordingPredictor(prediction))

    with pytest.raises(LLMResponseError, match=expected_message):
        grader.evaluate(_item(), _rubric(dimension("Clarity")))


def test_strong_grader_reports_malformed_format_adherence_output() -> None:
    grader = StrongGrader(
        predictor_factory=lambda rubric_dimension: RecordingPredictor(SimpleNamespace(score=5, feedback="Fine.")),
        format_predictor=RecordingPredictor(SimpleNamespace(passes_format="maybe")),
    )

    with pytest.raises(LLMResponseError, match="passes_format"):
        grader.evaluate(_item("user_story"), _rubric(dimension("Clarity")))
