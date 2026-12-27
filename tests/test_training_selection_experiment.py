"""Service and domain tests for Selection Strategies and dynamic Experiment splits."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rubric_dimension_helpers import dimension

from project_planner.judge_rules import JudgeRuleSet
from project_planner.training import (
    ExperimentConfig,
    ExperimentNotFoundError,
    GenerationRequest,
    GradingDimensionResult,
    GradingEvaluation,
    GradingResult,
    ProjectBoardItem,
    Provenance,
    QualityBand,
    QualityProfile,
    RubricDimension,
    RunStatus,
    SamplingConfig,
    SelectionConfig,
    SelectionRun,
    SelectionRunNotFoundError,
    SplitConfig,
    StratifiedSelectionStrategy,
    SyntheticItemContent,
    TrainingExample,
    TrainingService,
)

_CREATED_AT = datetime(2026, 12, 27, 10, 30, tzinfo=UTC)


class _NoopDeriver:
    def derive(self, rules: JudgeRuleSet) -> tuple[RubricDimension, ...]:
        return (dimension("Clarity"), dimension("Scope"))


class _InstantGenerator:
    model_name = "fake-strong-model"

    def __init__(self) -> None:
        self.calls: list[GenerationRequest] = []
        self._lock = threading.Lock()

    def generate(self, request: GenerationRequest) -> SyntheticItemContent:
        with self._lock:
            index = len(self.calls) + 1
            self.calls.append(request)
        return SyntheticItemContent(title=f"{request.target.item_type} #{index}", description="As a user, I want this so that I benefit.")


class _FakeGrader:
    def __init__(self, scores: dict[str, tuple[int, int]], *, fail_titles: set[str] | None = None) -> None:
        self.scores = scores
        self.fail_titles = fail_titles or set()

    def evaluate(self, item: object, rubric_version: object) -> GradingEvaluation:
        title = item.title
        clarity, scope = self.scores.get(title, (7, 7))
        format_adherence = None
        if item.item_type == "user_story":
            format_adherence = title not in self.fail_titles
        return GradingEvaluation(
            dimensions=(
                GradingDimensionResult(name="Clarity", score=clarity, feedback="Clarity feedback."),
                GradingDimensionResult(name="Scope", score=scope, feedback="Scope feedback."),
            ),
            format_adherence=format_adherence,
        )


def _service(tmp_path: Path, *, grader: _FakeGrader | None = None, selection_strategy: object | None = None) -> TrainingService:
    return TrainingService(
        database_url=f"sqlite:///{tmp_path / 'training.db'}",
        rubric_deriver=_NoopDeriver(),
        generator=_InstantGenerator(),  # type: ignore[arg-type]
        grader=grader or _FakeGrader({}),  # type: ignore[arg-type]
        selection_strategy=selection_strategy,  # type: ignore[arg-type]
    )


def _generate_items(service: TrainingService, count: int, *, item_types: dict[str, int] | None = None) -> list[ProjectBoardItem]:
    version = service.create_rubric_version((dimension("Clarity"), dimension("Scope")))
    service.activate_rubric_version(version.id)
    config = SamplingConfig(
        count=count,
        item_types=item_types or {"user_story": 1, "bug": 1},
        topics=("onboarding",),
        quality_profiles=(
            QualityProfile(targets={"Clarity": 3, "Scope": 3}),
            QualityProfile(targets={"Clarity": 6, "Scope": 6}),
            QualityProfile(targets={"Clarity": 9, "Scope": 9}),
        ),
    )
    generation = service.start_generation(config)
    finished_generation = service.wait_for_generation_run(generation.id, timeout=5)
    assert finished_generation.status == RunStatus.COMPLETED
    return list(service.list_project_board_items(run_id=generation.id))


def _grade(service: TrainingService, grader: _FakeGrader) -> list[TrainingExample]:
    service._grader = grader
    grading = service.start_grading()
    finished = service.wait_for_grading_run(grading.id, timeout=5)
    assert finished.status == RunStatus.COMPLETED
    return list(service.list_dataset())


def make_examples(per_type_and_band: int = 2) -> tuple[TrainingExample, ...]:
    examples: list[TrainingExample] = []
    item_id = 1
    scores_by_band = {QualityBand.LOW: 2, QualityBand.MEDIUM: 6, QualityBand.HIGH: 9}
    for item_type in ("user_story", "bug"):
        for band, score in scores_by_band.items():
            for index in range(per_type_and_band):
                examples.append(
                    TrainingExample(
                        item=ProjectBoardItem(
                            id=item_id,
                            item_type=item_type,
                            title=f"{item_type} {band.value} {index}",
                            description="As a user, I want this so that I benefit.",
                            provenance=Provenance.SYNTHETIC,
                            provenance_metadata={},
                            rubric_version_id=1,
                            target_quality_profile=QualityProfile(targets={"Clarity": score, "Scope": score}),
                            generation_run_id=1,
                            created_at=_CREATED_AT,
                        ),
                        grading=GradingResult(
                            id=item_id,
                            item_id=item_id,
                            rubric_version_id=1,
                            grading_run_id=1,
                            dimensions=(
                                GradingDimensionResult(name="Clarity", score=score, feedback="Clarity."),
                                GradingDimensionResult(name="Scope", score=score, feedback="Scope."),
                            ),
                            format_adherence=(band is not QualityBand.LOW) if item_type == "user_story" else None,
                            created_at=_CREATED_AT,
                        ),
                    )
                )
                item_id += 1
    return tuple(examples)


def test_default_selection_filters_disagreements_and_format_failures_and_balances_across_cells(tmp_path: Path) -> None:
    service = _service(tmp_path)
    items = _generate_items(service, 18)
    scores: dict[str, tuple[int, int]] = {}
    fail_titles: set[str] = set()
    user_stories = [item for item in items if item.item_type == "user_story"]
    for item in items:
        profile = item.target_quality_profile
        assert profile is not None
        scores[item.title] = (profile.targets["Clarity"], profile.targets["Scope"])
    # One user story is a grading/format failure and one disagrees beyond tolerance.
    fail_titles.add(user_stories[0].title)
    scores[user_stories[1].title] = (1, 1) if scores[user_stories[1].title][0] > 4 else (9, 9)
    dataset = _grade(service, _FakeGrader(scores, fail_titles=fail_titles))

    assert len(dataset) == 18
    selected = service.run_selection(SelectionConfig(tolerance=0.5, max_per_cell=1, seed=7))
    assert isinstance(selected, SelectionRun)
    assert selected.strategy == "stratified"
    assert selected.seed == 7
    assert selected.criteria["tolerance"] == 0.5
    assert len(selected.considered_item_ids) == 18
    assert len(selected.selected_item_ids) >= 2
    by_id = {example.item.id: example for example in dataset}
    for item_id in selected.selected_item_ids:
        example = by_id[item_id]
        assert example.has_target_grade_disagreement(tolerance=0.5) is False
        assert example.grading.format_adherence is not False
        assert example.item.title not in fail_titles
    cells = [(by_id[item_id].item.item_type, by_id[item_id].quality_band) for item_id in selected.selected_item_ids]
    assert all(cells.count(cell) == 1 for cell in set(cells))
    assert service.get_selection_run(selected.id) == selected
    assert service.list_selection_runs() == (selected,)
    assert [example.item.id for example in service.list_selection_run_examples(selected.id)] == list(selected.selected_item_ids)
    service.close()

    reopened = _service(tmp_path, grader=_FakeGrader(scores, fail_titles=fail_titles))
    assert reopened.get_selection_run(selected.id) == selected
    assert reopened.run_selection(SelectionConfig(tolerance=0.5, max_per_cell=1, seed=7)).selected_item_ids == selected.selected_item_ids
    reopened.close()


def test_selection_strategy_is_injectable_and_receives_dataset_examples(tmp_path: Path) -> None:
    recorded: list[tuple[SelectionConfig, int]] = []

    class _FakeStrategy:
        name = "fake-strategy"

        def select(self, examples: object, config: SelectionConfig) -> list[object]:
            records = list(examples)  # type: ignore[arg-type]
            recorded.append((config, len(records)))
            return records[:1]

    service = _service(tmp_path, selection_strategy=_FakeStrategy())
    items = _generate_items(service, 2)
    examples = _grade(service, _FakeGrader({item.title: (6, 6) for item in items}))
    run = service.run_selection(SelectionConfig(seed=3))

    assert run.strategy == "fake-strategy"
    assert recorded == [(SelectionConfig(seed=3), len(examples))]
    assert len(run.selected_item_ids) == 1
    assert run.considered_item_ids == tuple(sorted(example.item.id for example in examples))
    service.close()


def test_experiment_creates_default_stratified_split_reproducibly_and_immutably(tmp_path: Path) -> None:
    service = _service(tmp_path)
    items = _generate_items(service, 20, item_types={"user_story": 1, "bug": 1})
    examples = _grade(service, _FakeGrader({item.title: (6, 6) for item in items}))
    assert len(examples) == 20

    config = ExperimentConfig(
        name="  baseline  ",
        selection=SelectionConfig(tolerance=100.0),
        split=SplitConfig(),
        seed=42,
        optimizer_settings={"optimizer": "gepa", "max_metric_calls": 10},
    )
    first = service.create_experiment(config)
    second = service.create_experiment(config)

    assert first.name == "baseline"
    assert first.seed == 42
    assert first.selection_run_id is not None
    assert first.selection_criteria["strategy"] == "stratified"
    assert first.split_criteria == {"train_ratio": 0.7, "validation_ratio": 0.15, "test_ratio": 0.15, "stratify_by": ["item_type", "quality_band"]}
    assert dict(first.optimizer_settings) == {"optimizer": "gepa", "max_metric_calls": 10}
    assert first.metrics == {}
    assert first.split_signature == second.split_signature
    assert first.has_same_split(second)
    assert service.are_experiments_comparable(first.id, second.id) is True
    assert len(first.all_item_ids) == 20
    assert len(set(first.all_item_ids)) == 20
    assert set(first.train_item_ids).isdisjoint(first.validation_item_ids)
    assert set(first.validation_item_ids).isdisjoint(first.test_item_ids)
    assert first.train_item_ids
    assert first.validation_item_ids
    assert first.test_item_ids
    with pytest.raises(TypeError):
        first.selection_criteria["tolerance"] = 0  # type: ignore[index]
    with pytest.raises(AttributeError):
        first.train_item_ids = ()  # type: ignore[misc]

    service.close()
    reopened = _service(tmp_path)
    loaded = reopened.get_experiment(first.id)
    assert loaded == first
    assert reopened.list_experiments() == (first, second)
    assert reopened.list_experiment_examples(first.id) == tuple(example for example in reopened.list_dataset() if example.item.id in set(first.all_item_ids))
    with pytest.raises(ExperimentNotFoundError):
        reopened.get_experiment(999)
    with pytest.raises(SelectionRunNotFoundError):
        reopened.get_selection_run(999)
    reopened.close()


def test_experiment_split_criteria_ratios_seed_and_selection_caps_are_configurable(tmp_path: Path) -> None:
    service = _service(tmp_path)
    items = _generate_items(service, 20, item_types={"user_story": 1, "bug": 1})
    _grade(service, _FakeGrader({item.title: (6, 6) for item in items}))

    first = service.create_experiment(
        ExperimentConfig(
            selection=SelectionConfig(tolerance=100.0, max_total=10, seed=1),
            split=SplitConfig(train_ratio=0.5, validation_ratio=0.25, test_ratio=0.25),
            seed=1,
            optimizer_settings={"optimizer": "bootstrap"},
        )
    )
    reordered = service.create_experiment(
        ExperimentConfig(
            selection=SelectionConfig(tolerance=100.0, max_total=10, seed=1),
            split=SplitConfig(train=0.5, validation=0.25, test=0.25),
            seed=9,
            optimizer_settings={"optimizer": "bootstrap"},
        )
    )
    assert len(first.all_item_ids) == 10
    assert len(reordered.all_item_ids) == 10
    assert first.split_criteria["train_ratio"] == 0.5
    assert first.seed == 1
    assert reordered.seed == 9
    assert not first.has_same_split(reordered)
    assert service.are_experiments_comparable(first.id, reordered.id) is False

    with pytest.raises(Exception, match="sum to 1"):
        SplitConfig(train_ratio=0.7, validation_ratio=0.2, test_ratio=0.2)
    with pytest.raises(Exception, match="tolerance"):
        SelectionConfig(tolerance=-1)
    with pytest.raises(Exception, match="positive whole number"):
        SelectionConfig(max_per_cell=0)
    with pytest.raises(Exception, match="Unknown split stratification"):
        SplitConfig(stratify_by=("topic",))  # type: ignore[arg-type]
    service.close()


def test_stratified_selection_caps_balance_and_rejection_sampling_are_deterministic() -> None:
    examples = make_examples(2)
    strategy = StratifiedSelectionStrategy()
    # Low-quality user_story format failures are filtered; remaining cells each have 2 items.
    config = SelectionConfig(tolerance=10.0, max_per_cell=1, max_total=5, seed=4)
    first = strategy.select(examples, config)
    second = strategy.select(list(reversed(examples)), config)
    assert first == second
    assert first.selected_item_ids == second.selected_item_ids
    assert len(first.selected_item_ids) == 5
    assert all(example.grading.format_adherence is not False for example in first.selected_examples)

    capped = strategy.select(examples, SelectionConfig(tolerance=10.0, max_per_item_type=2, seed=0))
    assert len(capped.selected_item_ids) == 4
    low_only = strategy.select(examples, SelectionConfig(tolerance=10.0, quality_bands=(QualityBand.LOW,), seed=0))
    assert low_only.selected_item_ids
    assert all(example.quality_band is QualityBand.LOW for example in low_only.selected_examples)
