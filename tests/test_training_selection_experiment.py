"""Service and domain tests for Selection Strategies and dynamic Experiment splits."""

from __future__ import annotations

import threading
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rubric_dimension_helpers import dimension

from project_planner.judge_rules import JudgeRuleSet
from project_planner.training import (
    DEFAULT_MAX_PER_CELL,
    DEFAULT_SELECTION_SEED,
    DEFAULT_SPLIT_SEED,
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
    RandomCappedSelectionStrategy,
    RubricDimension,
    RunStatus,
    SamplingConfig,
    SelectionConfig,
    SelectionResult,
    SelectionRun,
    SelectionRunNotFoundError,
    SplitConfig,
    SplitMembership,
    StratificationCriterion,
    StratifiedSelectionStrategy,
    SyntheticItemContent,
    TrainingExample,
    TrainingService,
    resolve_split,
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
    def __init__(self, scores: dict[str, tuple[int, int]] | None = None, *, fail_titles: set[str] | None = None, use_targets: bool = False) -> None:
        self.scores = scores or {}
        self.fail_titles = fail_titles or set()
        self.use_targets = use_targets

    def evaluate(self, item: object, rubric_version: object) -> GradingEvaluation:
        title = item.title
        if self.use_targets and item.target_quality_profile is not None:
            targets = item.target_quality_profile.targets
            clarity, scope = targets["Clarity"], targets["Scope"]
        else:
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


def _grade(service: TrainingService) -> list[TrainingExample]:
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
    generator_service = _service(tmp_path)
    items = _generate_items(generator_service, 18)
    generator_service.close()
    scores: dict[str, tuple[int, int]] = {}
    fail_titles: set[str] = set()
    user_stories = [item for item in items if item.item_type == "user_story"]
    for item in items:
        profile = item.target_quality_profile
        assert profile is not None
        scores[item.title] = (profile.targets["Clarity"], profile.targets["Scope"])
    # One user story is a Format Adherence failure and one disagrees beyond tolerance.
    fail_titles.add(user_stories[0].title)
    scores[user_stories[1].title] = (1, 1) if scores[user_stories[1].title][0] > 4 else (9, 9)
    service = _service(tmp_path, grader=_FakeGrader(scores, fail_titles=fail_titles))
    dataset = _grade(service)

    assert len(dataset) == 18
    selected = service.run_selection(SelectionConfig(tolerance=0.5, max_per_cell=1, seed=7))
    assert isinstance(selected, SelectionRun)
    assert selected.strategy == "stratified"
    assert selected.criteria["strategy"] == "stratified"
    assert selected.seed == 7
    assert selected.criteria["tolerance"] == 0.5
    assert len(selected.considered_item_ids) == 18
    assert len(selected.selected_item_ids) >= 2
    by_id = {example.item.id: example for example in dataset}
    for item_id in selected.selected_item_ids:
        example = by_id[item_id]
        assert example.has_target_grade_disagreement(tolerance=0.5) is False
        assert example.is_format_adherence_failure is False
        assert example.item.title not in fail_titles
    cells = [(by_id[item_id].item_type, by_id[item_id].quality_band) for item_id in selected.selected_item_ids]
    assert all(cells.count(cell) == 1 for cell in set(cells))
    assert service.get_selection_run(selected.id) == selected
    assert service.list_selection_runs() == (selected,)
    assert [example.item.id for example in service.list_selection_run_examples(selected.id)] == list(selected.selected_item_ids)
    service.close()

    reopened = _service(tmp_path, grader=_FakeGrader(scores, fail_titles=fail_titles))
    assert reopened.get_selection_run(selected.id) == selected
    assert reopened.run_selection(SelectionConfig(tolerance=0.5, max_per_cell=1, seed=7)).selected_item_ids == selected.selected_item_ids
    reopened.close()


def test_default_selection_caps_each_cell() -> None:
    assert SelectionConfig().seed == DEFAULT_SELECTION_SEED
    assert ExperimentConfig().seed == DEFAULT_SPLIT_SEED
    examples = make_examples(12)
    result = StratifiedSelectionStrategy().select(examples, SelectionConfig(tolerance=10.0, exclude_format_failures=False))
    cells = [(example.item_type, example.quality_band) for example in result.selected_examples]
    assert len(result.selected_item_ids) == 6 * DEFAULT_MAX_PER_CELL
    assert all(cells.count(cell) == DEFAULT_MAX_PER_CELL for cell in set(cells))


def test_selection_strategy_is_injectable_and_builtin_strategies_are_selectable(tmp_path: Path) -> None:
    recorded: list[tuple[SelectionConfig, int]] = []

    class _FakeStrategy:
        name = "fake-strategy"

        def select(self, examples: object, config: SelectionConfig) -> SelectionResult:
            records = list(examples)  # type: ignore[arg-type]
            recorded.append((config, len(records)))
            chosen = tuple(records[:1])
            return SelectionResult(
                selected_examples=chosen,
                considered_item_ids=tuple(sorted(example.item.id for example in records)),
                selected_item_ids=tuple(example.item.id for example in chosen),
            )

    service = _service(tmp_path, grader=_FakeGrader(), selection_strategy=_FakeStrategy())
    _generate_items(service, 2)
    examples = _grade(service)
    run = service.run_selection(SelectionConfig(seed=3))

    assert run.strategy == "fake-strategy"
    assert recorded == [(SelectionConfig(seed=3), len(examples))]
    assert len(run.selected_item_ids) == 1
    assert run.considered_item_ids == tuple(sorted(example.item.id for example in examples))

    random_run = service.run_selection(SelectionConfig(seed=3, strategy="random_capped"))
    assert random_run.strategy == "random_capped"
    with pytest.raises(Exception, match="Unknown Selection Strategy"):
        service.run_selection(SelectionConfig(strategy="missing"))
    service.close()


def test_experiment_creates_default_stratified_split_reproducibly_and_immutably(tmp_path: Path) -> None:
    service = _service(tmp_path, grader=_FakeGrader())
    _generate_items(service, 20, item_types={"user_story": 1, "bug": 1})
    examples = _grade(service)
    assert len(examples) == 20

    config = ExperimentConfig(
        name="  baseline  ",
        selection=SelectionConfig(tolerance=100.0),
        split=SplitConfig(),
        seed=42,
        optimizer_settings={"optimizer": "gepa", "max_metric_calls": 10, "nested": {"values": [1, 2]}},
        metrics={"accuracy": 0.9},
        triager_artifact="artifact.json",
    )
    first = service.create_experiment(config)
    second = service.create_experiment(config)

    assert first.name == "baseline"
    assert first.seed == 42
    assert first.selection_run_id is not None
    assert first.selection_criteria["strategy"] == "stratified"
    assert first.split_criteria == {
        "train_ratio": 0.7,
        "validation_ratio": 0.15,
        "test_ratio": 0.15,
        "stratify_by": ("item_type", "quality_band"),
    }
    assert dict(first.optimizer_settings) == {"optimizer": "gepa", "max_metric_calls": 10, "nested": {"values": (1, 2)}}
    assert first.metrics == {"accuracy": 0.9}
    assert first.triager_artifact == "artifact.json"
    assert isinstance(first.split, SplitMembership)
    assert first.split_signature == second.split_signature
    assert first.has_same_split(second)
    assert len(first.all_item_ids) == 20
    assert len(set(first.all_item_ids)) == 20
    assert set(first.train_item_ids).isdisjoint(first.validation_item_ids)
    assert set(first.validation_item_ids).isdisjoint(first.test_item_ids)
    assert first.train_item_ids
    assert first.validation_item_ids
    assert first.test_item_ids
    with pytest.raises(TypeError):
        first.selection_criteria["tolerance"] = 0  # type: ignore[index]
    with pytest.raises(TypeError):
        first.split_criteria["stratify_by"][0] = "item_type"  # type: ignore[index]
    with pytest.raises(TypeError):
        first.optimizer_settings["nested"]["values"][0] = 9  # type: ignore[index]
    with pytest.raises(AttributeError):
        first.train_item_ids = ()  # type: ignore[misc]

    service.close()
    reopened = _service(tmp_path, grader=_FakeGrader())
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
    service = _service(tmp_path, grader=_FakeGrader())
    _generate_items(service, 20, item_types={"user_story": 1, "bug": 1})
    _grade(service)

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
            split=SplitConfig(train_ratio=0.5, validation_ratio=0.25, test_ratio=0.25),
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

    with pytest.raises(Exception, match="sum to 1"):
        SplitConfig(train_ratio=0.7, validation_ratio=0.2, test_ratio=0.2)
    with pytest.raises(Exception, match="tolerance"):
        SelectionConfig(tolerance=-1)
    with pytest.raises(Exception, match="positive whole number"):
        SelectionConfig(max_per_cell=0)
    with pytest.raises(Exception, match="Unknown split stratification"):
        SplitConfig(stratify_by=("topic",))  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        SelectionConfig(max_per_type=1)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        SplitConfig(train=0.5)  # type: ignore[call-arg]
    with pytest.raises(TypeError):
        ExperimentConfig(selection_config=SelectionConfig())  # type: ignore[call-arg]
    service.close()


def test_resolve_split_is_stratified_by_item_type_and_quality_band_and_seeded() -> None:
    examples = make_examples(10)
    by_id = {example.item_id: example for example in examples}
    resolved = resolve_split(examples, SplitConfig(), seed=7)
    assert isinstance(resolved, SplitMembership)
    assert len(resolved.all_item_ids) == 60
    assert resolved.has_same_split(resolve_split(list(reversed(examples)), SplitConfig(), seed=7))
    assert not resolved.has_same_split(resolve_split(examples, SplitConfig(), seed=8))
    all_cells = {(example.item_type, example.quality_band) for example in examples}
    for split_ids in (resolved.train_item_ids, resolved.validation_item_ids, resolved.test_item_ids):
        assert {(by_id[item_id].item_type, by_id[item_id].quality_band) for item_id in split_ids} == all_cells
    custom = resolve_split(examples, SplitConfig(stratify_by=(StratificationCriterion.ITEM_TYPE,)), seed=7)
    assert len(custom.all_item_ids) == 60
    assert SplitConfig(stratify_by=(StratificationCriterion.ITEM_TYPE,)).to_dict()["stratify_by"] == ["item_type"]


def test_stratified_and_random_capped_selection_are_deterministic() -> None:
    examples = make_examples(2)
    strategy = StratifiedSelectionStrategy()
    # Low-quality user_story format failures are filtered; remaining cells each have 2 items.
    config = SelectionConfig(tolerance=10.0, max_per_cell=1, max_total=5, seed=4)
    first = strategy.select(examples, config)
    second = strategy.select(list(reversed(examples)), config)
    assert first == second
    assert first.selected_item_ids == second.selected_item_ids
    assert len(first.selected_item_ids) == 5
    assert all(example.is_format_adherence_failure is False for example in first.selected_examples)

    capped = strategy.select(examples, SelectionConfig(tolerance=10.0, max_per_item_type=2, seed=0))
    assert len(capped.selected_item_ids) == 4
    low_only = strategy.select(examples, SelectionConfig(tolerance=10.0, quality_bands=(QualityBand.LOW,), seed=0))
    assert low_only.selected_item_ids
    assert all(example.quality_band is QualityBand.LOW for example in low_only.selected_examples)

    unbalanced_a = strategy.select(examples, SelectionConfig(tolerance=10.0, balance=False, max_total=5, seed=1))
    unbalanced_b = strategy.select(examples, SelectionConfig(tolerance=10.0, balance=False, max_total=5, seed=999))
    assert unbalanced_a.selected_item_ids != unbalanced_b.selected_item_ids

    random_strategy = RandomCappedSelectionStrategy()
    random_config = SelectionConfig(tolerance=10.0, max_per_cell=1, max_total=5, seed=4, strategy="random_capped")
    random_first = random_strategy.select(examples, random_config)
    random_second = random_strategy.select(list(reversed(examples)), random_config)
    assert random_first == random_second
    assert len(random_first.selected_item_ids) == 5
    assert random_strategy.name == "random_capped"
