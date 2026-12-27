"""Tests for the initial stratified Sampling Strategy and Quality Profile targets."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from rubric_dimension_helpers import dimension

from project_planner.training import (
    GenerationValidationError,
    ItemType,
    QualityProfile,
    RubricVersion,
    SamplingConfig,
    StratifiedSamplingStrategy,
)


def _rubric(*names: str) -> RubricVersion:
    return RubricVersion(
        id=1,
        version_number=1,
        dimensions=tuple(dimension(name) for name in (names or ("Clarity", "Scope"))),
        is_active=True,
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )


def test_quality_profile_derives_aggregate_target_from_dimension_scores() -> None:
    profile = QualityProfile.from_mapping({"Clarity": 8, "Scope": 4, "Verification": 6})

    assert profile.target_scores == {"Clarity": 8, "Scope": 4, "Verification": 6}
    assert profile.aggregate_target == 6.0


@pytest.mark.parametrize(
    ("scores", "message"),
    [
        ({}, "at least one quality dimension"),
        ({"Clarity": 0}, "between 1 and 10"),
        ({"Clarity": 11}, "between 1 and 10"),
        ({" ": 5}, "must not be empty"),
        ({"Clarity": 5, "clarity": 6}, "duplicates"),
    ],
)
def test_quality_profile_rejects_invalid_dimension_scores(scores: dict[str, int], message: str) -> None:
    with pytest.raises(GenerationValidationError, match=message):
        QualityProfile.from_mapping(scores)


def test_sampling_config_rejects_invalid_count_mix_topics_and_score_range() -> None:
    with pytest.raises(GenerationValidationError, match="count must be greater than 0"):
        SamplingConfig(count=0)
    with pytest.raises(GenerationValidationError, match="at least one Item Type"):
        SamplingConfig(count=2, item_type_mix=())
    with pytest.raises(GenerationValidationError, match="greater than 0"):
        SamplingConfig(count=2, item_type_mix=((ItemType.BUG, 0),))
    with pytest.raises(GenerationValidationError, match="duplicates"):
        SamplingConfig(count=2, item_type_mix=((ItemType.BUG, 1), (ItemType.BUG, 2)))
    with pytest.raises(GenerationValidationError, match="at least one topic"):
        SamplingConfig(count=2, topics=(" ",))
    with pytest.raises(GenerationValidationError, match="score range"):
        SamplingConfig(count=2, score_range=(8, 4))
    with pytest.raises(GenerationValidationError, match="between 1 and 10"):
        SamplingConfig(count=2, score_range=(0, 10))


def test_default_sampling_config_includes_all_item_types_topics_and_full_score_range() -> None:
    config = SamplingConfig(count=5)

    assert [item_type for item_type, _ in config.item_type_mix] == list(ItemType)
    assert config.topics == ("General",)
    assert config.score_range == (1, 10)


def test_stratified_strategy_balances_item_type_mix_and_topics_across_counts() -> None:
    config = SamplingConfig(
        count=6,
        item_type_mix=((ItemType.USER_STORY, 2), (ItemType.BUG, 1)),
        topics=("authentication", "billing"),
    )

    targets = StratifiedSamplingStrategy().sample(rubric=_rubric(), config=config)

    assert len(targets) == 6
    assert [target.item_type for target in targets].count(ItemType.USER_STORY) == 4
    assert [target.item_type for target in targets].count(ItemType.BUG) == 2
    assert [target.item_type for target in targets if target.item_type not in {ItemType.USER_STORY, ItemType.BUG}] == []
    assert [target.topic for target in targets] == ["authentication", "billing", "authentication", "billing", "authentication", "billing"]
    user_story_aggregates = {target.quality_profile.aggregate_target for target in targets if target.item_type is ItemType.USER_STORY}
    bug_aggregates = {target.quality_profile.aggregate_target for target in targets if target.item_type is ItemType.BUG}
    assert len(user_story_aggregates) == 4
    assert len(bug_aggregates) == 2
    assert max(user_story_aggregates | bug_aggregates) == 10.0


def test_stratified_strategy_spreads_profiles_for_one_item_type_with_more_targets_than_profiles() -> None:
    targets = StratifiedSamplingStrategy().sample(
        rubric=_rubric(),
        config=SamplingConfig(count=12, item_type_mix=((ItemType.ISSUE, 1),), topics=("planning",)),
    )

    assert len(targets) == 12
    frequencies: dict[float, int] = {}
    for target in targets:
        aggregate = target.quality_profile.aggregate_target
        frequencies[aggregate] = frequencies.get(aggregate, 0) + 1
    assert sorted(frequencies) == [1.0, 3.5, 4.5, 7.5, 10.0]
    assert max(frequencies.values()) - min(frequencies.values()) <= 1


def test_stratified_strategy_spreads_quality_profiles_across_the_score_range() -> None:
    config = SamplingConfig(count=5, item_type_mix=tuple((item_type, 1) for item_type in ItemType), topics=("planning",))

    targets = StratifiedSamplingStrategy().sample(rubric=_rubric(), config=config)

    assert [target.quality_profile.aggregate_target for target in targets] == [1.0, 3.5, 4.5, 7.5, 10.0]
    assert [target.quality_profile.target_scores for target in targets] == [
        {"Clarity": 1, "Scope": 1},
        {"Clarity": 3, "Scope": 4},
        {"Clarity": 5, "Scope": 4},
        {"Clarity": 7, "Scope": 8},
        {"Clarity": 10, "Scope": 10},
    ]
    assert {target.item_type for target in targets} == set(ItemType)


def test_stratified_strategy_rotates_quality_profiles_across_repeated_item_types() -> None:
    targets = StratifiedSamplingStrategy().sample(
        rubric=_rubric(),
        config=SamplingConfig(count=10, item_type_mix=tuple((item_type, 1) for item_type in ItemType), topics=("planning",)),
    )

    aggregates_by_type: dict[ItemType, list[float]] = {}
    for target in targets:
        aggregates_by_type.setdefault(target.item_type, []).append(target.quality_profile.aggregate_target)

    assert set(aggregates_by_type) == set(ItemType)
    assert all(len(values) == 2 for values in aggregates_by_type.values())
    assert all(len(set(values)) == 2 for values in aggregates_by_type.values())
    assert sorted({aggregate for values in aggregates_by_type.values() for aggregate in values}) == [1.0, 3.5, 4.5, 7.5, 10.0]


def test_stratified_strategy_honors_custom_score_range_and_single_target_uses_midpoint() -> None:
    strategy = StratifiedSamplingStrategy()

    single = strategy.sample(rubric=_rubric(), config=SamplingConfig(count=1, score_range=(4, 8)))
    ranged = strategy.sample(
        rubric=_rubric(),
        config=SamplingConfig(
            count=3,
            item_type_mix=((ItemType.ISSUE, 1),),
            score_range=(4, 8),
        ),
    )

    assert [target.quality_profile.aggregate_target for target in single] == [6.0]
    assert [target.quality_profile.aggregate_target for target in ranged] == [4.0, 6.5, 8.0]
    assert [target.quality_profile.target_scores for target in ranged] == [
        {"Clarity": 4, "Scope": 4},
        {"Clarity": 6, "Scope": 7},
        {"Clarity": 8, "Scope": 8},
    ]


def test_sampling_config_metadata_is_json_friendly() -> None:
    config = SamplingConfig(
        count=3,
        item_type_mix=((ItemType.CHANGE_REQUEST, 2), (ItemType.INCIDENT, 1)),
        topics=("releases",),
        score_range=(2, 9),
    )

    assert config.to_metadata() == {
        "count": 3,
        "item_type_mix": {"change_request": 2, "incident": 1},
        "topics": ["releases"],
        "score_range": [2, 9],
    }
