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


def test_stratified_strategy_spreads_quality_profiles_across_the_score_range() -> None:
    config = SamplingConfig(count=4, item_type_mix=tuple((item_type, 1) for item_type in ItemType), topics=("planning",))

    targets = StratifiedSamplingStrategy().sample(rubric=_rubric(), config=config)

    assert sorted({target.quality_profile.aggregate_target for target in targets}) == [1.0, 4.0, 7.0, 10.0]
    assert all(
        target.quality_profile.target_scores == {"Clarity": target.quality_profile.aggregate_target, "Scope": target.quality_profile.aggregate_target}
        for target in targets
    )
    assert {target.item_type for target in targets} == {ItemType.USER_STORY, ItemType.BUG, ItemType.INCIDENT, ItemType.CHANGE_REQUEST}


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
    assert [target.quality_profile.aggregate_target for target in ranged] == [4.0, 6.0, 8.0]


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
