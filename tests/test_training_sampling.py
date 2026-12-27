"""Domain tests for Quality Profiles and the stratified Sampling Strategy."""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime

import pytest
from rubric_dimension_helpers import dimension

from project_planner.training import (
    GenerationTarget,
    GenerationValidationError,
    QualityProfile,
    RubricVersion,
    SamplingConfig,
    StratifiedSamplingStrategy,
)


def _rubric_version() -> RubricVersion:
    return RubricVersion(
        id=1,
        version_number=1,
        dimensions=(dimension("Clarity"), dimension("Scope")),
        is_active=True,
        created_at=datetime(2026, 12, 27, tzinfo=UTC),
    )


def test_quality_profile_validates_targets_and_derives_aggregate_target() -> None:
    profile = QualityProfile(targets={" Clarity ": 8, "Scope": 4})

    assert dict(profile.targets) == {"Clarity": 8, "Scope": 4}
    assert profile.aggregate_target == 6.0


@pytest.mark.parametrize(
    ("targets", "message"),
    [
        ({}, "at least one target score"),
        ("not a mapping", "map dimension names"),
        ({"Clarity": 0}, "between 1 and 10"),
        ({"Clarity": 11}, "between 1 and 10"),
        ({"Clarity": True}, "integer from 1 to 10"),
        ({"Clarity": "8"}, "integer from 1 to 10"),
        ({" ": 5}, "must not be empty"),
        ({"Clarity": 5, "clarity": 6}, "duplicates"),
    ],
)
def test_quality_profile_rejects_invalid_targets(targets: object, message: str) -> None:
    with pytest.raises(GenerationValidationError, match=message):
        QualityProfile(targets=targets)  # type: ignore[arg-type]


def test_quality_profile_accepts_boundary_target_scores() -> None:
    profile = QualityProfile(targets={"Clarity": 1, "Scope": 10})

    assert dict(profile.targets) == {"Clarity": 1, "Scope": 10}
    assert profile.aggregate_target == 5.5


def test_sampling_config_normalizes_item_types_and_topics() -> None:
    config = SamplingConfig(
        count=3,
        item_types={"User Story": 2, "change-request": 1},
        topics=(" Onboarding ", "Billing"),
        quality_profiles=(QualityProfile(targets={"Clarity": 8, "Scope": 4}),),
    )

    assert dict(config.item_types) == {"user_story": 2, "change_request": 1}
    assert config.topics == ("Onboarding", "Billing")
    assert config.to_dict() == {
        "count": 3,
        "item_types": {"user_story": 2, "change_request": 1},
        "topics": ["Onboarding", "Billing"],
        "quality_profiles": [{"targets": {"Clarity": 8, "Scope": 4}, "aggregate_target": 6.0}],
    }


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"count": 0}, "positive whole number"),
        ({"count": True}, "positive whole number"),
        ({"item_types": {}}, "at least one Item Type"),
        ({"item_types": {"user_story": 0}}, "positive whole number"),
        ({"item_types": {"User Story": 1, "user-story": 2}}, "duplicated"),
        ({"topics": ()}, "at least one topic"),
        ({"topics": ("",)}, "must not be empty"),
        ({"topics": ("Onboarding", "onboarding")}, "duplicates"),
        ({"quality_profiles": ()}, "at least one Quality Profile"),
    ],
)
def test_sampling_config_rejects_invalid_settings(overrides: dict[str, object], message: str) -> None:
    defaults: dict[str, object] = {
        "count": 2,
        "item_types": {"user_story": 1},
        "topics": ("Onboarding",),
        "quality_profiles": (QualityProfile(targets={"Clarity": 8, "Scope": 4}),),
    }
    defaults.update(overrides)

    with pytest.raises(GenerationValidationError, match=message):
        SamplingConfig(**defaults)  # type: ignore[arg-type]


def test_sampling_config_requires_profiles_matching_active_rubric_dimensions() -> None:
    config = SamplingConfig(
        count=2,
        item_types={"user_story": 1},
        topics=("Onboarding",),
        quality_profiles=(QualityProfile(targets={"Clarity": 8}),),
    )

    with pytest.raises(GenerationValidationError, match="match the active Rubric Version dimensions"):
        config.validate_against(_rubric_version())


def test_sampling_config_rejects_quality_profile_with_unknown_dimensions() -> None:
    config = SamplingConfig(
        count=2,
        item_types={"user_story": 1},
        topics=("Onboarding",),
        quality_profiles=(QualityProfile(targets={"Clarity": 8, "Scope": 4, "Tone": 5}),),
    )

    with pytest.raises(GenerationValidationError, match="unknown: Tone"):
        config.validate_against(_rubric_version())


def test_stratified_sampling_balances_profiles_item_types_and_topics() -> None:
    low = QualityProfile(targets={"Clarity": 3, "Scope": 4})
    high = QualityProfile(targets={"Clarity": 8, "Scope": 9})
    config = SamplingConfig(
        count=6,
        item_types={"user_story": 2, "bug": 1},
        topics=("onboarding", "billing"),
        quality_profiles=(low, high),
    )

    targets = StratifiedSamplingStrategy().sample(_rubric_version(), config)

    assert targets == (
        GenerationTarget(quality_profile=low, item_type="user_story", topic="onboarding"),
        GenerationTarget(quality_profile=high, item_type="user_story", topic="billing"),
        GenerationTarget(quality_profile=low, item_type="user_story", topic="onboarding"),
        GenerationTarget(quality_profile=high, item_type="user_story", topic="billing"),
        GenerationTarget(quality_profile=low, item_type="bug", topic="onboarding"),
        GenerationTarget(quality_profile=high, item_type="bug", topic="billing"),
    )
    assert len(targets) == config.count


def test_stratified_sampling_uses_largest_remainder_for_item_type_mix() -> None:
    profile = QualityProfile(targets={"Clarity": 5, "Scope": 5})
    config = SamplingConfig(
        count=5,
        item_types={"user_story": 2, "bug": 1},
        topics=("onboarding",),
        quality_profiles=(profile,),
    )

    targets = StratifiedSamplingStrategy().sample(_rubric_version(), config)

    assert [target.item_type for target in targets] == ["user_story"] * 3 + ["bug"] * 2


def test_stratified_sampling_covers_every_quality_profile_and_item_type_cell_when_count_permits() -> None:
    low = QualityProfile(targets={"Clarity": 3, "Scope": 4})
    high = QualityProfile(targets={"Clarity": 8, "Scope": 9})
    config = SamplingConfig(
        count=12,
        item_types={"user_story": 1, "bug": 1, "incident": 1},
        topics=("onboarding", "billing"),
        quality_profiles=(low, high),
    )

    targets = StratifiedSamplingStrategy().sample(_rubric_version(), config)

    counts = Counter((tuple(target.quality_profile.targets.items()), target.item_type) for target in targets)
    expected_cells = {(tuple(profile.targets.items()), item_type) for profile in (low, high) for item_type in ("user_story", "bug", "incident")}
    assert set(counts) == expected_cells
    assert set(counts.values()) == {2}
    assert len(targets) == config.count


def test_stratified_sampling_balances_quality_profiles_across_uneven_item_type_mix() -> None:
    profiles = (
        QualityProfile(targets={"Clarity": 3, "Scope": 4}),
        QualityProfile(targets={"Clarity": 5, "Scope": 6}),
        QualityProfile(targets={"Clarity": 8, "Scope": 9}),
    )
    config = SamplingConfig(
        count=9,
        item_types={"user_story": 2, "bug": 1},
        topics=("onboarding",),
        quality_profiles=profiles,
    )

    targets = StratifiedSamplingStrategy().sample(_rubric_version(), config)

    counts = Counter((tuple(target.quality_profile.targets.items()), target.item_type) for target in targets)
    assert set(counts) == {(tuple(profile.targets.items()), item_type) for profile in profiles for item_type in ("user_story", "bug")}
    assert all(counts[(tuple(profile.targets.items()), "user_story")] == 2 for profile in profiles)
    assert all(counts[(tuple(profile.targets.items()), "bug")] == 1 for profile in profiles)


def test_stratified_sampling_balances_profile_remainders_across_item_types() -> None:
    profiles = (
        QualityProfile(targets={"Clarity": 3, "Scope": 4}),
        QualityProfile(targets={"Clarity": 5, "Scope": 6}),
        QualityProfile(targets={"Clarity": 8, "Scope": 9}),
    )
    config = SamplingConfig(
        count=10,
        item_types={"user_story": 2, "bug": 2, "incident": 1},
        topics=("onboarding",),
        quality_profiles=profiles,
    )

    targets = StratifiedSamplingStrategy().sample(_rubric_version(), config)

    assert len(targets) == 10
    counts = Counter((target.item_type, target.quality_profile.targets["Clarity"]) for target in targets)
    assert dict(counts) == {
        ("user_story", 3): 2,
        ("user_story", 5): 1,
        ("user_story", 8): 1,
        ("bug", 3): 1,
        ("bug", 5): 2,
        ("bug", 8): 1,
        ("incident", 3): 1,
        ("incident", 8): 1,
    }
    assert dict(Counter(target.quality_profile.targets["Clarity"] for target in targets)) == {3: 4, 5: 3, 8: 3}


def test_stratified_sampling_carries_remainder_profile_totals_across_item_types() -> None:
    profiles = (
        QualityProfile(targets={"Clarity": 3, "Scope": 4}),
        QualityProfile(targets={"Clarity": 5, "Scope": 6}),
        QualityProfile(targets={"Clarity": 8, "Scope": 9}),
    )
    config = SamplingConfig(
        count=4,
        item_types={"user_story": 1, "bug": 1, "incident": 1, "change_request": 1},
        topics=("onboarding",),
        quality_profiles=profiles,
    )

    targets = StratifiedSamplingStrategy().sample(_rubric_version(), config)

    counts = Counter((target.item_type, target.quality_profile.targets["Clarity"]) for target in targets)
    assert dict(counts) == {
        ("user_story", 3): 1,
        ("bug", 5): 1,
        ("incident", 8): 1,
        ("change_request", 3): 1,
    }
    assert dict(Counter(target.quality_profile.targets["Clarity"] for target in targets)) == {3: 2, 5: 1, 8: 1}
