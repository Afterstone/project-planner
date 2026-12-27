"""Pluggable **Sampling Strategy** seam for generation targets."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from math import gcd
from typing import Protocol, cast

from project_planner.training.errors import GenerationValidationError
from project_planner.training.models import (
    MAX_SCORE,
    MIN_SCORE,
    GenerationTarget,
    ItemType,
    QualityProfile,
    RubricVersion,
)

__all__ = [
    "DEFAULT_ITEM_TYPE_MIX",
    "DEFAULT_TOPICS",
    "SamplingConfig",
    "SamplingStrategy",
    "StratifiedSamplingStrategy",
]

DEFAULT_ITEM_TYPE_MIX: tuple[tuple[ItemType, int], ...] = tuple((item_type, 1) for item_type in ItemType)
DEFAULT_TOPICS: tuple[str, ...] = ("General",)
_PAIR_LENGTH = 2


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """User-configurable inputs for a **Sampling Strategy**."""

    count: int = 5
    item_type_mix: tuple[tuple[ItemType, int], ...] = DEFAULT_ITEM_TYPE_MIX
    topics: tuple[str, ...] = DEFAULT_TOPICS
    score_range: tuple[int, int] = (MIN_SCORE, MAX_SCORE)

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count <= 0:
            raise GenerationValidationError("Sampling count must be greater than 0.")
        object.__setattr__(self, "item_type_mix", self._validate_item_type_mix(self.item_type_mix))
        object.__setattr__(self, "topics", self._validate_topics(self.topics))
        object.__setattr__(self, "score_range", self._validate_score_range(self.score_range))

    @staticmethod
    def _validate_item_type_mix(value: object) -> tuple[tuple[ItemType, int], ...]:
        if isinstance(value, str | bytes) or not isinstance(value, Iterable):
            raise GenerationValidationError("Sampling requires at least one Item Type in the mix.")
        raw_mix = tuple(cast("Iterable[object]", value))
        if not raw_mix:
            raise GenerationValidationError("Sampling requires at least one Item Type in the mix.")
        normalized: list[tuple[ItemType, int]] = []
        seen: set[ItemType] = set()
        for entry in raw_mix:
            if not isinstance(entry, tuple | list) or len(entry) != _PAIR_LENGTH:
                raise GenerationValidationError("Item Type mix entries must be (Item Type, weight) pairs.")
            raw_type, raw_weight = entry
            if isinstance(raw_type, ItemType):
                item_type = raw_type
            elif isinstance(raw_type, str):
                try:
                    item_type = ItemType(raw_type)
                except ValueError as exc:
                    supported = ", ".join(member.value for member in ItemType)
                    raise GenerationValidationError(f"Unknown Item Type {raw_type!r}. Expected one of: {supported}.") from exc
            else:
                raise GenerationValidationError("Item Type mix entries must use a valid Item Type.")
            if item_type in seen:
                raise GenerationValidationError(f"Item Type {item_type.value!r} duplicates an earlier mix entry.")
            if isinstance(raw_weight, bool) or not isinstance(raw_weight, int) or raw_weight <= 0:
                raise GenerationValidationError(f"Item Type mix weight for {item_type.value!r} must be an integer greater than 0.")
            seen.add(item_type)
            normalized.append((item_type, raw_weight))
        return tuple(normalized)

    @staticmethod
    def _validate_topics(value: object) -> tuple[str, ...]:
        if isinstance(value, str | bytes) or not isinstance(value, Iterable):
            raise GenerationValidationError("Sampling requires at least one topic.")
        raw_topics = tuple(cast("Iterable[object]", value))
        topics: list[str] = []
        for topic in raw_topics:
            if not isinstance(topic, str) or not topic.strip():
                raise GenerationValidationError("Sampling requires at least one topic, and topics must not be empty.")
            cleaned = topic.strip()
            if cleaned not in topics:
                topics.append(cleaned)
        if not topics:
            raise GenerationValidationError("Sampling requires at least one topic, and topics must not be empty.")
        return tuple(topics)

    @staticmethod
    def _validate_score_range(value: object) -> tuple[int, int]:
        if not isinstance(value, tuple | list) or len(value) != _PAIR_LENGTH:
            raise GenerationValidationError("Sampling score range must be a (minimum, maximum) pair.")
        low, high = value
        if any(isinstance(endpoint, bool) or not isinstance(endpoint, int) for endpoint in (low, high)):
            raise GenerationValidationError("Sampling score range endpoints must be integers.")
        if not MIN_SCORE <= low <= MAX_SCORE or not MIN_SCORE <= high <= MAX_SCORE:
            raise GenerationValidationError(f"Sampling score range endpoints must be between {MIN_SCORE} and {MAX_SCORE}.")
        if low > high:
            raise GenerationValidationError("Sampling score range minimum must not exceed its maximum.")
        return low, high

    def to_metadata(self) -> dict[str, object]:
        """Return a JSON-friendly description of this sampling configuration."""
        return {
            "count": self.count,
            "item_type_mix": {item_type.value: weight for item_type, weight in self.item_type_mix},
            "topics": list(self.topics),
            "score_range": list(self.score_range),
        }


class SamplingStrategy(Protocol):
    """Pluggable seam that chooses generation targets for a **Run**."""

    name: str

    def sample(self, *, rubric: RubricVersion, config: SamplingConfig) -> tuple[GenerationTarget, ...]: ...


def _allocate_item_types(mix: tuple[tuple[ItemType, int], ...], count: int) -> dict[ItemType, int]:
    total_weight = sum(weight for _, weight in mix)
    base = {item_type: (weight * count) // total_weight for item_type, weight in mix}
    remainders = [(index, item_type, (weight * count) % total_weight) for index, (item_type, weight) in enumerate(mix)]
    remaining = count - sum(base.values())
    for _, item_type, _ in sorted(remainders, key=lambda item: (-item[2], item[0]))[:remaining]:
        base[item_type] += 1
    return base


def _interleave_item_types(mix: tuple[tuple[ItemType, int], ...], allocation: dict[ItemType, int], count: int) -> list[ItemType]:
    remaining = dict(allocation)
    sequence: list[ItemType] = []
    while len(sequence) < count:
        for item_type, _ in mix:
            if remaining[item_type] > 0:
                sequence.append(item_type)
                remaining[item_type] -= 1
    return sequence


def _stratified_scores(count: int, score_range: tuple[int, int]) -> list[int]:
    low, high = score_range
    if count == 1:
        return [(low + high) // 2]
    return [low + (index * (high - low)) // (count - 1) for index in range(count)]


def _quality_profile(
    dimension_names: tuple[str, ...],
    base_score: int,
    profile_index: int,
    profile_count: int,
    score_range: tuple[int, int],
) -> QualityProfile:
    low, high = score_range
    is_endpoint = profile_count == 1 or profile_index in (0, profile_count - 1)
    scores: list[tuple[str, int]] = []
    for dimension_index, dimension_name in enumerate(dimension_names):
        score = base_score
        if not is_endpoint and dimension_index > 0:
            delta = 1 if (profile_index + dimension_index) % 2 == 0 else -1
            score = max(low, min(high, base_score + delta))
        scores.append((dimension_name, score))
    return QualityProfile(tuple(scores))


def _profile_step(profile_count: int) -> int:
    for step in range(2, profile_count):
        if gcd(step, profile_count) == 1:
            return step
    return 1


def _assign_profiles_by_type(
    mix: tuple[tuple[ItemType, int], ...],
    allocation: dict[ItemType, int],
    count: int,
    profile_count: int,
) -> dict[ItemType, list[int]]:
    active_types = [item_type for item_type, _ in mix if allocation[item_type] > 0]
    column_totals = [count // profile_count + (1 if profile_index < count % profile_count else 0) for profile_index in range(profile_count)]
    remaining = list(column_totals)
    step = _profile_step(profile_count)
    assigned: dict[ItemType, list[int]] = {}
    for type_index, item_type in enumerate(active_types):
        type_count = allocation[item_type]
        offset = (type_index * profile_count) // len(active_types)
        order = [(offset + step_index * step) % profile_count for step_index in range(profile_count)]
        chosen: list[int] = []
        while len(chosen) < type_count:
            for profile_index in order:
                if len(chosen) == type_count:
                    break
                if remaining[profile_index] > 0:
                    chosen.append(profile_index)
                    remaining[profile_index] -= 1
        assigned[item_type] = sorted(chosen)
    return assigned


class StratifiedSamplingStrategy:
    """Balance targets across **Item Type** mix, topics, and **Quality Profile** levels."""

    name = "stratified"

    def sample(self, *, rubric: RubricVersion, config: SamplingConfig) -> tuple[GenerationTarget, ...]:
        """Return deterministic targets spread across the configured space."""
        dimension_names = tuple(dimension.name for dimension in rubric.dimensions)
        allocation = _allocate_item_types(config.item_type_mix, config.count)
        item_types = _interleave_item_types(config.item_type_mix, allocation, config.count)
        low, high = config.score_range
        profile_count = min(config.count, 5, high - low + 1)
        base_scores = _stratified_scores(profile_count, config.score_range)
        profiles_by_type = _assign_profiles_by_type(config.item_type_mix, allocation, config.count, profile_count)
        seen: dict[ItemType, int] = dict.fromkeys(profiles_by_type, 0)
        targets: list[GenerationTarget] = []
        for index, item_type in enumerate(item_types):
            occurrence = seen[item_type]
            seen[item_type] = occurrence + 1
            profile_index = profiles_by_type[item_type][occurrence]
            profile = _quality_profile(
                dimension_names=dimension_names,
                base_score=base_scores[profile_index],
                profile_index=profile_index,
                profile_count=profile_count,
                score_range=config.score_range,
            )
            targets.append(
                GenerationTarget(
                    quality_profile=profile,
                    item_type=item_type,
                    topic=config.topics[index % len(config.topics)],
                )
            )
        return tuple(targets)
