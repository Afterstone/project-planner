"""Pluggable **Sampling Strategy** seam for generation targets."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Protocol

from project_planner.training.errors import GenerationValidationError, TriageValidationError
from project_planner.training.models import QualityProfile, RubricVersion, normalize_item_type

__all__ = [
    "ITEM_TYPES",
    "GenerationTarget",
    "SamplingConfig",
    "SamplingStrategy",
    "StratifiedSamplingStrategy",
]

ITEM_TYPES: tuple[str, ...] = ("user_story", "bug", "incident", "change_request", "issue")


def _clean_string(value: object, *, field: str) -> str:
    if not isinstance(value, str):
        raise GenerationValidationError(f"{field} must be a string, got {type(value).__name__}.")
    cleaned = value.strip()
    if not cleaned:
        raise GenerationValidationError(f"{field} must not be empty.")
    return cleaned


@dataclass(frozen=True, slots=True)
class GenerationTarget:
    """One sampled target: a **Quality Profile**, **Item Type**, and topic."""

    quality_profile: QualityProfile
    item_type: str
    topic: str

    def __post_init__(self) -> None:
        if not isinstance(self.quality_profile, QualityProfile):
            raise GenerationValidationError("A generation target requires a Quality Profile.")
        try:
            item_type = normalize_item_type(self.item_type)
        except TriageValidationError as exc:
            raise GenerationValidationError(f"Sampling Item Type is invalid: {exc}") from exc
        topic = _clean_string(self.topic, field="Sampling topic")
        object.__setattr__(self, "item_type", item_type)
        object.__setattr__(self, "topic", topic)


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    """User-configurable settings for choosing generation targets."""

    count: int
    item_types: Mapping[str, int]
    topics: tuple[str, ...]
    quality_profiles: tuple[QualityProfile, ...]

    def __post_init__(self) -> None:
        if isinstance(self.count, bool) or not isinstance(self.count, int) or self.count <= 0:
            raise GenerationValidationError("Sampling count must be a positive whole number.")
        object.__setattr__(self, "item_types", _validated_item_types(self.item_types))
        object.__setattr__(self, "topics", _validated_topics(self.topics))
        object.__setattr__(self, "quality_profiles", _validated_profiles(self.quality_profiles))

    def validate_against(self, rubric_version: RubricVersion) -> None:
        """Ensure every **Quality Profile** targets exactly the **Rubric** dimensions."""
        expected = tuple(dimension.name for dimension in rubric_version.dimensions)
        expected_set = set(expected)
        for index, profile in enumerate(self.quality_profiles, start=1):
            missing = [name for name in expected if name not in profile.targets]
            unknown = [name for name in profile.targets if name not in expected_set]
            if missing or unknown:
                details: list[str] = []
                if missing:
                    details.append(f"missing: {', '.join(missing)}")
                if unknown:
                    details.append(f"unknown: {', '.join(unknown)}")
                raise GenerationValidationError(
                    f"Quality Profile #{index} targets must match the active Rubric Version dimensions ({', '.join(expected)}); {'; '.join(details)}."
                )

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable sampling configuration for persistence and provenance."""
        return {
            "count": self.count,
            "item_types": dict(self.item_types),
            "topics": list(self.topics),
            "quality_profiles": [
                {
                    "targets": dict(profile.targets),
                    "aggregate_target": profile.aggregate_target,
                }
                for profile in self.quality_profiles
            ],
        }


def _validated_item_types(raw: object) -> Mapping[str, int]:
    if not isinstance(raw, Mapping) or not raw:
        raise GenerationValidationError("Sampling must configure at least one Item Type with a positive mix weight.")
    cleaned: dict[str, int] = {}
    for raw_type, raw_weight in raw.items():
        try:
            item_type = normalize_item_type(raw_type)
        except TriageValidationError as exc:
            raise GenerationValidationError(f"Sampling Item Type is invalid: {exc}") from exc
        if item_type in cleaned:
            raise GenerationValidationError(f"Sampling Item Type {item_type!r} is duplicated.")
        if isinstance(raw_weight, bool) or not isinstance(raw_weight, int) or raw_weight <= 0:
            raise GenerationValidationError(f"Sampling mix weight for Item Type {item_type!r} must be a positive whole number.")
        cleaned[item_type] = raw_weight
    return MappingProxyType(cleaned)


def _validated_topics(raw: object) -> tuple[str, ...]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise GenerationValidationError("Sampling must provide a list of topics.")
    topics: list[str] = []
    seen: dict[str, str] = {}
    for value in raw:
        topic = _clean_string(value, field="Sampling topic")
        key = topic.casefold()
        previous = seen.get(key)
        if previous is not None:
            raise GenerationValidationError(f"Sampling topic {topic!r} duplicates {previous!r}.")
        seen[key] = topic
        topics.append(topic)
    if not topics:
        raise GenerationValidationError("Sampling must configure at least one topic.")
    return tuple(topics)


def _validated_profiles(raw: object) -> tuple[QualityProfile, ...]:
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise GenerationValidationError("Sampling must provide a list of Quality Profiles.")
    profiles = tuple(raw)
    if not profiles:
        raise GenerationValidationError("Sampling must configure at least one Quality Profile.")
    if any(not isinstance(profile, QualityProfile) for profile in profiles):
        raise GenerationValidationError("Sampling Quality Profiles must be QualityProfile instances.")
    return profiles


class SamplingStrategy(Protocol):
    """Pluggable collaborator that chooses **Quality Profile** x **Item Type** targets."""

    def sample(self, rubric_version: RubricVersion, config: SamplingConfig) -> tuple[GenerationTarget, ...]: ...


def _allocate_counts(weights: Mapping[str, int], total: int) -> tuple[tuple[str, int], ...]:
    total_weight = sum(weights.values())
    raw = [(item_type, weight * total / total_weight) for item_type, weight in weights.items()]
    allocations = {item_type: int(value) for item_type, value in raw}
    remaining = total - sum(allocations.values())
    ranked = sorted(range(len(raw)), key=lambda index: (-(raw[index][1] - int(raw[index][1])), index))
    for index in ranked[:remaining]:
        allocations[raw[index][0]] += 1
    return tuple((item_type, allocations[item_type]) for item_type in weights)


class StratifiedSamplingStrategy:
    """Balance targets across **Quality Profile**, **Item Type** mix, and topics.

    Item Type counts follow the configured mix weights using largest-remainder allocation.
    Quality Profiles and topics are then cycled across the allocated targets so that the
    resulting generation set covers the target space evenly.
    """

    name = "stratified"

    def sample(self, rubric_version: RubricVersion, config: SamplingConfig) -> tuple[GenerationTarget, ...]:
        config.validate_against(rubric_version)
        profiles = config.quality_profiles
        topics = config.topics
        targets: list[GenerationTarget] = []
        index = 0
        for item_type, item_type_count in _allocate_counts(config.item_types, config.count):
            for _ in range(item_type_count):
                targets.append(
                    GenerationTarget(
                        quality_profile=profiles[index % len(profiles)],
                        item_type=item_type,
                        topic=topics[index % len(topics)],
                    )
                )
                index += 1
        return tuple(targets)
