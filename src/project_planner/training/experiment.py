"""Dynamic **Experiment** selection and split configuration and resolution."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from project_planner.training._normalization import normalize_iterable
from project_planner.training.allocation import allocate_largest_remainder
from project_planner.training.errors import ExperimentValidationError
from project_planner.training.models import SplitMembership, TrainingExample
from project_planner.training.selection import DEFAULT_SELECTION_SEED, SelectionConfig, seeded_order_digest

__all__ = [
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_STRATIFY_BY",
    "DEFAULT_TEST_RATIO",
    "DEFAULT_TRAIN_RATIO",
    "DEFAULT_VALIDATION_RATIO",
    "ExperimentConfig",
    "ResolvedSplit",
    "SplitConfig",
    "StratificationCriterion",
    "resolve_split",
]

DEFAULT_SPLIT_SEED = DEFAULT_SELECTION_SEED
DEFAULT_TRAIN_RATIO = 0.7
DEFAULT_VALIDATION_RATIO = 0.15
DEFAULT_TEST_RATIO = 0.15
_RATIO_SUM_TOLERANCE = 1e-6


class StratificationCriterion(StrEnum):
    """Supported split stratification criteria."""

    ITEM_TYPE = "item_type"
    QUALITY_BAND = "quality_band"


DEFAULT_STRATIFY_BY: tuple[StratificationCriterion, ...] = (
    StratificationCriterion.ITEM_TYPE,
    StratificationCriterion.QUALITY_BAND,
)


def _validate_ratio(value: object, *, name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise ExperimentValidationError(f"Split {name} ratio must be a finite number.")
    if value < 0 or value > 1:
        raise ExperimentValidationError(f"Split {name} ratio must be between 0 and 1.")
    return float(value)


def _normalize_stratification_criterion(value: object) -> StratificationCriterion:
    if isinstance(value, StratificationCriterion):
        return value
    normalized = str(value).strip().casefold().replace(" ", "_")
    try:
        return StratificationCriterion(normalized)
    except ValueError as exc:
        expected = ", ".join(criterion.value for criterion in StratificationCriterion)
        raise ExperimentValidationError(f"Unknown split stratification criterion {value!r}. Expected one of: {expected}.") from exc


def _normalize_stratify_by(raw: object) -> tuple[StratificationCriterion, ...]:
    if raw is None:
        return ()
    criteria = normalize_iterable(
        raw,
        error_type=ExperimentValidationError,
        not_iterable_message="Split stratify_by must be a list of stratification criteria.",
        normalize=_normalize_stratification_criterion,
        dedupe=False,
    )
    if criteria is None:
        return ()
    seen: set[StratificationCriterion] = set()
    for criterion in criteria:
        if criterion in seen:
            raise ExperimentValidationError(f"Split stratification criterion {criterion.value!r} is duplicated.")
        seen.add(criterion)
    return criteria


@dataclass(frozen=True, slots=True)
class SplitConfig:
    """Configurable train/validation/test ratios and stratification criteria."""

    train_ratio: float
    validation_ratio: float
    test_ratio: float
    stratify_by: tuple[StratificationCriterion, ...]

    def __init__(
        self,
        train_ratio: float = DEFAULT_TRAIN_RATIO,
        validation_ratio: float = DEFAULT_VALIDATION_RATIO,
        test_ratio: float = DEFAULT_TEST_RATIO,
        *,
        stratify_by: Iterable[StratificationCriterion | str] | None = DEFAULT_STRATIFY_BY,
    ) -> None:
        checked_train = _validate_ratio(train_ratio, name="train")
        checked_validation = _validate_ratio(validation_ratio, name="validation")
        checked_test = _validate_ratio(test_ratio, name="test")
        total = checked_train + checked_validation + checked_test
        if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=_RATIO_SUM_TOLERANCE):
            raise ExperimentValidationError("Split train, validation, and test ratios must sum to 1.")
        object.__setattr__(self, "train_ratio", checked_train)
        object.__setattr__(self, "validation_ratio", checked_validation)
        object.__setattr__(self, "test_ratio", checked_test)
        object.__setattr__(self, "stratify_by", _normalize_stratify_by(stratify_by))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable split criteria mapping."""
        return {
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "stratify_by": [criterion.value for criterion in self.stratify_by],
        }


@dataclass(frozen=True, slots=True, init=False)
class ExperimentConfig:
    """Configuration used to create one reproducible **Experiment**."""

    selection: SelectionConfig
    split: SplitConfig
    seed: int
    optimizer_settings: Mapping[str, Any]
    metrics: Mapping[str, Any]
    name: str | None
    triager_artifact: str | None

    def __init__(  # noqa: C901, PLR0913, PLR0917 - configuration accepts independent experiment settings
        self,
        selection: SelectionConfig | None = None,
        split: SplitConfig | None = None,
        seed: int = DEFAULT_SPLIT_SEED,
        optimizer_settings: Mapping[str, Any] | None = None,
        metrics: Mapping[str, Any] | None = None,
        name: str | None = None,
        triager_artifact: str | None = None,
    ) -> None:
        resolved_selection = SelectionConfig() if selection is None else selection
        resolved_split = SplitConfig() if split is None else split
        resolved_settings: Mapping[str, Any] = {} if optimizer_settings is None else optimizer_settings
        resolved_metrics: Mapping[str, Any] = {} if metrics is None else metrics
        if not isinstance(resolved_selection, SelectionConfig):
            raise ExperimentValidationError("Experiment selection must be a SelectionConfig.")
        if not isinstance(resolved_split, SplitConfig):
            raise ExperimentValidationError("Experiment split must be a SplitConfig.")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ExperimentValidationError("Experiment seed must be a whole number.")
        if not isinstance(resolved_settings, Mapping):
            raise ExperimentValidationError("Experiment optimizer settings must be a mapping.")
        if not isinstance(resolved_metrics, Mapping):
            raise ExperimentValidationError("Experiment metrics must be a mapping.")
        cleaned_name: str | None = None
        if name is not None:
            if not isinstance(name, str):
                raise ExperimentValidationError("Experiment name must be a string.")
            cleaned_name = name.strip()
            if not cleaned_name:
                raise ExperimentValidationError("Experiment name must not be empty.")
        cleaned_artifact: str | None = None
        if triager_artifact is not None:
            if not isinstance(triager_artifact, str):
                raise ExperimentValidationError("Experiment Triager artifact must be a string.")
            cleaned_artifact = triager_artifact.strip()
            if not cleaned_artifact:
                raise ExperimentValidationError("Experiment Triager artifact must not be empty.")
        object.__setattr__(self, "selection", resolved_selection)
        object.__setattr__(self, "split", resolved_split)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "optimizer_settings", MappingProxyType(dict(resolved_settings)))
        object.__setattr__(self, "metrics", MappingProxyType(dict(resolved_metrics)))
        object.__setattr__(self, "name", cleaned_name)
        object.__setattr__(self, "triager_artifact", cleaned_artifact)


ResolvedSplit = SplitMembership


def _allocate_split_counts(size: int, config: SplitConfig) -> tuple[int, int, int]:
    counts = allocate_largest_remainder(size, (config.train_ratio, config.validation_ratio, config.test_ratio))
    return counts[0], counts[1], counts[2]


def _allocate_across_cells(cell_sizes: Sequence[int], total: int) -> list[int]:
    """Allocate ``total`` items across cells proportionally to their remaining sizes."""
    if total <= 0 or not cell_sizes:
        return [0 for _ in cell_sizes]
    total_size = sum(cell_sizes)
    if total >= total_size:
        return list(cell_sizes)
    return allocate_largest_remainder(total, [float(size) for size in cell_sizes])


def _stratification_key(example: TrainingExample, stratify_by: tuple[StratificationCriterion, ...]) -> tuple[str, ...]:
    values: list[str] = []
    for criterion in stratify_by:
        match criterion:
            case StratificationCriterion.ITEM_TYPE:
                values.append(example.item_type)
            case StratificationCriterion.QUALITY_BAND:
                values.append(example.quality_band.value)
    return tuple(values)


def resolve_split(
    examples: Sequence[TrainingExample],
    config: SplitConfig,
    seed: int,
) -> ResolvedSplit:
    """Resolve a deterministic stratified train/validation/test split for ``examples``."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ExperimentValidationError("Experiment seed must be a whole number.")
    unique: dict[int, TrainingExample] = {}
    for example in examples:
        unique.setdefault(example.item_id, example)
    cells: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for item_id in sorted(unique):
        cells[_stratification_key(unique[item_id], config.stratify_by)].append(item_id)
    ordered_keys = sorted(cells)
    remaining_by_cell: list[list[int]] = []
    for key in ordered_keys:
        namespace = f"split:{'|'.join(key)}"
        ids = sorted(
            cells[key],
            key=lambda item_id: seeded_order_digest(namespace, seed, item_id),
        )
        remaining_by_cell.append(ids)
    global_counts = _allocate_split_counts(len(unique), config)
    split_ids: list[list[int]] = [[], [], []]
    for split_index, target_count in enumerate(global_counts):
        counts = _allocate_across_cells([len(ids) for ids in remaining_by_cell], target_count)
        for cell_index, count in enumerate(counts):
            if count <= 0:
                continue
            split_ids[split_index].extend(remaining_by_cell[cell_index][:count])
            remaining_by_cell[cell_index] = remaining_by_cell[cell_index][count:]
    train_ids, validation_ids, test_ids = split_ids
    return ResolvedSplit(
        train_item_ids=tuple(sorted(train_ids)),
        validation_item_ids=tuple(sorted(validation_ids)),
        test_item_ids=tuple(sorted(test_ids)),
    )
