"""Dynamic **Experiment** selection and split configuration and resolution."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from project_planner.training.errors import ExperimentValidationError
from project_planner.training.models import TrainingExample
from project_planner.training.selection import DEFAULT_SELECTION_SEED, SelectionConfig

__all__ = [
    "DEFAULT_SPLIT_SEED",
    "DEFAULT_STRATIFY_BY",
    "ExperimentConfig",
    "ExperimentSettings",
    "ResolvedSplit",
    "SplitConfig",
    "SplitCriteria",
    "resolve_split",
]

DEFAULT_SPLIT_SEED = DEFAULT_SELECTION_SEED
DEFAULT_STRATIFY_BY: tuple[str, ...] = ("item_type", "quality_band")
_SPLIT_NAMES = ("train", "validation", "test")
_SPLIT_CRITERIA = frozenset({"item_type", "quality_band"})
_RATIO_SUM_TOLERANCE = 1e-6


def _validate_ratio(value: object, *, name: str) -> float:
    if not isinstance(value, int | float) or isinstance(value, bool) or not math.isfinite(value):
        raise ExperimentValidationError(f"Split {name} ratio must be a finite number.")
    if value < 0 or value > 1:
        raise ExperimentValidationError(f"Split {name} ratio must be between 0 and 1.")
    return float(value)


def _normalize_stratify_by(raw: object) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise ExperimentValidationError("Split stratify_by must be a list of stratification criteria.")
    criteria: list[str] = []
    for value in raw:
        normalized = str(value).strip().casefold().replace(" ", "_")
        if normalized == "band":
            normalized = "quality_band"
        if normalized == "type":
            normalized = "item_type"
        if normalized not in _SPLIT_CRITERIA:
            expected = ", ".join(sorted(_SPLIT_CRITERIA))
            raise ExperimentValidationError(f"Unknown split stratification criterion {value!r}. Expected one of: {expected}.")
        if normalized in criteria:
            raise ExperimentValidationError(f"Split stratification criterion {normalized!r} is duplicated.")
        criteria.append(normalized)
    return tuple(criteria)


@dataclass(frozen=True, slots=True, init=False)
class SplitConfig:
    """Configurable train/validation/test ratios and stratification criteria."""

    train_ratio: float
    validation_ratio: float
    test_ratio: float
    stratify_by: tuple[str, ...]

    def __init__(  # noqa: PLR0913 - ratios and aliases keep split configuration self-explanatory
        self,
        train_ratio: float = 0.7,
        validation_ratio: float = 0.15,
        test_ratio: float = 0.15,
        *,
        stratify_by: Iterable[str] | None = DEFAULT_STRATIFY_BY,
        train: float | None = None,
        validation: float | None = None,
        test: float | None = None,
        ratios: Mapping[str, float] | None = None,
    ) -> None:
        if ratios is not None:
            train_ratio = ratios.get("train", train_ratio)
            validation_ratio = ratios.get("validation", validation_ratio)
            test_ratio = ratios.get("test", test_ratio)
        if train is not None:
            train_ratio = train
        if validation is not None:
            validation_ratio = validation
        if test is not None:
            test_ratio = test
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

    @property
    def train(self) -> float:
        """Alias for the train split ratio."""
        return self.train_ratio

    @property
    def validation(self) -> float:
        """Alias for the validation split ratio."""
        return self.validation_ratio

    @property
    def test(self) -> float:
        """Alias for the test split ratio."""
        return self.test_ratio

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable split criteria mapping."""
        return {
            "train_ratio": self.train_ratio,
            "validation_ratio": self.validation_ratio,
            "test_ratio": self.test_ratio,
            "stratify_by": list(self.stratify_by),
        }


@dataclass(frozen=True, slots=True, init=False)
class ExperimentConfig:
    """Configuration used to create one reproducible **Experiment**."""

    selection: SelectionConfig
    split: SplitConfig
    seed: int
    optimizer_settings: Mapping[str, Any]
    name: str | None

    def __init__(  # noqa: PLR0913 - accepts canonical config plus naming aliases for criteria
        self,
        selection: SelectionConfig | None = None,
        split: SplitConfig | None = None,
        seed: int = DEFAULT_SPLIT_SEED,
        optimizer_settings: Mapping[str, Any] | None = None,
        name: str | None = None,
        *,
        selection_config: SelectionConfig | None = None,
        split_config: SplitConfig | None = None,
        selection_criteria: SelectionConfig | None = None,
        split_criteria: SplitConfig | None = None,
    ) -> None:
        resolved_selection = selection or selection_config or selection_criteria or SelectionConfig()
        resolved_split = split or split_config or split_criteria or SplitConfig()
        resolved_settings: Mapping[str, Any] = {} if optimizer_settings is None else optimizer_settings
        if not isinstance(resolved_selection, SelectionConfig):
            raise ExperimentValidationError("Experiment selection must be a SelectionConfig.")
        if not isinstance(resolved_split, SplitConfig):
            raise ExperimentValidationError("Experiment split must be a SplitConfig.")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise ExperimentValidationError("Experiment seed must be a whole number.")
        if not isinstance(resolved_settings, Mapping):
            raise ExperimentValidationError("Experiment optimizer settings must be a mapping.")
        cleaned_name: str | None = None
        if name is not None:
            if not isinstance(name, str):
                raise ExperimentValidationError("Experiment name must be a string.")
            cleaned_name = name.strip()
            if not cleaned_name:
                raise ExperimentValidationError("Experiment name must not be empty.")
        object.__setattr__(self, "selection", resolved_selection)
        object.__setattr__(self, "split", resolved_split)
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "optimizer_settings", MappingProxyType(dict(resolved_settings)))
        object.__setattr__(self, "name", cleaned_name)


@dataclass(frozen=True, slots=True)
class ResolvedSplit:
    """Resolved train, validation, and test item IDs for one **Experiment**."""

    train_item_ids: tuple[int, ...]
    validation_item_ids: tuple[int, ...]
    test_item_ids: tuple[int, ...]


ExperimentSettings = ExperimentConfig
SplitCriteria = SplitConfig


def _allocate_split_counts(size: int, config: SplitConfig) -> tuple[int, int, int]:
    ratios = (config.train_ratio, config.validation_ratio, config.test_ratio)
    raw = [size * ratio for ratio in ratios]
    counts = [math.floor(value) for value in raw]
    remaining = size - sum(counts)
    order = sorted(range(len(raw)), key=lambda index: (-(raw[index] - counts[index]), index))
    for index in order[:remaining]:
        counts[index] += 1
    return counts[0], counts[1], counts[2]


def _allocate_across_cells(cell_sizes: Sequence[int], total: int) -> list[int]:
    """Allocate ``total`` items across cells proportionally to their remaining sizes."""
    if total <= 0 or not cell_sizes:
        return [0 for _ in cell_sizes]
    total_size = sum(cell_sizes)
    if total >= total_size:
        return list(cell_sizes)
    raw = [size * total / total_size for size in cell_sizes]
    counts = [math.floor(value) for value in raw]
    remaining = total - sum(counts)
    order = sorted(range(len(raw)), key=lambda index: (-(raw[index] - counts[index]), index))
    for index in order[:remaining]:
        counts[index] += 1
    return counts


def _stratification_key(example: TrainingExample, stratify_by: tuple[str, ...]) -> tuple[str, ...]:
    values: list[str] = []
    for criterion in stratify_by:
        if criterion == "item_type":
            values.append(example.item.item_type)
        else:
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
        unique.setdefault(example.item.id, example)
    cells: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for item_id in sorted(unique):
        cells[_stratification_key(unique[item_id], config.stratify_by)].append(item_id)
    ordered_keys = sorted(cells)
    remaining_by_cell: list[list[int]] = []
    for key in ordered_keys:
        namespace = "|".join(key)
        ids = sorted(
            cells[key],
            key=lambda item_id: hashlib.sha256(f"split:{seed}:{namespace}:{item_id}".encode()).digest(),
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
