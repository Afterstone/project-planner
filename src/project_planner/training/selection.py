"""Pluggable **Selection Strategy** seam for choosing **Training Examples**."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from project_planner.training.errors import SelectionValidationError, TriageValidationError
from project_planner.training.models import (
    DEFAULT_TARGET_GRADE_TOLERANCE,
    QualityBand,
    TrainingExample,
    normalize_item_type,
)

__all__ = [
    "DEFAULT_SELECTION_SEED",
    "DefaultSelectionStrategy",
    "RejectionSamplingSelectionStrategy",
    "SelectionConfig",
    "SelectionCriteria",
    "SelectionResult",
    "SelectionStrategy",
    "StratifiedSelectionStrategy",
]

DEFAULT_SELECTION_SEED = 0


def _validate_cap(value: object, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SelectionValidationError(f"{name} must be a positive whole number.")
    return value


def _normalize_item_types(raw: object) -> tuple[str, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise SelectionValidationError("Selection item_types must be a list of Item Types.")
    normalized: list[str] = []
    for value in raw:
        try:
            item_type = normalize_item_type(value)
        except TriageValidationError as exc:
            raise SelectionValidationError(f"Selection Item Type is invalid: {exc}") from exc
        if item_type not in normalized:
            normalized.append(item_type)
    if not normalized:
        raise SelectionValidationError("Selection must include at least one Item Type when item_types is configured.")
    return tuple(normalized)


def _normalize_quality_bands(raw: object) -> tuple[QualityBand, ...] | None:
    if raw is None:
        return None
    if isinstance(raw, str | bytes) or not isinstance(raw, Iterable):
        raise SelectionValidationError("Selection quality_bands must be a list of quality bands.")
    bands: list[QualityBand] = []
    for value in raw:
        if isinstance(value, QualityBand):
            band = value
        else:
            try:
                band = QualityBand(str(value).strip().casefold())
            except ValueError as exc:
                expected = ", ".join(member.value for member in QualityBand)
                raise SelectionValidationError(f"Unknown quality band {value!r}. Expected one of: {expected}.") from exc
        if band not in bands:
            bands.append(band)
    if not bands:
        raise SelectionValidationError("Selection must include at least one quality band when quality_bands is configured.")
    return tuple(bands)


@dataclass(frozen=True, slots=True, init=False)
class SelectionConfig:
    """User-configurable criteria for a **Selection Strategy** run.

    The default strategy filters out grading failures (Format Adherence failures), excludes
    target-grade disagreements beyond ``tolerance``, and optionally caps/balances counts across
    **Item Type** x quality band cells.
    """

    tolerance: float
    max_per_cell: int | None
    max_per_item_type: int | None
    max_per_quality_band: int | None
    max_total: int | None
    seed: int
    balance: bool
    exclude_format_failures: bool
    item_types: tuple[str, ...] | None
    quality_bands: tuple[QualityBand, ...] | None

    def __init__(  # noqa: PLR0913 - criteria expose independent selection knobs and aliases
        self,
        tolerance: float = DEFAULT_TARGET_GRADE_TOLERANCE,
        *,
        max_per_cell: int | None = None,
        max_per_item_type: int | None = None,
        max_per_quality_band: int | None = None,
        max_total: int | None = None,
        seed: int = DEFAULT_SELECTION_SEED,
        balance: bool = True,
        exclude_format_failures: bool = True,
        item_types: Iterable[str] | None = None,
        quality_bands: Iterable[QualityBand | str] | None = None,
        max_per_type: int | None = None,
        max_per_band: int | None = None,
        max_count: int | None = None,
        count: int | None = None,
        disagreement_tolerance: float | None = None,
        exclude_grading_failures: bool | None = None,
    ) -> None:
        if disagreement_tolerance is not None:
            tolerance = disagreement_tolerance
        if not isinstance(tolerance, int | float) or isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
            raise SelectionValidationError("Target-grade disagreement tolerance must be a finite number of 0 or greater.")
        resolved_item_type_cap = max_per_item_type if max_per_item_type is not None else max_per_type
        resolved_quality_band_cap = max_per_quality_band if max_per_quality_band is not None else max_per_band
        resolved_total = next((value for value in (max_total, max_count, count) if value is not None), None)
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SelectionValidationError("Selection seed must be a whole number.")
        if not isinstance(balance, bool):
            raise SelectionValidationError("Selection balance must be true or false.")
        if exclude_grading_failures is not None:
            exclude_format_failures = exclude_grading_failures
        if not isinstance(exclude_format_failures, bool):
            raise SelectionValidationError("Selection exclude_format_failures must be true or false.")
        object.__setattr__(self, "tolerance", float(tolerance))
        object.__setattr__(self, "max_per_cell", _validate_cap(max_per_cell, name="max_per_cell"))
        object.__setattr__(self, "max_per_item_type", _validate_cap(resolved_item_type_cap, name="max_per_item_type"))
        object.__setattr__(self, "max_per_quality_band", _validate_cap(resolved_quality_band_cap, name="max_per_quality_band"))
        object.__setattr__(self, "max_total", _validate_cap(resolved_total, name="max_total"))
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "balance", balance)
        object.__setattr__(self, "exclude_format_failures", exclude_format_failures)
        object.__setattr__(self, "item_types", _normalize_item_types(item_types))
        object.__setattr__(self, "quality_bands", _normalize_quality_bands(quality_bands))

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-serializable selection criteria mapping."""
        return {
            "tolerance": self.tolerance,
            "max_per_cell": self.max_per_cell,
            "max_per_item_type": self.max_per_item_type,
            "max_per_quality_band": self.max_per_quality_band,
            "max_total": self.max_total,
            "seed": self.seed,
            "balance": self.balance,
            "exclude_format_failures": self.exclude_format_failures,
            "item_types": None if self.item_types is None else list(self.item_types),
            "quality_bands": None if self.quality_bands is None else [band.value for band in self.quality_bands],
        }


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """The item IDs considered and chosen by a **Selection Strategy** run."""

    selected_examples: tuple[TrainingExample, ...]
    considered_item_ids: tuple[int, ...]
    selected_item_ids: tuple[int, ...]


SelectionCriteria = SelectionConfig


class SelectionStrategy(Protocol):
    """Pluggable collaborator that chooses and balances **Training Examples**."""

    def select(self, examples: Sequence[TrainingExample], config: SelectionConfig) -> SelectionResult: ...


def _is_grading_failure(example: TrainingExample) -> bool:
    """Return whether the independent **Grading** failed its Format Adherence diagnostic."""
    return example.grading.format_adherence is False


def _eligible_examples(examples: Sequence[TrainingExample], config: SelectionConfig) -> list[TrainingExample]:
    allowed_types = None if config.item_types is None else set(config.item_types)
    allowed_bands = None if config.quality_bands is None else set(config.quality_bands)
    eligible: list[TrainingExample] = []
    seen: set[int] = set()
    for example in sorted(examples, key=lambda candidate: candidate.item.id):
        item_id = example.item.id
        if item_id in seen:
            continue
        seen.add(item_id)
        if config.exclude_format_failures and _is_grading_failure(example):
            continue
        if example.has_target_grade_disagreement(tolerance=config.tolerance) is True:
            continue
        if allowed_types is not None and example.item.item_type not in allowed_types:
            continue
        if allowed_bands is not None and example.quality_band not in allowed_bands:
            continue
        eligible.append(example)
    return eligible


def _cell_key(example: TrainingExample) -> tuple[str, QualityBand]:
    return (example.item.item_type, example.quality_band)


def _seeded_order_key(seed: int, example: TrainingExample, *, namespace: str) -> bytes:
    payload = f"{namespace}:{seed}:{example.item.id}".encode()
    return hashlib.sha256(payload).digest()


class _CappedSelection:
    """Track per-cell, per-Item-Type, per-band, and total caps."""

    def __init__(self, config: SelectionConfig) -> None:
        self._config = config
        self._cell_counts: dict[tuple[str, QualityBand], int] = defaultdict(int)
        self._type_counts: dict[str, int] = defaultdict(int)
        self._band_counts: dict[QualityBand, int] = defaultdict(int)
        self._total = 0

    def allows(self, example: TrainingExample) -> bool:
        key = _cell_key(example)
        if self._config.max_per_cell is not None and self._cell_counts[key] >= self._config.max_per_cell:
            return False
        if self._config.max_per_item_type is not None and self._type_counts[example.item.item_type] >= self._config.max_per_item_type:
            return False
        if self._config.max_per_quality_band is not None and self._band_counts[example.quality_band] >= self._config.max_per_quality_band:
            return False
        return self._config.max_total is None or self._total < self._config.max_total

    def add(self, example: TrainingExample) -> None:
        self._cell_counts[_cell_key(example)] += 1
        self._type_counts[example.item.item_type] += 1
        self._band_counts[example.quality_band] += 1
        self._total += 1

    @property
    def full(self) -> bool:
        return self._config.max_total is not None and self._total >= self._config.max_total


def _result(selected: Sequence[TrainingExample], examples: Sequence[TrainingExample]) -> SelectionResult:
    selected_examples = tuple(sorted(selected, key=lambda example: example.item.id))
    considered_item_ids = tuple(sorted({example.item.id for example in examples}))
    selected_item_ids = tuple(example.item.id for example in selected_examples)
    return SelectionResult(
        selected_examples=selected_examples,
        considered_item_ids=considered_item_ids,
        selected_item_ids=selected_item_ids,
    )


class StratifiedSelectionStrategy:
    """Balance and cap **Training Examples** across **Item Type** x quality band cells.

    Filtered candidates are shuffled deterministically per cell, then selected round-robin across
    the sorted cells so counts stay as even as available data and configured caps allow.
    """

    name = "stratified"

    def select(self, examples: Sequence[TrainingExample], config: SelectionConfig) -> SelectionResult:
        eligible = _eligible_examples(examples, config)
        cells: dict[tuple[str, QualityBand], list[TrainingExample]] = defaultdict(list)
        for example in eligible:
            cells[_cell_key(example)].append(example)
        ordered_cells: list[list[TrainingExample]] = []
        for key in sorted(cells, key=lambda cell: (cell[0], cell[1].value)):
            cell_examples = sorted(
                cells[key],
                key=lambda example: _seeded_order_key(config.seed, example, namespace="stratified"),
            )
            ordered_cells.append(cell_examples)
        caps = _CappedSelection(config)
        selected: list[TrainingExample] = []
        if not config.balance:
            ordered_cells = [sorted((example for cell in ordered_cells for example in cell), key=lambda example: example.item.id)]
        indexes = [0] * len(ordered_cells)
        while not caps.full:
            progressed = False
            for cell_index, cell_examples in enumerate(ordered_cells):
                if caps.full:
                    break
                while indexes[cell_index] < len(cell_examples):
                    candidate = cell_examples[indexes[cell_index]]
                    indexes[cell_index] += 1
                    if caps.allows(candidate):
                        caps.add(candidate)
                        selected.append(candidate)
                        progressed = True
                        break
            if not progressed:
                break
        return _result(selected, examples)


class RejectionSamplingSelectionStrategy:
    """Select deterministically shuffled candidates while rejecting those that exceed caps."""

    name = "rejection"

    def select(self, examples: Sequence[TrainingExample], config: SelectionConfig) -> SelectionResult:
        candidates = sorted(
            _eligible_examples(examples, config),
            key=lambda example: _seeded_order_key(config.seed, example, namespace="rejection"),
        )
        caps = _CappedSelection(config)
        selected: list[TrainingExample] = []
        for candidate in candidates:
            if caps.full:
                break
            if caps.allows(candidate):
                caps.add(candidate)
                selected.append(candidate)
        return _result(selected, examples)


DefaultSelectionStrategy = StratifiedSelectionStrategy
