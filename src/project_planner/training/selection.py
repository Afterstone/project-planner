"""Pluggable **Selection Strategy** seam for choosing **Training Examples**."""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from project_planner.training._normalization import normalize_iterable
from project_planner.training.errors import SelectionValidationError, TriageValidationError
from project_planner.training.models import (
    DEFAULT_TARGET_GRADE_TOLERANCE,
    QualityBand,
    TrainingExample,
    normalize_item_type,
)

__all__ = [
    "DEFAULT_MAX_PER_CELL",
    "DEFAULT_SELECTION_SEED",
    "RandomCappedSelectionStrategy",
    "SelectionConfig",
    "SelectionResult",
    "SelectionStrategy",
    "StratifiedSelectionStrategy",
]

DEFAULT_SELECTION_SEED = 0
DEFAULT_MAX_PER_CELL = 10


def _validate_cap(value: object, *, name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise SelectionValidationError(f"{name} must be a positive whole number.")
    return value


def _normalize_item_type(value: object) -> str:
    try:
        return normalize_item_type(value)
    except TriageValidationError as exc:
        raise SelectionValidationError(f"Selection Item Type is invalid: {exc}") from exc


def _normalize_quality_band(value: object) -> QualityBand:
    if isinstance(value, QualityBand):
        return value
    try:
        return QualityBand(str(value).strip().casefold())
    except ValueError as exc:
        expected = ", ".join(member.value for member in QualityBand)
        raise SelectionValidationError(f"Unknown quality band {value!r}. Expected one of: {expected}.") from exc


@dataclass(frozen=True, slots=True, init=False)
class SelectionConfig:
    """User-configurable criteria for a **Selection Strategy** run.

    The default strategy filters out **Format Adherence** failures, excludes target-grade
    disagreements beyond ``tolerance``, and caps/balances counts across **Item Type** x quality
    band cells.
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
    strategy: str | None

    def __init__(  # noqa: PLR0913 - criteria expose independent selection knobs
        self,
        tolerance: float = DEFAULT_TARGET_GRADE_TOLERANCE,
        *,
        max_per_cell: int | None = DEFAULT_MAX_PER_CELL,
        max_per_item_type: int | None = None,
        max_per_quality_band: int | None = None,
        max_total: int | None = None,
        seed: int = DEFAULT_SELECTION_SEED,
        balance: bool = True,
        exclude_format_failures: bool = True,
        item_types: tuple[str, ...] | list[str] | None = None,
        quality_bands: tuple[QualityBand | str, ...] | list[QualityBand | str] | None = None,
        strategy: str | None = None,
    ) -> None:
        if not isinstance(tolerance, int | float) or isinstance(tolerance, bool) or not math.isfinite(tolerance) or tolerance < 0:
            raise SelectionValidationError("Target-grade disagreement tolerance must be a finite number of 0 or greater.")
        if isinstance(seed, bool) or not isinstance(seed, int):
            raise SelectionValidationError("Selection seed must be a whole number.")
        if not isinstance(balance, bool):
            raise SelectionValidationError("Selection balance must be true or false.")
        if not isinstance(exclude_format_failures, bool):
            raise SelectionValidationError("Selection exclude_format_failures must be true or false.")
        if strategy is not None and (not isinstance(strategy, str) or not strategy.strip()):
            raise SelectionValidationError("Selection strategy must be a non-empty string when provided.")
        object.__setattr__(self, "tolerance", float(tolerance))
        object.__setattr__(self, "max_per_cell", _validate_cap(max_per_cell, name="max_per_cell"))
        object.__setattr__(self, "max_per_item_type", _validate_cap(max_per_item_type, name="max_per_item_type"))
        object.__setattr__(self, "max_per_quality_band", _validate_cap(max_per_quality_band, name="max_per_quality_band"))
        object.__setattr__(self, "max_total", _validate_cap(max_total, name="max_total"))
        object.__setattr__(self, "seed", seed)
        object.__setattr__(self, "balance", balance)
        object.__setattr__(self, "exclude_format_failures", exclude_format_failures)
        object.__setattr__(
            self,
            "item_types",
            normalize_iterable(
                item_types,
                error_type=SelectionValidationError,
                not_iterable_message="Selection item_types must be a list of Item Types.",
                normalize=_normalize_item_type,
                empty_message="Selection must include at least one Item Type when item_types is configured.",
            ),
        )
        object.__setattr__(
            self,
            "quality_bands",
            normalize_iterable(
                quality_bands,
                error_type=SelectionValidationError,
                not_iterable_message="Selection quality_bands must be a list of quality bands.",
                normalize=_normalize_quality_band,
                empty_message="Selection must include at least one quality band when quality_bands is configured.",
            ),
        )
        object.__setattr__(self, "strategy", None if strategy is None else strategy.strip())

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
            "strategy": self.strategy,
        }


@dataclass(frozen=True, slots=True)
class SelectionResult:
    """The item IDs considered and chosen by a **Selection Strategy** run."""

    selected_examples: tuple[TrainingExample, ...]
    considered_item_ids: tuple[int, ...]
    selected_item_ids: tuple[int, ...]


class SelectionStrategy(Protocol):
    """Pluggable collaborator that chooses and balances **Training Examples**."""

    def select(self, examples: Sequence[TrainingExample], config: SelectionConfig) -> SelectionResult: ...


def _eligible_examples(examples: Sequence[TrainingExample], config: SelectionConfig) -> list[TrainingExample]:
    allowed_types = None if config.item_types is None else set(config.item_types)
    allowed_bands = None if config.quality_bands is None else set(config.quality_bands)
    eligible: list[TrainingExample] = []
    seen: set[int] = set()
    for example in sorted(examples, key=lambda candidate: candidate.item_id):
        item_id = example.item_id
        if item_id in seen:
            continue
        seen.add(item_id)
        if config.exclude_format_failures and example.is_format_adherence_failure:
            continue
        if example.has_target_grade_disagreement(tolerance=config.tolerance) is True:
            continue
        if allowed_types is not None and example.item_type not in allowed_types:
            continue
        if allowed_bands is not None and example.quality_band not in allowed_bands:
            continue
        eligible.append(example)
    return eligible


def _cell_key(example: TrainingExample) -> tuple[str, QualityBand]:
    return (example.item_type, example.quality_band)


def seeded_order_digest(namespace: str, seed: int, item_id: int) -> bytes:
    """Return a deterministic digest used to order items for a seed and namespace."""
    return hashlib.sha256(f"{namespace}:{seed}:{item_id}".encode()).digest()


def _seeded_order_key(seed: int, example: TrainingExample, *, namespace: str) -> bytes:
    return seeded_order_digest(namespace, seed, example.item_id)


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
        if self._config.max_per_item_type is not None and self._type_counts[example.item_type] >= self._config.max_per_item_type:
            return False
        if self._config.max_per_quality_band is not None and self._band_counts[example.quality_band] >= self._config.max_per_quality_band:
            return False
        return self._config.max_total is None or self._total < self._config.max_total

    def add(self, example: TrainingExample) -> None:
        self._cell_counts[_cell_key(example)] += 1
        self._type_counts[example.item_type] += 1
        self._band_counts[example.quality_band] += 1
        self._total += 1

    @property
    def full(self) -> bool:
        return self._config.max_total is not None and self._total >= self._config.max_total


def _build_selection_result(selected: Sequence[TrainingExample], examples: Sequence[TrainingExample]) -> SelectionResult:
    selected_examples = tuple(sorted(selected, key=lambda example: example.item_id))
    considered_item_ids = tuple(sorted({example.item_id for example in examples}))
    selected_item_ids = tuple(example.item_id for example in selected_examples)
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
            ordered_cells = [
                sorted(
                    (example for cell in ordered_cells for example in cell),
                    key=lambda example: _seeded_order_key(config.seed, example, namespace="stratified"),
                )
            ]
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
        return _build_selection_result(selected, examples)


class RandomCappedSelectionStrategy:
    """Select deterministically shuffled candidates, rejecting those that exceed caps."""

    name = "random_capped"

    def select(self, examples: Sequence[TrainingExample], config: SelectionConfig) -> SelectionResult:
        candidates = sorted(
            _eligible_examples(examples, config),
            key=lambda example: _seeded_order_key(config.seed, example, namespace="random_capped"),
        )
        caps = _CappedSelection(config)
        selected: list[TrainingExample] = []
        for candidate in candidates:
            if caps.full:
                break
            if caps.allows(candidate):
                caps.add(candidate)
                selected.append(candidate)
        return _build_selection_result(selected, examples)
