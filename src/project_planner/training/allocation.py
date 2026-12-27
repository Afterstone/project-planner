"""Shared largest-remainder allocation helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence

__all__ = ["allocate_largest_remainder"]


def allocate_largest_remainder(total: int, weights: Sequence[float]) -> list[int]:
    """Allocate ``total`` whole units proportionally to ``weights`` using largest remainders."""
    if total <= 0 or not weights:
        return [0 for _ in weights]
    total_weight = sum(weights)
    if total_weight <= 0:
        return [0 for _ in weights]
    raw = [weight * total / total_weight for weight in weights]
    counts = [math.floor(value) for value in raw]
    remaining = total - sum(counts)
    order = sorted(range(len(raw)), key=lambda index: (-(raw[index] - counts[index]), index))
    for index in order[:remaining]:
        counts[index] += 1
    return counts
