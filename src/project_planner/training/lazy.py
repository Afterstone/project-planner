"""Small concurrency helper for lazily built training collaborators."""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import cast

__all__ = ["LazyValue"]

_SENTINEL = object()


class LazyValue[T]:
    """Thread-safe holder that builds its value at most once on first access."""

    def __init__(self, factory: Callable[[], T]) -> None:
        self._factory = factory
        self._value: object = _SENTINEL
        self._lock = threading.Lock()

    def get(self) -> T:
        if self._value is _SENTINEL:
            with self._lock:
                if self._value is _SENTINEL:
                    self._value = self._factory()
        return cast("T", self._value)
