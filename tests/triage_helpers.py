"""Shared test doubles for Triage tests without live LLM calls."""

from __future__ import annotations

__all__ = ["RecordingPredictor"]


class RecordingPredictor:
    """Predictor fake that records keyword arguments and returns a fixed prediction."""

    def __init__(self, result: object, calls: list[dict[str, str]] | None = None) -> None:
        self.result = result
        self.calls = calls if calls is not None else []

    def __call__(self, **kwargs: str) -> object:
        self.calls.append(kwargs)
        return self.result
