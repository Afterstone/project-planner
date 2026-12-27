"""Shared container conversion helpers for the synthetic training vertical."""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType


def to_jsonable(value: object) -> object:
    """Recursively convert immutable mapping and collection structures into JSON-serializable containers."""
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [to_jsonable(item) for item in value]
    return value


def freeze_containers(value: object) -> object:
    """Recursively convert mutable containers into immutable equivalents."""
    if isinstance(value, Mapping):
        return MappingProxyType({str(key): freeze_containers(item) for key, item in value.items()})
    if isinstance(value, list | tuple):
        return tuple(freeze_containers(item) for item in value)
    if isinstance(value, set | frozenset):
        return frozenset(freeze_containers(item) for item in value)
    return value
