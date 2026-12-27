"""Shared pytest fixtures."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from project_planner import config

# Environment variables that could leak the developer's real configuration into tests.
_SETTING_ENV_VARS = (
    "GITHUB_PROJECT_TOKEN",
    "GITHUB_PROJECT_OWNER",
    "GITHUB_PROJECT_NUMBER",
    "GITHUB_REPO_TOKEN",
    "GITHUB_REPO",
    "JUDGE_RULES_FILE",
    "TRAINING_DATABASE_URL",
    "LLM_PROVIDER",
    "LLM_TEMPERATURE",
    "LLM_MAX_TOKENS",
    "LLM_REASONING_EFFORT",
    "OPENROUTER_API_KEY",
    "OPENROUTER_MODEL",
    "LMSTUDIO_BASE_URL",
    "LMSTUDIO_API_KEY",
    "LMSTUDIO_MODEL",
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "LLM_STRONG_PROVIDER",
    "LLM_STRONG_MODEL",
    "LLM_STRONG_TEMPERATURE",
    "LLM_STRONG_MAX_TOKENS",
    "LLM_STRONG_REASONING_EFFORT",
    "LLM_TRIAGER_PROVIDER",
    "LLM_TRIAGER_MODEL",
    "LLM_TRIAGER_TEMPERATURE",
    "LLM_TRIAGER_MAX_TOKENS",
    "LLM_TRIAGER_REASONING_EFFORT",
    "ENVIRONMENT",
)


@pytest.fixture(autouse=True)
def _isolate_settings_environment(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Keep tests independent of the shell environment and the cached settings singleton."""
    for name in _SETTING_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    config.get_settings.cache_clear()
    yield
    config.get_settings.cache_clear()
