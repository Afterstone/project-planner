"""Tests for the DSPy provider configuration."""

from __future__ import annotations

import dspy
import pytest
from dspy.clients.backend_selection import select_backend

from project_planner.config import Settings
from project_planner.llm import LLMConfigError, build_lm, configure_dspy, describe_llm


def _settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, **overrides)


def test_openrouter_builds_native_lm() -> None:
    lm = build_lm(
        _settings(
            llm_provider="openrouter",
            openrouter_api_key="sk-or-test",
            openrouter_model="anthropic/claude-sonnet-5.6",
            llm_temperature=0.2,
            llm_max_tokens=512,
        )
    )

    selection = select_backend(lm)
    assert isinstance(lm, dspy.LM)
    assert selection.native is True
    assert selection.resolution is not None
    assert selection.resolution.provider == "openrouter"
    assert selection.resolution.model == "anthropic/claude-sonnet-5.6"
    assert selection.model_type == "chat"
    assert selection.clients["api_key"] == "sk-or-test"
    assert lm.kwargs["temperature"] == 0.2
    assert lm.kwargs["max_tokens"] == 512


def test_openrouter_passes_reasoning_effort() -> None:
    lm = build_lm(
        _settings(
            llm_provider="openrouter",
            openrouter_api_key="sk-or-test",
            llm_reasoning_effort="max",
        )
    )

    assert lm.kwargs["reasoning_effort"] == "max"


def test_reasoning_effort_is_omitted_when_unset() -> None:
    lm = build_lm(
        _settings(
            llm_provider="openrouter",
            openrouter_api_key="sk-or-test",
            llm_reasoning_effort=None,
        )
    )

    assert "reasoning_effort" not in lm.kwargs


def test_ollama_and_lmstudio_pass_reasoning_effort() -> None:
    ollama_lm = build_lm(
        _settings(
            llm_provider="ollama",
            ollama_model="qwen3:8b",
            llm_reasoning_effort="high",
        )
    )
    lmstudio_lm = build_lm(
        _settings(
            llm_provider="lmstudio",
            lmstudio_model="qwen/qwen3-8b",
            llm_reasoning_effort="high",
        )
    )

    assert ollama_lm.kwargs["reasoning_effort"] == "high"
    assert lmstudio_lm.kwargs["reasoning_effort"] == "high"


def test_openrouter_strips_duplicate_provider_prefix() -> None:
    lm = build_lm(
        _settings(
            llm_provider="openrouter",
            openrouter_api_key="sk-or-test",
            openrouter_model="openrouter/google/gemini-3.8-flash",
        )
    )

    selection = select_backend(lm)
    assert selection.resolution is not None
    assert selection.resolution.model == "google/gemini-3.8-flash"


def test_openrouter_requires_api_key() -> None:
    with pytest.raises(LLMConfigError, match="OPENROUTER_API_KEY"):
        build_lm(_settings(llm_provider="openrouter", openrouter_api_key=None))


def test_ollama_builds_native_lm() -> None:
    lm = build_lm(
        _settings(
            llm_provider="ollama",
            ollama_model="qwen3:8b",
            ollama_base_url="http://localhost:11434/v1",
        )
    )

    selection = select_backend(lm)
    assert selection.native is True
    assert selection.resolution is not None
    assert selection.resolution.provider == "ollama"
    assert selection.resolution.model == "qwen3:8b"
    assert selection.clients["api_base"] == "http://localhost:11434/v1"
    assert "api_key" not in selection.clients


def test_ollama_requires_model() -> None:
    with pytest.raises(LLMConfigError, match="OLLAMA_MODEL"):
        build_lm(_settings(llm_provider="ollama", ollama_model=None))


def test_lmstudio_builds_native_chat_completions_lm() -> None:
    lm = build_lm(
        _settings(
            llm_provider="lmstudio",
            lmstudio_model="qwen/qwen3-8b",
            lmstudio_base_url="http://localhost:1234/v1",
            lmstudio_api_key=None,
        )
    )

    selection = select_backend(lm)
    assert selection.native is True
    assert selection.resolution is not None
    assert selection.resolution.provider == "openai-chat"
    assert selection.resolution.model == "qwen/qwen3-8b"
    assert selection.model_type == "chat"
    assert selection.clients["api_base"] == "http://localhost:1234/v1"
    assert selection.clients["api_key"] == "lm-studio"


def test_lmstudio_uses_configured_api_key() -> None:
    lm = build_lm(
        _settings(
            llm_provider="lmstudio",
            lmstudio_model="qwen/qwen3-8b",
            lmstudio_api_key="custom-local-key",
        )
    )

    selection = select_backend(lm)
    assert selection.clients["api_key"] == "custom-local-key"


def test_lmstudio_requires_model() -> None:
    with pytest.raises(LLMConfigError, match="LMSTUDIO_MODEL"):
        build_lm(_settings(llm_provider="lmstudio", lmstudio_model=None))


def test_configure_dspy_installs_global_lm() -> None:
    settings = _settings(
        llm_provider="lmstudio",
        lmstudio_model="qwen/qwen3-8b",
    )
    previous_lm = dspy.settings.lm
    try:
        lm = configure_dspy(settings)

        assert isinstance(lm, dspy.LM)
        assert dspy.settings.lm is lm
        selection = select_backend(lm)
        assert selection.native is True
        assert selection.resolution is not None
        assert selection.resolution.provider == "openai-chat"
        assert selection.resolution.model == "qwen/qwen3-8b"
    finally:
        dspy.configure(lm=previous_lm)


def test_describe_llm_never_exposes_secrets() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-super-secret",
        openrouter_model="google/gemini-3.8-flash",
    )

    description = describe_llm(settings)

    assert "google/gemini-3.8-flash" in description
    assert "api_key=set" in description
    assert "sk-or-super-secret" not in description


def test_describe_llm_includes_configured_reasoning_effort() -> None:
    with_effort = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        llm_reasoning_effort="max",
    )
    without_effort = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        llm_reasoning_effort=None,
    )

    assert "reasoning=max" in describe_llm(with_effort)
    assert "reasoning=" not in describe_llm(without_effort)
