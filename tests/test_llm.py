"""Tests for the DSPy provider configuration."""

from __future__ import annotations

import dspy
import pytest
from dspy.clients.backend_selection import select_backend

from project_planner.config import Settings
from project_planner.llm import LLMConfigError, LLMRole, build_lm, build_role_lm, configure_dspy, describe_llm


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
    with pytest.raises(LLMConfigError) as exc_info:
        build_lm(_settings(llm_provider="openrouter", openrouter_api_key=None))

    assert str(exc_info.value) == "openrouter is selected but OPENROUTER_API_KEY is not set. Add your key from https://openrouter.ai/keys to .env."


def test_openrouter_requires_model() -> None:
    with pytest.raises(LLMConfigError) as exc_info:
        build_lm(_settings(llm_provider="openrouter", openrouter_api_key="sk-or-test", openrouter_model="  "))

    assert (
        str(exc_info.value) == "openrouter is selected but OPENROUTER_MODEL is not set. Set it to an OpenRouter model id such as 'anthropic/claude-sonnet-5.6'."
    )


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
    with pytest.raises(LLMConfigError) as exc_info:
        build_lm(_settings(llm_provider="ollama", ollama_model=None))

    assert str(exc_info.value) == "ollama is selected but OLLAMA_MODEL is not set. Set it to an installed Ollama model, e.g. 'qwen3:8b' (see `ollama list`)."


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
    with pytest.raises(LLMConfigError) as exc_info:
        build_lm(_settings(llm_provider="lmstudio", lmstudio_model=None))

    assert (
        str(exc_info.value) == "lmstudio is selected but LMSTUDIO_MODEL is not set. Set it to the model id shown by LM Studio's local server (GET /v1/models)."
    )


@pytest.mark.parametrize(
    ("provider", "field", "model", "expected_model"),
    [
        ("ollama", "ollama_model", "ollama/qwen3:8b", "qwen3:8b"),
        ("lmstudio", "lmstudio_model", "openai/qwen/qwen3-8b", "qwen/qwen3-8b"),
        ("lmstudio", "lmstudio_model", "lmstudio/qwen/qwen3-8b", "qwen/qwen3-8b"),
    ],
)
def test_provider_models_strip_duplicate_prefix(provider: str, field: str, model: str, expected_model: str) -> None:
    lm = build_lm(_settings(llm_provider=provider, **{field: model}))

    selection = select_backend(lm)
    assert selection.resolution is not None
    assert selection.resolution.model == expected_model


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


def test_builds_independent_strong_and_triager_role_lms() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
        llm_strong_provider="ollama",
        llm_strong_model="qwen3:32b",
        llm_strong_temperature=0.2,
        llm_strong_max_tokens=4096,
        llm_strong_reasoning_effort="high",
        llm_triager_provider="openrouter",
        llm_triager_model="deepseek/deepseek-v4.1-flash",
        llm_triager_temperature=0.0,
        llm_triager_max_tokens=1024,
        llm_triager_reasoning_effort="minimal",
    )

    strong = build_role_lm("strong", settings)
    triager = build_role_lm("triager", settings)
    default = build_lm(settings)

    strong_selection = select_backend(strong)
    assert strong_selection.resolution is not None
    assert strong_selection.resolution.provider == "ollama"
    assert strong_selection.resolution.model == "qwen3:32b"
    assert strong_selection.clients["api_base"] == "http://localhost:11434/v1"
    assert strong.kwargs["temperature"] == 0.2
    assert strong.kwargs["max_tokens"] == 4096
    assert strong.kwargs["reasoning_effort"] == "high"

    triager_selection = select_backend(triager)
    assert triager_selection.resolution is not None
    assert triager_selection.resolution.provider == "openrouter"
    assert triager_selection.resolution.model == "deepseek/deepseek-v4.1-flash"
    assert triager_selection.clients["api_key"] == "sk-or-test"
    assert triager.kwargs["temperature"] == 0.0
    assert triager.kwargs["max_tokens"] == 1024
    assert triager.kwargs["reasoning_effort"] == "minimal"

    default_selection = select_backend(default)
    assert default_selection.resolution is not None
    assert default_selection.resolution.provider == "openrouter"
    assert default_selection.resolution.model == "anthropic/claude-sonnet-5.6"


def test_role_provider_and_options_default_to_existing_llm_configuration() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
        llm_temperature=0.4,
        llm_max_tokens=2048,
        llm_reasoning_effort="medium",
        llm_triager_model="google/gemini-3.8-flash",
    )

    triager = build_role_lm("triager", settings)

    selection = select_backend(triager)
    assert selection.resolution is not None
    assert selection.resolution.provider == "openrouter"
    assert selection.resolution.model == "google/gemini-3.8-flash"
    assert triager.kwargs["temperature"] == 0.4
    assert triager.kwargs["max_tokens"] == 2048
    assert triager.kwargs["reasoning_effort"] == "medium"


def test_role_supports_lmstudio_provider_and_options() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
        lmstudio_api_key="custom-local-key",
        llm_strong_provider="lmstudio",
        llm_strong_model="lmstudio/qwen/qwen3-8b",
        llm_strong_temperature=0.3,
        llm_strong_max_tokens=512,
    )

    strong = build_role_lm("strong", settings)

    selection = select_backend(strong)
    assert selection.resolution is not None
    assert selection.resolution.provider == "openai-chat"
    assert selection.resolution.model == "qwen/qwen3-8b"
    assert selection.clients["api_base"] == "http://localhost:1234/v1"
    assert selection.clients["api_key"] == "custom-local-key"
    assert strong.kwargs["temperature"] == 0.3
    assert strong.kwargs["max_tokens"] == 512


def test_build_role_lm_reads_role_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    monkeypatch.setenv("OPENROUTER_MODEL", "anthropic/claude-sonnet-5.6")
    monkeypatch.setenv("LLM_STRONG_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_STRONG_MODEL", "anthropic/claude-opus-3.5")
    monkeypatch.setenv("LLM_STRONG_TEMPERATURE", "0.0")
    monkeypatch.setenv("LLM_STRONG_MAX_TOKENS", "2048")
    monkeypatch.setenv("LLM_STRONG_REASONING_EFFORT", "none")
    monkeypatch.setenv("LLM_TRIAGER_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_TRIAGER_MODEL", "deepseek/deepseek-v4.1-flash")
    monkeypatch.setenv("LLM_TRIAGER_TEMPERATURE", "0.15")
    monkeypatch.setenv("LLM_TRIAGER_MAX_TOKENS", "1024")
    monkeypatch.setenv("LLM_TRIAGER_REASONING_EFFORT", "minimal")

    strong = build_role_lm("strong")
    triager = build_role_lm("triager")

    strong_selection = select_backend(strong)
    assert strong_selection.resolution is not None
    assert strong_selection.resolution.provider == "openrouter"
    assert strong_selection.resolution.model == "anthropic/claude-opus-3.5"

    triager_selection = select_backend(triager)
    assert triager_selection.resolution is not None
    assert triager_selection.resolution.provider == "openrouter"
    assert triager_selection.resolution.model == "deepseek/deepseek-v4.1-flash"
    assert triager.kwargs["temperature"] == 0.15
    assert triager.kwargs["max_tokens"] == 1024
    assert triager.kwargs["reasoning_effort"] == "minimal"


def test_role_model_strips_provider_prefix() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        llm_strong_model="openrouter/google/gemini-3.8-flash",
    )

    strong = build_role_lm("strong", settings)

    selection = select_backend(strong)
    assert selection.resolution is not None
    assert selection.resolution.model == "google/gemini-3.8-flash"


def test_missing_role_model_raises_readable_error_without_affecting_default_lm() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
    )

    with pytest.raises(LLMConfigError) as strong_exc:
        build_role_lm("strong", settings)
    with pytest.raises(LLMConfigError) as triager_exc:
        build_role_lm("triager", settings)
    assert str(strong_exc.value) == "Strong LLM role: LLM_STRONG_MODEL is not set. Set it to the model id for the selected provider."
    assert str(triager_exc.value) == "Triager LLM role: LLM_TRIAGER_MODEL is not set. Set it to the model id for the selected provider."
    assert build_lm(settings) is not None


def test_unknown_role_raises_readable_error_without_affecting_default_lm() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
    )

    with pytest.raises(LLMConfigError) as exc_info:
        build_role_lm("unknown", settings)  # type: ignore[arg-type]

    assert str(exc_info.value) == "Unknown LLM role 'unknown'. Expected one of: strong, triager."
    assert build_lm(settings) is not None


def test_invalid_role_provider_raises_readable_error_without_affecting_default_lm() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
        llm_triager_provider="not-a-provider",
        llm_triager_model="deepseek/deepseek-v4.1-flash",
    )

    with pytest.raises(LLMConfigError) as exc_info:
        build_role_lm("triager", settings)
    assert str(exc_info.value) == "Triager LLM role: unsupported provider 'not-a-provider'. Set LLM_TRIAGER_PROVIDER to one of: openrouter, lmstudio, ollama."
    assert build_lm(settings) is not None


def test_invalid_role_reasoning_effort_raises_readable_error_without_affecting_default_lm() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
        llm_strong_model="anthropic/claude-opus-3.5",
        llm_strong_reasoning_effort="turbo",
    )

    with pytest.raises(LLMConfigError) as exc_info:
        build_role_lm("strong", settings)
    assert str(exc_info.value) == (
        "Strong LLM role: unsupported reasoning effort 'turbo'. Set LLM_STRONG_REASONING_EFFORT to one of: none, minimal, low, medium, high, xhigh, max."
    )
    assert build_lm(settings) is not None


def test_malformed_role_numeric_options_raise_readable_errors_without_affecting_default_lm() -> None:
    temperature_settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
        llm_triager_model="deepseek/deepseek-v4.1-flash",
        llm_triager_temperature="hot",
    )
    max_tokens_settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        openrouter_model="anthropic/claude-sonnet-5.6",
        llm_strong_model="anthropic/claude-opus-3.5",
        llm_strong_max_tokens="lots",
    )

    with pytest.raises(LLMConfigError) as temperature_exc:
        build_role_lm("triager", temperature_settings)
    with pytest.raises(LLMConfigError) as max_tokens_exc:
        build_role_lm("strong", max_tokens_settings)
    assert str(temperature_exc.value) == "Triager LLM role: LLM_TRIAGER_TEMPERATURE must be a number."
    assert str(max_tokens_exc.value) == "Strong LLM role: LLM_STRONG_MAX_TOKENS must be a whole number."
    assert build_lm(temperature_settings) is not None
    assert build_lm(max_tokens_settings) is not None


def test_role_max_tokens_accepts_one() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        llm_triager_model="google/gemini-3.8-flash",
        llm_triager_max_tokens=1,
    )

    triager = build_role_lm("triager", settings)

    assert triager.kwargs["max_tokens"] == 1


@pytest.mark.parametrize(
    ("role", "field", "value", "expected_message"),
    [
        ("strong", "llm_strong_temperature", -0.1, "Strong LLM role: LLM_STRONG_TEMPERATURE must be 0 or greater."),
        ("triager", "llm_triager_max_tokens", 0, "Triager LLM role: LLM_TRIAGER_MAX_TOKENS must be greater than 0."),
        ("strong", "llm_strong_max_tokens", -5, "Strong LLM role: LLM_STRONG_MAX_TOKENS must be greater than 0."),
    ],
)
def test_out_of_range_role_options_raise_readable_errors(role: LLMRole, field: str, value: object, expected_message: str) -> None:
    model_field = "llm_strong_model" if role == "strong" else "llm_triager_model"
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        **{model_field: "google/gemini-3.8-flash", field: value},
    )

    with pytest.raises(LLMConfigError) as exc_info:
        build_role_lm(role, settings)

    assert str(exc_info.value) == expected_message


@pytest.mark.parametrize(
    ("role", "field", "value", "expected_message"),
    [
        ("strong", "llm_strong_temperature", "nan", "Strong LLM role: LLM_STRONG_TEMPERATURE must be a finite number."),
        ("triager", "llm_triager_temperature", "inf", "Triager LLM role: LLM_TRIAGER_TEMPERATURE must be a finite number."),
        ("strong", "llm_strong_temperature", "-inf", "Strong LLM role: LLM_STRONG_TEMPERATURE must be a finite number."),
        ("triager", "llm_triager_temperature", float("nan"), "Triager LLM role: LLM_TRIAGER_TEMPERATURE must be a finite number."),
    ],
)
def test_non_finite_role_temperatures_raise_readable_errors(role: LLMRole, field: str, value: object, expected_message: str) -> None:
    model_field = "llm_strong_model" if role == "strong" else "llm_triager_model"
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        **{model_field: "google/gemini-3.8-flash", field: value},
    )

    with pytest.raises(LLMConfigError) as exc_info:
        build_role_lm(role, settings)

    assert str(exc_info.value) == expected_message


def test_role_missing_provider_credentials_uses_readable_role_error() -> None:
    settings = _settings(
        llm_provider="ollama",
        ollama_model="qwen3:8b",
        llm_triager_provider="openrouter",
        llm_triager_model="deepseek/deepseek-v4.1-flash",
        openrouter_api_key=None,
    )

    with pytest.raises(LLMConfigError) as exc_info:
        build_role_lm("triager", settings)

    assert str(exc_info.value) == (
        "Triager LLM role: openrouter is selected but OPENROUTER_API_KEY is not set. Add your key from https://openrouter.ai/keys to .env."
    )
    assert build_lm(settings) is not None


def test_describe_role_llm_reports_resolved_config_without_secrets() -> None:
    settings = _settings(
        llm_provider="ollama",
        ollama_model="qwen3:8b",
        openrouter_api_key="sk-or-super-secret",
        llm_triager_provider="openrouter",
        llm_triager_model="deepseek/deepseek-v4.1-flash",
        llm_triager_reasoning_effort="minimal",
    )

    description = describe_llm(settings, role="triager")

    assert description == "openrouter model=deepseek/deepseek-v4.1-flash reasoning=minimal api_key=set"
    assert "sk-or-super-secret" not in description


def test_describe_role_llm_reports_missing_api_key() -> None:
    settings = _settings(
        llm_provider="ollama",
        ollama_model="qwen3:8b",
        llm_strong_provider="openrouter",
        llm_strong_model="google/gemini-3.8-flash",
        openrouter_api_key=None,
    )

    assert describe_llm(settings, role="strong") == "openrouter model=google/gemini-3.8-flash api_key=missing"


@pytest.mark.parametrize("role", ["strong", "triager"])
def test_describe_role_llm_is_tolerant_of_unconfigured_roles(role: LLMRole) -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key=None,
        openrouter_model="anthropic/claude-sonnet-5.6",
    )

    assert describe_llm(settings, role=role) == "openrouter model=<unset> api_key=missing"


@pytest.mark.parametrize(
    ("role", "model_field", "model"),
    [
        ("strong", "llm_strong_model", "qwen3:32b"),
        ("triager", "llm_triager_model", "qwen3:8b"),
    ],
)
def test_describe_role_llm_reports_configured_ollama(role: LLMRole, model_field: str, model: str) -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key=None,
        llm_strong_provider="ollama",
        llm_triager_provider="ollama",
        ollama_base_url="http://localhost:11435/v1",
        **{model_field: model},
    )

    assert describe_llm(settings, role=role) == f"ollama model={model} base_url=http://localhost:11435/v1"


@pytest.mark.parametrize("role", ["strong", "triager"])
def test_describe_role_llm_reports_unconfigured_ollama_with_base_url(role: LLMRole) -> None:
    settings = _settings(
        llm_provider="openrouter",
        llm_strong_provider="ollama",
        llm_triager_provider="ollama",
        ollama_base_url="http://localhost:11435/v1",
    )

    assert describe_llm(settings, role=role) == "ollama model=<unset> base_url=http://localhost:11435/v1"


@pytest.mark.parametrize(
    ("role", "model_field", "model"),
    [
        ("strong", "llm_strong_model", "qwen/qwen3-8b"),
        ("triager", "llm_triager_model", "qwen/qwen3-4b"),
    ],
)
def test_describe_role_llm_reports_configured_lmstudio(role: LLMRole, model_field: str, model: str) -> None:
    settings = _settings(
        llm_provider="ollama",
        llm_strong_provider="lmstudio",
        llm_triager_provider="lmstudio",
        lmstudio_base_url="http://localhost:1235/v1",
        **{model_field: model},
    )

    assert describe_llm(settings, role=role) == f"lmstudio model={model} base_url=http://localhost:1235/v1"


@pytest.mark.parametrize("role", ["strong", "triager"])
def test_describe_role_llm_reports_unconfigured_lmstudio_with_base_url(role: LLMRole) -> None:
    settings = _settings(
        llm_provider="openrouter",
        llm_strong_provider="lmstudio",
        llm_triager_provider="lmstudio",
        lmstudio_base_url="http://localhost:1235/v1",
    )

    assert describe_llm(settings, role=role) == "lmstudio model=<unset> base_url=http://localhost:1235/v1"


@pytest.mark.parametrize(
    ("role", "model_field", "model"),
    [
        ("strong", "llm_strong_model", "google/gemini-3.8-flash"),
        ("triager", "llm_triager_model", "deepseek/deepseek-v4.1-flash"),
    ],
)
def test_describe_role_llm_reports_configured_roles_without_secrets(role: LLMRole, model_field: str, model: str) -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-super-secret",
        **{model_field: model},
    )

    description = describe_llm(settings, role=role)

    assert description == f"openrouter model={model} api_key=set"
    assert "sk-or-super-secret" not in description


def test_describe_role_llm_tolerates_malformed_overrides() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        llm_triager_model="deepseek/deepseek-v4.1-flash",
        llm_triager_temperature="hot",
        llm_triager_max_tokens="lots",
        llm_triager_reasoning_effort="turbo",
    )

    assert describe_llm(settings, role="triager") == "openrouter model=deepseek/deepseek-v4.1-flash reasoning=turbo api_key=set"


def test_describe_role_llm_renders_unsupported_provider_like_default_path() -> None:
    settings = _settings(
        llm_provider="ollama",
        ollama_model="qwen3:8b",
        llm_triager_provider="not-a-provider",
        llm_triager_model="deepseek/deepseek-v4.1-flash",
    )

    assert describe_llm(settings, role="triager") == "not-a-provider"


def test_describe_role_llm_renders_unknown_role_without_raising() -> None:
    settings = _settings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
    )

    assert describe_llm(settings, role="unknown") == "Unknown LLM role 'unknown'."  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (
            {"llm_provider": "openrouter", "openrouter_api_key": "sk-or-test", "openrouter_model": "google/gemini-3.8-flash", "llm_reasoning_effort": "max"},
            "openrouter model=google/gemini-3.8-flash reasoning=max api_key=set",
        ),
        (
            {"llm_provider": "openrouter", "openrouter_api_key": None},
            "openrouter model=anthropic/claude-sonnet-5.6 api_key=missing",
        ),
        (
            {"llm_provider": "ollama", "ollama_model": "qwen3:8b"},
            "ollama model=qwen3:8b base_url=http://localhost:11434/v1",
        ),
        (
            {"llm_provider": "ollama"},
            "ollama model=<unset> base_url=http://localhost:11434/v1",
        ),
        (
            {"llm_provider": "lmstudio", "lmstudio_model": "qwen/qwen3-8b"},
            "lmstudio model=qwen/qwen3-8b base_url=http://localhost:1234/v1",
        ),
        (
            {"llm_provider": "lmstudio"},
            "lmstudio model=<unset> base_url=http://localhost:1234/v1",
        ),
    ],
)
def test_describe_llm_reports_each_provider_configuration(overrides: dict[str, object], expected: str) -> None:
    assert describe_llm(_settings(**overrides)) == expected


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
