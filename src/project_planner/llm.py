"""DSPy language-model configuration for OpenRouter and local OpenAI-compatible servers."""

from __future__ import annotations

from typing import TypedDict

import dspy
from pydantic import SecretStr

from project_planner.config import LLMProvider, Settings, get_settings

__all__ = ["LLMConfigError", "build_lm", "configure_dspy", "describe_llm", "resolve_provider"]


class LLMConfigError(RuntimeError):
    """Raised when the selected LLM provider is missing required configuration."""


def _secret_value(secret: SecretStr | None) -> str | None:
    """Return the raw value of a ``SecretStr``, or ``None`` when unset or blank."""
    if secret is None:
        return None
    value = secret.get_secret_value().strip()
    return value or None


def _required(value: str | None, *, env_var: str, provider: str, hint: str) -> str:
    if value is None or not value.strip():
        raise LLMConfigError(f"{provider} is selected but {env_var} is not set. {hint}")
    return value.strip()


def _without_prefix(model: str, *prefixes: str) -> str:
    for prefix in prefixes:
        if model.startswith(prefix):
            return model.removeprefix(prefix)
    return model


def resolve_provider(settings: Settings) -> LLMProvider:
    """Return the configured LLM provider."""
    return settings.llm_provider


class _GenerationOptions(TypedDict, total=False):
    temperature: float
    max_tokens: int
    reasoning_effort: str


def _generation_options(settings: Settings) -> _GenerationOptions:
    """Return the generation options shared by every provider.

    ``reasoning_effort`` is forwarded to DSPy only when configured, so models or
    servers that do not support reasoning controls keep their previous behaviour.
    """
    options: _GenerationOptions = {
        "temperature": settings.llm_temperature,
        "max_tokens": settings.llm_max_tokens,
    }
    if settings.llm_reasoning_effort is not None:
        options["reasoning_effort"] = settings.llm_reasoning_effort
    return options


def build_lm(settings: Settings | None = None) -> dspy.LM:
    """Build a ``dspy.LM`` for the provider selected in ``settings``.

    * ``openrouter`` uses DSPy's native OpenRouter route (``openrouter/<model>``).
    * ``ollama`` uses DSPy's native Ollama route (``ollama/<model>``); the server is keyless.
    * ``lmstudio`` targets LM Studio's OpenAI-compatible server through the native OpenAI
      Chat Completions route (``openai/<model>`` with ``api_base`` and ``model_type="chat"``).
    """
    settings = settings or get_settings()
    provider = resolve_provider(settings)
    generation_options = _generation_options(settings)

    if provider == "openrouter":
        api_key = _secret_value(settings.openrouter_api_key)
        if api_key is None:
            raise LLMConfigError("openrouter is selected but OPENROUTER_API_KEY is not set. Add your key from https://openrouter.ai/keys to .env.")
        model = _required(
            settings.openrouter_model,
            env_var="OPENROUTER_MODEL",
            provider="openrouter",
            hint="Set it to an OpenRouter model id such as 'anthropic/claude-sonnet-5.6'.",
        )
        model = _without_prefix(model, "openrouter/")
        return dspy.LM(
            f"openrouter/{model}",
            api_key=api_key,
            model_type="chat",
            **generation_options,
        )

    if provider == "ollama":
        model = _required(
            settings.ollama_model,
            env_var="OLLAMA_MODEL",
            provider="ollama",
            hint="Set it to an installed Ollama model, e.g. 'qwen3:8b' (see `ollama list`).",
        )
        model = _without_prefix(model, "ollama/")
        return dspy.LM(
            f"ollama/{model}",
            api_base=settings.ollama_base_url,
            model_type="chat",
            **generation_options,
        )

    if provider == "lmstudio":
        model = _required(
            settings.lmstudio_model,
            env_var="LMSTUDIO_MODEL",
            provider="lmstudio",
            hint="Set it to the model id shown by LM Studio's local server (GET /v1/models).",
        )
        model = _without_prefix(model, "openai/", "lmstudio/")
        api_key = _secret_value(settings.lmstudio_api_key) or "lm-studio"
        return dspy.LM(
            f"openai/{model}",
            api_base=settings.lmstudio_base_url,
            api_key=api_key,
            model_type="chat",
            **generation_options,
        )

    raise LLMConfigError(f"Unsupported LLM provider: {provider!r}")


def configure_dspy(settings: Settings | None = None) -> dspy.LM:
    """Build the configured LM and install it as DSPy's global default."""
    lm = build_lm(settings)
    dspy.configure(lm=lm)
    return lm


def describe_llm(settings: Settings | None = None) -> str:
    """Return a human-readable, secret-free summary of the selected LLM."""
    settings = settings or get_settings()
    provider = resolve_provider(settings)
    reasoning = f" reasoning={settings.llm_reasoning_effort}" if settings.llm_reasoning_effort is not None else ""
    if provider == "openrouter":
        key_status = "set" if _secret_value(settings.openrouter_api_key) else "missing"
        return f"openrouter model={settings.openrouter_model}{reasoning} api_key={key_status}"
    if provider == "ollama":
        return f"ollama model={settings.ollama_model or '<unset>'} base_url={settings.ollama_base_url}{reasoning}"
    if provider == "lmstudio":
        return f"lmstudio model={settings.lmstudio_model or '<unset>'} base_url={settings.lmstudio_base_url}{reasoning}"
    return str(provider)
