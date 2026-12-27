"""DSPy language-model configuration for OpenRouter and local OpenAI-compatible servers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TypedDict, get_args

import dspy
from pydantic import SecretStr

from project_planner.config import LLMProvider, LLMRole, ReasoningEffort, Settings, get_settings

__all__ = ["LLMConfigError", "LLMRole", "build_lm", "build_role_lm", "configure_dspy", "describe_llm", "resolve_provider"]

_ROLE_ENV_PREFIX: dict[LLMRole, str] = {
    "strong": "LLM_STRONG",
    "triager": "LLM_TRIAGER",
}
_ROLE_LABEL: dict[LLMRole, str] = {
    "strong": "Strong LLM role",
    "triager": "Triager LLM role",
}
_PROVIDERS: tuple[str, ...] = get_args(LLMProvider)
_REASONING_EFFORTS: tuple[str, ...] = get_args(ReasoningEffort)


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


def _generation_options(temperature: float, max_tokens: int, reasoning_effort: str | None) -> _GenerationOptions:
    """Return provider generation options, forwarding reasoning effort only when configured."""
    options: _GenerationOptions = {
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort is not None:
        options["reasoning_effort"] = reasoning_effort
    return options


@dataclass(frozen=True)
class _LMRequest:
    provider: str
    model: str | None
    model_env_var: str
    temperature: float
    max_tokens: int
    reasoning_effort: str | None
    role_label: str | None = None


def _build_provider_lm(settings: Settings, request: _LMRequest) -> dspy.LM:
    provider = request.provider
    model = request.model
    model_env_var = request.model_env_var
    generation_options = _generation_options(request.temperature, request.max_tokens, request.reasoning_effort)
    prefix = f"{request.role_label}: " if request.role_label else ""

    if provider == "openrouter":
        api_key = _secret_value(settings.openrouter_api_key)
        if api_key is None:
            raise LLMConfigError(f"{prefix}openrouter is selected but OPENROUTER_API_KEY is not set. Add your key from https://openrouter.ai/keys to .env.")
        resolved_model = _required(
            model,
            env_var=model_env_var,
            provider="openrouter",
            hint="Set it to an OpenRouter model id such as 'anthropic/claude-sonnet-5.6'.",
        )
        resolved_model = _without_prefix(resolved_model, "openrouter/")
        return dspy.LM(
            f"openrouter/{resolved_model}",
            api_key=api_key,
            model_type="chat",
            **generation_options,
        )

    if provider == "ollama":
        resolved_model = _required(
            model,
            env_var=model_env_var,
            provider="ollama",
            hint="Set it to an installed Ollama model, e.g. 'qwen3:8b' (see `ollama list`).",
        )
        resolved_model = _without_prefix(resolved_model, "ollama/")
        return dspy.LM(
            f"ollama/{resolved_model}",
            api_base=settings.ollama_base_url,
            model_type="chat",
            **generation_options,
        )

    if provider == "lmstudio":
        resolved_model = _required(
            model,
            env_var=model_env_var,
            provider="lmstudio",
            hint="Set it to the model id shown by LM Studio's local server (GET /v1/models).",
        )
        resolved_model = _without_prefix(resolved_model, "openai/", "lmstudio/")
        api_key = _secret_value(settings.lmstudio_api_key) or "lm-studio"
        return dspy.LM(
            f"openai/{resolved_model}",
            api_base=settings.lmstudio_base_url,
            api_key=api_key,
            model_type="chat",
            **generation_options,
        )

    raise LLMConfigError(f"{prefix}Unsupported LLM provider: {provider!r}")


def _default_model(settings: Settings, provider: str) -> tuple[str | None, str]:
    if provider == "openrouter":
        return settings.openrouter_model, "OPENROUTER_MODEL"
    if provider == "ollama":
        return settings.ollama_model, "OLLAMA_MODEL"
    if provider == "lmstudio":
        return settings.lmstudio_model, "LMSTUDIO_MODEL"
    raise LLMConfigError(f"Unsupported LLM provider: {provider!r}")


def build_lm(settings: Settings | None = None) -> dspy.LM:
    """Build a ``dspy.LM`` for the provider selected in ``settings``.

    * ``openrouter`` uses DSPy's native OpenRouter route (``openrouter/<model>``).
    * ``ollama`` uses DSPy's native Ollama route (``ollama/<model>``); the server is keyless.
    * ``lmstudio`` targets LM Studio's OpenAI-compatible server through the native OpenAI
      Chat Completions route (``openai/<model>`` with ``api_base`` and ``model_type="chat"``).
    """
    settings = settings or get_settings()
    provider = resolve_provider(settings)
    model, model_env_var = _default_model(settings, provider)
    return _build_provider_lm(
        settings,
        _LMRequest(
            provider=provider,
            model=model,
            model_env_var=model_env_var,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
            reasoning_effort=settings.llm_reasoning_effort,
        ),
    )


def _parse_role_temperature(value: float | str | None, *, label: str, env_var: str, default: float) -> float:
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            parsed = float(stripped)
        except ValueError as exc:
            raise LLMConfigError(f"{label}: {env_var} must be a number.") from exc
    else:
        parsed = float(value)
    if not math.isfinite(parsed):
        raise LLMConfigError(f"{label}: {env_var} must be a finite number.")
    if parsed < 0:
        raise LLMConfigError(f"{label}: {env_var} must be 0 or greater.")
    return parsed


def _parse_role_max_tokens(value: int | str | None, *, label: str, env_var: str, default: int) -> int:
    if value is None:
        return default
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return default
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise LLMConfigError(f"{label}: {env_var} must be a whole number.") from exc
    else:
        parsed = value
    if parsed <= 0:
        raise LLMConfigError(f"{label}: {env_var} must be greater than 0.")
    return parsed


def _resolve_role_config(settings: Settings, role: LLMRole) -> _LMRequest:
    if role not in _ROLE_ENV_PREFIX:
        supported = ", ".join(_ROLE_ENV_PREFIX)
        raise LLMConfigError(f"Unknown LLM role {role!r}. Expected one of: {supported}.")
    env_prefix = _ROLE_ENV_PREFIX[role]
    label = _ROLE_LABEL[role]
    configured = settings.role_llm(role)

    provider_value = configured.provider.strip() if isinstance(configured.provider, str) else ""
    provider = provider_value or settings.llm_provider
    if provider not in _PROVIDERS:
        supported = ", ".join(_PROVIDERS)
        raise LLMConfigError(f"{label}: unsupported provider {provider!r}. Set {env_prefix}_PROVIDER to one of: {supported}.")

    model = configured.model.strip() if isinstance(configured.model, str) else ""
    model_env_var = f"{env_prefix}_MODEL"
    if not model:
        raise LLMConfigError(f"{label}: {model_env_var} is not set. Set it to the model id for the selected provider.")

    temperature = _parse_role_temperature(
        configured.temperature,
        label=label,
        env_var=f"{env_prefix}_TEMPERATURE",
        default=settings.llm_temperature,
    )
    max_tokens = _parse_role_max_tokens(
        configured.max_tokens,
        label=label,
        env_var=f"{env_prefix}_MAX_TOKENS",
        default=settings.llm_max_tokens,
    )

    reasoning_value = configured.reasoning_effort.strip() if isinstance(configured.reasoning_effort, str) else None
    if reasoning_value:
        if reasoning_value not in _REASONING_EFFORTS:
            supported_reasoning = ", ".join(_REASONING_EFFORTS)
            raise LLMConfigError(
                f"{label}: unsupported reasoning effort {reasoning_value!r}. Set {env_prefix}_REASONING_EFFORT to one of: {supported_reasoning}."
            )
        reasoning_effort: str | None = reasoning_value
    else:
        reasoning_effort = settings.llm_reasoning_effort

    return _LMRequest(
        provider=provider,
        model=model,
        model_env_var=model_env_var,
        temperature=temperature,
        max_tokens=max_tokens,
        reasoning_effort=reasoning_effort,
        role_label=label,
    )


def build_role_lm(role: LLMRole, settings: Settings | None = None) -> dspy.LM:
    """Build an LM for a named role (``strong`` or ``triager``).

    Each role requires its own model via ``LLM_STRONG_MODEL`` or ``LLM_TRIAGER_MODEL``.
    Provider, generation options, credentials, and provider base URLs default to the
    existing shared LLM configuration, and provider and generation options can be
    overridden per role. Missing or invalid role configuration raises
    :class:`LLMConfigError` without affecting :func:`build_lm`.
    """
    settings = settings or get_settings()
    return _build_provider_lm(settings, _resolve_role_config(settings, role))


def configure_dspy(settings: Settings | None = None) -> dspy.LM:
    """Build the configured LM and install it as DSPy's global default."""
    lm = build_lm(settings)
    dspy.configure(lm=lm)
    return lm


def describe_llm(settings: Settings | None = None, *, role: LLMRole | None = None) -> str:
    """Return a human-readable, secret-free summary of the selected LLM."""
    settings = settings or get_settings()
    if role is not None:
        request = _resolve_role_config(settings, role)
        provider = request.provider
        model = request.model
        reasoning_effort = request.reasoning_effort
    else:
        provider = resolve_provider(settings)
        reasoning_effort = settings.llm_reasoning_effort
        try:
            model, _ = _default_model(settings, provider)
        except LLMConfigError:
            model = None

    reasoning = f" reasoning={reasoning_effort}" if reasoning_effort is not None else ""
    if provider == "openrouter":
        key_status = "set" if _secret_value(settings.openrouter_api_key) else "missing"
        return f"openrouter model={model}{reasoning} api_key={key_status}"
    if provider == "ollama":
        return f"ollama model={model or '<unset>'} base_url={settings.ollama_base_url}{reasoning}"
    if provider == "lmstudio":
        return f"lmstudio model={model or '<unset>'} base_url={settings.lmstudio_base_url}{reasoning}"
    return str(provider)
