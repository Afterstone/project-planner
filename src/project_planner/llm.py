"""DSPy language-model configuration for OpenRouter and local OpenAI-compatible servers."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TypedDict, TypeVar, get_args

import dspy
from pydantic import SecretStr

from project_planner.config import (
    ROLE_LLM_SPECS,
    LLMProvider,
    LLMRole,
    ReasoningEffort,
    RoleLLMOverrides,
    RoleValueError,
    Settings,
    get_settings,
    parse_role_max_tokens,
    parse_role_temperature,
)

__all__ = ["LLMConfigError", "LLMRole", "build_lm", "build_role_lm", "configure_dspy", "describe_llm", "resolve_provider"]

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
class _LMConfig:
    """Fully resolved LLM construction configuration."""

    provider: str
    model: str | None
    model_env_var: str
    generation_options: _GenerationOptions
    role_label: str | None = None


@dataclass(frozen=True)
class _LMDescription:
    """Resolved model and reasoning values for a secret-free provider description."""

    model: str | None
    reasoning_effort: str | None


def _role_prefix(config: _LMConfig) -> str:
    return f"{config.role_label}: " if config.role_label else ""


def _required_model(config: _LMConfig, *, hint: str) -> str:
    return _required(config.model, env_var=config.model_env_var, provider=config.provider, hint=hint)


def _build_openrouter_lm(settings: Settings, config: _LMConfig) -> dspy.LM:
    api_key = _secret_value(settings.openrouter_api_key)
    if api_key is None:
        prefix = _role_prefix(config)
        raise LLMConfigError(f"{prefix}openrouter is selected but OPENROUTER_API_KEY is not set. Add your key from https://openrouter.ai/keys to .env.")
    model = _without_prefix(
        _required_model(config, hint="Set it to an OpenRouter model id such as 'anthropic/claude-sonnet-5.6'."),
        "openrouter/",
    )
    return dspy.LM(
        f"openrouter/{model}",
        api_key=api_key,
        model_type="chat",
        **config.generation_options,
    )


def _build_ollama_lm(settings: Settings, config: _LMConfig) -> dspy.LM:
    model = _without_prefix(
        _required_model(config, hint="Set it to an installed Ollama model, e.g. 'qwen3:8b' (see `ollama list`)."),
        "ollama/",
    )
    return dspy.LM(
        f"ollama/{model}",
        api_base=settings.ollama_base_url,
        model_type="chat",
        **config.generation_options,
    )


def _build_lmstudio_lm(settings: Settings, config: _LMConfig) -> dspy.LM:
    model = _without_prefix(
        _required_model(config, hint="Set it to the model id shown by LM Studio's local server (GET /v1/models)."),
        "openai/",
        "lmstudio/",
    )
    api_key = _secret_value(settings.lmstudio_api_key) or "lm-studio"
    return dspy.LM(
        f"openai/{model}",
        api_base=settings.lmstudio_base_url,
        api_key=api_key,
        model_type="chat",
        **config.generation_options,
    )


def _reasoning_suffix(reasoning_effort: str | None) -> str:
    return f" reasoning={reasoning_effort}" if reasoning_effort is not None else ""


def _describe_openrouter(settings: Settings, description: _LMDescription) -> str:
    key_status = "set" if _secret_value(settings.openrouter_api_key) else "missing"
    shown_model = description.model if description.model is not None else "<unset>"
    return f"openrouter model={shown_model}{_reasoning_suffix(description.reasoning_effort)} api_key={key_status}"


def _describe_ollama(settings: Settings, description: _LMDescription) -> str:
    return f"ollama model={description.model or '<unset>'} base_url={settings.ollama_base_url}{_reasoning_suffix(description.reasoning_effort)}"


def _describe_lmstudio(settings: Settings, description: _LMDescription) -> str:
    return f"lmstudio model={description.model or '<unset>'} base_url={settings.lmstudio_base_url}{_reasoning_suffix(description.reasoning_effort)}"


@dataclass(frozen=True)
class _ProviderSpec:
    """Provider-specific default model, LM construction, and description."""

    default_model_setting: str
    default_model_env_var: str
    build: Callable[[Settings, _LMConfig], dspy.LM]
    describe: Callable[[Settings, _LMDescription], str]

    def default_model(self, settings: Settings) -> str | None:
        value = getattr(settings, self.default_model_setting)
        return value if isinstance(value, str) else None


_PROVIDER_SPECS: dict[str, _ProviderSpec] = {
    "openrouter": _ProviderSpec(
        default_model_setting="openrouter_model",
        default_model_env_var="OPENROUTER_MODEL",
        build=_build_openrouter_lm,
        describe=_describe_openrouter,
    ),
    "lmstudio": _ProviderSpec(
        default_model_setting="lmstudio_model",
        default_model_env_var="LMSTUDIO_MODEL",
        build=_build_lmstudio_lm,
        describe=_describe_lmstudio,
    ),
    "ollama": _ProviderSpec(
        default_model_setting="ollama_model",
        default_model_env_var="OLLAMA_MODEL",
        build=_build_ollama_lm,
        describe=_describe_ollama,
    ),
}


def _provider_spec(provider: str, *, prefix: str = "") -> _ProviderSpec:
    spec = _PROVIDER_SPECS.get(provider)
    if spec is None:
        raise LLMConfigError(f"{prefix}Unsupported LLM provider: {provider!r}")
    return spec


def _build_provider_lm(settings: Settings, config: _LMConfig) -> dspy.LM:
    spec = _provider_spec(config.provider, prefix=_role_prefix(config))
    return spec.build(settings, config)


def build_lm(settings: Settings | None = None) -> dspy.LM:
    """Build a ``dspy.LM`` for the provider selected in ``settings``.

    * ``openrouter`` uses DSPy's native OpenRouter route (``openrouter/<model>``).
    * ``ollama`` uses DSPy's native Ollama route (``ollama/<model>``); the server is keyless.
    * ``lmstudio`` targets LM Studio's OpenAI-compatible server through the native OpenAI
      Chat Completions route (``openai/<model>`` with ``api_base`` and ``model_type="chat"``).
    """
    settings = settings or get_settings()
    provider = resolve_provider(settings)
    spec = _provider_spec(provider)
    return _build_provider_lm(
        settings,
        _LMConfig(
            provider=provider,
            model=spec.default_model(settings),
            model_env_var=spec.default_model_env_var,
            generation_options=_generation_options(
                settings.llm_temperature,
                settings.llm_max_tokens,
                settings.llm_reasoning_effort,
            ),
        ),
    )


_T = TypeVar("_T")


def _parse_role_option(
    parser: Callable[[object], _T | None],
    value: object,
    *,
    label: str,
    env_var: str,
    default: _T,
) -> _T:
    try:
        parsed = parser(value)
    except RoleValueError as exc:
        raise LLMConfigError(f"{label}: {env_var} {exc}") from exc
    return default if parsed is None else parsed


@dataclass(frozen=True)
class _RoleOverrides:
    """Stripped string overrides shared by strict construction and tolerant description."""

    provider: str | None
    model: str | None
    reasoning_effort: str | None


def _normalized_role_overrides(configured: RoleLLMOverrides) -> _RoleOverrides:
    def clean(value: str | None) -> str | None:
        if not isinstance(value, str):
            return None
        stripped = value.strip()
        return stripped or None

    return _RoleOverrides(
        provider=clean(configured.provider),
        model=clean(configured.model),
        reasoning_effort=clean(configured.reasoning_effort),
    )


def _resolve_role_config(settings: Settings, role: LLMRole) -> _LMConfig:
    if role not in ROLE_LLM_SPECS:
        supported = ", ".join(ROLE_LLM_SPECS)
        raise LLMConfigError(f"Unknown LLM role {role!r}. Expected one of: {supported}.")
    spec = ROLE_LLM_SPECS[role]
    configured = settings.role_llm(role)
    overrides = _normalized_role_overrides(configured)

    provider = overrides.provider or settings.llm_provider
    if provider not in _PROVIDER_SPECS:
        supported = ", ".join(_PROVIDER_SPECS)
        raise LLMConfigError(f"{spec.label}: unsupported provider {provider!r}. Set {spec.env_var('provider')} to one of: {supported}.")

    model_env_var = spec.model_env_var
    if overrides.model is None:
        raise LLMConfigError(f"{spec.label}: {model_env_var} is not set. Set it to the model id for the selected provider.")

    temperature = _parse_role_option(
        parse_role_temperature,
        configured.temperature,
        label=spec.label,
        env_var=spec.env_var("temperature"),
        default=settings.llm_temperature,
    )
    max_tokens = _parse_role_option(
        parse_role_max_tokens,
        configured.max_tokens,
        label=spec.label,
        env_var=spec.env_var("max_tokens"),
        default=settings.llm_max_tokens,
    )

    reasoning_value = overrides.reasoning_effort
    if reasoning_value is not None:
        if reasoning_value not in _REASONING_EFFORTS:
            supported_reasoning = ", ".join(_REASONING_EFFORTS)
            raise LLMConfigError(
                f"{spec.label}: unsupported reasoning effort {reasoning_value!r}. Set {spec.env_var('reasoning_effort')} to one of: {supported_reasoning}."
            )
        reasoning_effort: str | None = reasoning_value
    else:
        reasoning_effort = settings.llm_reasoning_effort

    return _LMConfig(
        provider=provider,
        model=overrides.model,
        model_env_var=model_env_var,
        generation_options=_generation_options(temperature, max_tokens, reasoning_effort),
        role_label=spec.label,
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


def _describe_provider(settings: Settings, provider: str, description: _LMDescription) -> str:
    spec = _PROVIDER_SPECS.get(provider)
    if spec is None:
        return str(provider)
    return spec.describe(settings, description)


def _describe_role(settings: Settings, role: LLMRole) -> str:
    if role not in ROLE_LLM_SPECS:
        return f"Unknown LLM role {role!r}."
    overrides = _normalized_role_overrides(settings.role_llm(role))
    provider = overrides.provider or settings.llm_provider
    reasoning_effort = overrides.reasoning_effort or settings.llm_reasoning_effort
    return _describe_provider(settings, provider, _LMDescription(overrides.model, reasoning_effort))


def describe_llm(settings: Settings | None = None, *, role: LLMRole | None = None) -> str:
    """Return a human-readable, secret-free summary of the selected LLM.

    With no ``role``, this describes the shared default LLM configuration. With a
    ``role``, it describes that role's resolved provider, model, reasoning effort,
    and credential status without validating role options or raising for incomplete
    configuration: unset models render as ``<unset>``, missing API keys as
    ``api_key=missing``, unsupported role providers render their raw provider name
    like the default path, and unknown roles render a readable message instead of
    raising. Malformed numeric overrides are not displayed, while a configured
    reasoning effort is rendered verbatim; building the role LM with
    :func:`build_role_lm` remains strict and reports configuration errors.
    """
    settings = settings or get_settings()
    if role is not None:
        return _describe_role(settings, role)
    provider = resolve_provider(settings)
    spec = _PROVIDER_SPECS.get(provider)
    model = spec.default_model(settings) if spec is not None else None
    return _describe_provider(settings, provider, _LMDescription(model, settings.llm_reasoning_effort))
