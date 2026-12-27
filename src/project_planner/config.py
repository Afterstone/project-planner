"""Application settings, loaded from environment variables and the project ``.env`` file."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openrouter", "lmstudio", "ollama"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
LLMRole = Literal["strong", "triager"]
AppEnvironment = Literal["development", "production"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


@dataclass(frozen=True)
class RoleLLMSpec:
    """Static metadata for a named LLM role."""

    env_prefix: str
    label: str

    def env_var(self, option: str) -> str:
        return f"{self.env_prefix}_{option.upper()}"

    @property
    def model_env_var(self) -> str:
        return self.env_var("model")

    def setting_name(self, role: LLMRole, option: str) -> str:
        return f"llm_{role}_{option}"


ROLE_LLM_SPECS: dict[LLMRole, RoleLLMSpec] = {
    "strong": RoleLLMSpec(env_prefix="LLM_STRONG", label="Strong LLM role"),
    "triager": RoleLLMSpec(env_prefix="LLM_TRIAGER", label="Triager LLM role"),
}


class RoleValueError(ValueError):
    """Raised when a role-specific LLM option value is invalid."""


def parse_role_temperature(value: object) -> float | None:
    """Parse and validate a role temperature, returning ``None`` when unset."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = float(stripped)
        except ValueError as exc:
            raise RoleValueError("must be a number.") from exc
    elif isinstance(value, int | float):
        parsed = float(value)
    else:
        raise RoleValueError("must be a number.")
    if not math.isfinite(parsed):
        raise RoleValueError("must be a finite number.")
    if parsed < 0:
        raise RoleValueError("must be 0 or greater.")
    return parsed


def parse_role_max_tokens(value: object) -> int | None:
    """Parse and validate role max tokens, returning ``None`` when unset."""
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        try:
            parsed = int(stripped)
        except ValueError as exc:
            raise RoleValueError("must be a whole number.") from exc
    elif isinstance(value, int) and not isinstance(value, bool):
        parsed = value
    elif isinstance(value, float) and value.is_integer():
        parsed = int(value)
    else:
        raise RoleValueError("must be a whole number.")
    if parsed <= 0:
        raise RoleValueError("must be greater than 0.")
    return parsed


class RoleLLMOverrides(BaseModel):
    """Raw role-specific LLM overrides before role validation.

    String unions keep malformed ``.env`` values from failing whole-app settings validation;
    :func:`project_planner.llm.build_role_lm` validates them and raises ``LLMConfigError``.
    """

    provider: str | None = None
    model: str | None = None
    temperature: float | str | None = None
    max_tokens: int | str | None = None
    reasoning_effort: str | None = None


ROLE_LLM_OPTIONS: tuple[str, ...] = tuple(RoleLLMOverrides.model_fields)


class Settings(BaseSettings):
    """Runtime configuration for project-planner.

    Values come from (in order of precedence) init kwargs, environment variables, the
    project ``.env`` file, and the defaults below. Blank values in ``.env`` are ignored
    so that unset secrets fall back to ``None`` instead of parsing as empty strings.
    """

    model_config = SettingsConfigDict(
        env_file=ENV_FILE,
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
        case_sensitive=False,
    )

    # Runtime mode: "development" enables local conveniences such as hot reload;
    # "production" disables them. Default to production so dev-only features are opt-in.
    environment: AppEnvironment = "production"

    # GitHub Projects (v2) — classic PAT with the "project" scope
    github_project_token: SecretStr | None = None
    github_project_owner: str = "Afterstone"
    github_project_number: int = Field(default=11, gt=0)

    # GitHub repository — fine-grained PAT with access to the repo and Issues: Read
    github_repo_token: SecretStr | None = None
    github_repo: str = "Afterstone/project-planner"

    # Judge rules (optional YAML override; defaults to judge_rules.yaml in the project root)
    judge_rules_file: Path | None = None

    # Synthetic training vertical SQLite database (connected, migrated with Alembic)
    training_database_url: str = f"sqlite:///{PROJECT_ROOT / 'training.db'}"

    # LLM (DSPy)
    llm_provider: LLMProvider = "openrouter"
    llm_temperature: float = Field(default=0.0, ge=0.0)
    llm_max_tokens: int = Field(default=2048, gt=0)
    llm_reasoning_effort: ReasoningEffort | None = None

    # OpenRouter
    openrouter_api_key: SecretStr | None = None
    openrouter_model: str = "anthropic/claude-sonnet-5.6"

    # LM Studio (local OpenAI-compatible server)
    lmstudio_base_url: str = "http://localhost:1234/v1"
    lmstudio_api_key: SecretStr | None = None
    lmstudio_model: str | None = None

    # Ollama (local OpenAI-compatible server)
    ollama_base_url: str = "http://localhost:11434/v1"
    ollama_model: str | None = None

    # Role-specific LLM overrides. The strong role covers Rubric discovery, Synthetic Project
    # Board Item generation, and Grading; the Triager role covers Triage. Provider and options
    # fall back to the shared LLM configuration above, while each role must configure its own model.
    # Values are validated when the role client is built so an unused or invalid role
    # never stops the existing review/refinement configuration from loading.
    llm_strong_provider: str | None = None
    llm_strong_model: str | None = None
    llm_strong_temperature: float | str | None = None
    llm_strong_max_tokens: int | str | None = None
    llm_strong_reasoning_effort: str | None = None

    llm_triager_provider: str | None = None
    llm_triager_model: str | None = None
    llm_triager_temperature: float | str | None = None
    llm_triager_max_tokens: int | str | None = None
    llm_triager_reasoning_effort: str | None = None

    def role_llm(self, role: LLMRole) -> RoleLLMOverrides:
        """Return the raw LLM overrides configured for ``role``."""
        if role not in ROLE_LLM_SPECS:
            raise ValueError(f"Unknown LLM role: {role!r}")
        spec = ROLE_LLM_SPECS[role]
        return RoleLLMOverrides.model_validate({option: getattr(self, spec.setting_name(role, option)) for option in ROLE_LLM_OPTIONS})

    @field_validator("llm_strong_temperature", "llm_triager_temperature", mode="before")
    @classmethod
    def _parse_role_temperature(cls, value: object) -> object:
        try:
            return parse_role_temperature(value)
        except RoleValueError:
            return value

    @field_validator("llm_strong_max_tokens", "llm_triager_max_tokens", mode="before")
    @classmethod
    def _parse_role_max_tokens(cls, value: object) -> object:
        try:
            return parse_role_max_tokens(value)
        except RoleValueError:
            return value

    @field_validator("environment", mode="before")
    @classmethod
    def _normalize_environment(cls, value: object) -> object:
        if isinstance(value, str):
            aliases = {
                "dev": "development",
                "development": "development",
                "prod": "production",
                "production": "production",
            }
            normalized = aliases.get(value.strip().lower())
            if normalized is not None:
                return normalized
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return Settings()
