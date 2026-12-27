"""Application settings, loaded from environment variables and the project ``.env`` file."""

from __future__ import annotations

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


class RoleLLMSettings(BaseModel):
    """Raw role-specific LLM overrides before role validation.

    String unions keep malformed ``.env`` values from failing whole-app settings validation;
    :func:`project_planner.llm.build_role_lm` validates them and raises ``LLMConfigError``.
    """

    provider: str | None = None
    model: str | None = None
    temperature: float | str | None = None
    max_tokens: int | str | None = None
    reasoning_effort: str | None = None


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

    def role_llm(self, role: LLMRole) -> RoleLLMSettings:
        """Return the raw LLM overrides configured for ``role``."""
        if role == "strong":
            return RoleLLMSettings(
                provider=self.llm_strong_provider,
                model=self.llm_strong_model,
                temperature=self.llm_strong_temperature,
                max_tokens=self.llm_strong_max_tokens,
                reasoning_effort=self.llm_strong_reasoning_effort,
            )
        if role == "triager":
            return RoleLLMSettings(
                provider=self.llm_triager_provider,
                model=self.llm_triager_model,
                temperature=self.llm_triager_temperature,
                max_tokens=self.llm_triager_max_tokens,
                reasoning_effort=self.llm_triager_reasoning_effort,
            )
        raise ValueError(f"Unknown LLM role: {role!r}")

    @field_validator("llm_strong_temperature", "llm_triager_temperature", mode="before")
    @classmethod
    def _parse_role_temperature(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            try:
                return float(stripped)
            except ValueError:
                return value
        return value

    @field_validator("llm_strong_max_tokens", "llm_triager_max_tokens", mode="before")
    @classmethod
    def _parse_role_max_tokens(cls, value: object) -> object:
        if isinstance(value, str):
            stripped = value.strip()
            if not stripped:
                return None
            try:
                return int(stripped)
            except ValueError:
                return value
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
