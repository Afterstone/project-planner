"""Application settings, loaded from environment variables and the project ``.env`` file."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LLMProvider = Literal["openrouter", "lmstudio", "ollama"]
ReasoningEffort = Literal["none", "minimal", "low", "medium", "high", "xhigh", "max"]
AppEnvironment = Literal["development", "production"]

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = PROJECT_ROOT / ".env"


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
