"""Tests for settings loading from .env and environment variables."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from project_planner.config import PROJECT_ROOT, Settings
from project_planner.llm import LLMConfigError, build_lm, build_role_lm
from project_planner.training import TrainingDatabase


def test_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.environment == "production"
    assert settings.github_project_token is None
    assert settings.github_project_owner == "Afterstone"
    assert settings.github_project_number == 11
    assert settings.github_repo_token is None
    assert settings.github_repo == "Afterstone/project-planner"
    assert settings.judge_rules_file is None
    assert settings.training_database_url == f"sqlite:///{PROJECT_ROOT / 'training.db'}"
    assert settings.llm_provider == "openrouter"
    assert settings.llm_temperature == 0.0
    assert settings.llm_max_tokens == 2048
    assert settings.llm_reasoning_effort is None
    assert settings.openrouter_api_key is None
    assert settings.openrouter_model == "anthropic/claude-sonnet-5.6"
    assert settings.lmstudio_base_url == "http://localhost:1234/v1"
    assert settings.lmstudio_model is None
    assert settings.ollama_base_url == "http://localhost:11434/v1"
    assert settings.ollama_model is None
    assert settings.llm_strong_provider is None
    assert settings.llm_strong_model is None
    assert settings.llm_strong_temperature is None
    assert settings.llm_strong_max_tokens is None
    assert settings.llm_strong_reasoning_effort is None
    assert settings.llm_triager_provider is None
    assert settings.llm_triager_model is None
    assert settings.llm_triager_temperature is None
    assert settings.llm_triager_max_tokens is None
    assert settings.llm_triager_reasoning_effort is None


def test_reads_values_from_dotenv(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "GITHUB_PROJECT_TOKEN=ghp_example",
                "GITHUB_REPO_TOKEN=github_pat_example",
                "GITHUB_REPO=Afterstone/other-repo",
                "GITHUB_PROJECT_NUMBER=42",
                "LLM_PROVIDER=ollama",
                "OLLAMA_MODEL=qwen3:8b",
                "OPENROUTER_API_KEY=sk-or-file",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.github_project_token is not None
    assert settings.github_project_token.get_secret_value() == "ghp_example"
    assert settings.github_repo_token is not None
    assert settings.github_repo_token.get_secret_value() == "github_pat_example"
    assert settings.github_repo == "Afterstone/other-repo"
    assert settings.github_project_number == 42
    assert settings.llm_provider == "ollama"
    assert settings.ollama_model == "qwen3:8b"
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "sk-or-file"


def test_environment_overrides_dotenv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=from-file\nLLM_PROVIDER=openrouter\n", encoding="utf-8")
    monkeypatch.setenv("OPENROUTER_API_KEY", "from-env")
    monkeypatch.setenv("LLM_PROVIDER", "lmstudio")
    monkeypatch.setenv("LMSTUDIO_MODEL", "qwen/qwen3-8b")

    settings = Settings(_env_file=env_file)

    assert settings.llm_provider == "lmstudio"
    assert settings.lmstudio_model == "qwen/qwen3-8b"
    assert settings.openrouter_api_key is not None
    assert settings.openrouter_api_key.get_secret_value() == "from-env"


def test_blank_dotenv_values_are_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "GITHUB_PROJECT_TOKEN=\nGITHUB_REPO_TOKEN=\nOPENROUTER_API_KEY=\nOLLAMA_MODEL=\nLMSTUDIO_MODEL=\nLLM_TEMPERATURE=\nLLM_REASONING_EFFORT=\nLLM_PROVIDER=\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.github_project_token is None
    assert settings.github_repo_token is None
    assert settings.openrouter_api_key is None
    assert settings.ollama_model is None
    assert settings.lmstudio_model is None
    assert settings.llm_temperature == 0.0
    assert settings.llm_reasoning_effort is None
    assert settings.llm_provider == "openrouter"


def test_reads_reasoning_effort_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_REASONING_EFFORT", "high")

    settings = Settings(_env_file=None)

    assert settings.llm_reasoning_effort == "high"


def test_reads_training_database_url_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRAINING_DATABASE_URL", "sqlite:///custom-training.db")

    settings = Settings(_env_file=None)

    assert settings.training_database_url == "sqlite:///custom-training.db"


def test_env_example_does_not_override_default_training_database() -> None:
    settings = Settings(_env_file=PROJECT_ROOT / ".env.example")

    assert settings.training_database_url == f"sqlite:///{PROJECT_ROOT / 'training.db'}"


def test_relative_training_database_url_is_resolved_from_working_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRAINING_DATABASE_URL", "sqlite:///relative-training.db")

    settings = Settings(_env_file=None)
    with TrainingDatabase(settings.training_database_url):
        pass

    assert (tmp_path / "relative-training.db").exists()


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("production", "production"),
        ("prod", "production"),
        ("development", "development"),
        ("dev", "development"),
    ],
)
def test_reads_environment_from_environment_variable(
    monkeypatch: pytest.MonkeyPatch,
    value: str,
    expected: str,
) -> None:
    monkeypatch.setenv("ENVIRONMENT", value)

    settings = Settings(_env_file=None)

    assert settings.environment == expected


def test_unknown_environment_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, environment="staging")


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_provider="not-a-provider")


def test_unknown_reasoning_effort_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, llm_reasoning_effort="turbo")


def test_reads_role_specific_llm_settings_from_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_STRONG_PROVIDER", "ollama")
    monkeypatch.setenv("LLM_STRONG_MODEL", "qwen3:32b")
    monkeypatch.setenv("LLM_STRONG_TEMPERATURE", "0.3")
    monkeypatch.setenv("LLM_STRONG_MAX_TOKENS", "4096")
    monkeypatch.setenv("LLM_STRONG_REASONING_EFFORT", "high")
    monkeypatch.setenv("LLM_TRIAGER_PROVIDER", "openrouter")
    monkeypatch.setenv("LLM_TRIAGER_MODEL", "deepseek/deepseek-v4.1-flash")
    monkeypatch.setenv("LLM_TRIAGER_TEMPERATURE", "0.0")
    monkeypatch.setenv("LLM_TRIAGER_MAX_TOKENS", "1024")
    monkeypatch.setenv("LLM_TRIAGER_REASONING_EFFORT", "minimal")

    settings = Settings(_env_file=None)

    assert settings.llm_strong_provider == "ollama"
    assert settings.llm_strong_model == "qwen3:32b"
    assert settings.llm_strong_temperature == 0.3
    assert settings.llm_strong_max_tokens == 4096
    assert settings.llm_strong_reasoning_effort == "high"
    assert settings.llm_triager_provider == "openrouter"
    assert settings.llm_triager_model == "deepseek/deepseek-v4.1-flash"
    assert settings.llm_triager_temperature == 0.0
    assert settings.llm_triager_max_tokens == 1024
    assert settings.llm_triager_reasoning_effort == "minimal"


def test_blank_role_specific_llm_values_are_ignored(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "LLM_STRONG_PROVIDER=\nLLM_STRONG_MODEL=\nLLM_STRONG_TEMPERATURE=\nLLM_STRONG_MAX_TOKENS=\nLLM_STRONG_REASONING_EFFORT=\n"
        "LLM_TRIAGER_PROVIDER=\nLLM_TRIAGER_MODEL=\nLLM_TRIAGER_TEMPERATURE=\nLLM_TRIAGER_MAX_TOKENS=\nLLM_TRIAGER_REASONING_EFFORT=\n",
        encoding="utf-8",
    )

    settings = Settings(_env_file=env_file)

    assert settings.llm_strong_provider is None
    assert settings.llm_strong_model is None
    assert settings.llm_strong_temperature is None
    assert settings.llm_strong_max_tokens is None
    assert settings.llm_strong_reasoning_effort is None
    assert settings.llm_triager_provider is None
    assert settings.llm_triager_model is None
    assert settings.llm_triager_temperature is None
    assert settings.llm_triager_max_tokens is None
    assert settings.llm_triager_reasoning_effort is None


def test_invalid_role_specific_configuration_does_not_break_loading_other_settings() -> None:
    settings = Settings(
        _env_file=None,
        llm_provider="openrouter",
        openrouter_api_key="sk-or-test",
        llm_strong_model="some-model",
        llm_strong_max_tokens="lots",
        llm_triager_provider="not-a-provider",
        llm_triager_model="some-model",
        llm_triager_temperature="hot",
    )

    assert settings.llm_provider == "openrouter"
    assert build_lm(settings) is not None
    with pytest.raises(LLMConfigError, match="LLM_STRONG_MAX_TOKENS must be a whole number"):
        build_role_lm("strong", settings)
    with pytest.raises(LLMConfigError, match="LLM_TRIAGER_PROVIDER"):
        build_role_lm("triager", settings)


def test_role_llm_rejects_unknown_role() -> None:
    settings = Settings(_env_file=None)

    with pytest.raises(ValueError, match="Unknown LLM role"):
        settings.role_llm("unknown")  # type: ignore[arg-type]


def test_secrets_are_not_in_repr() -> None:
    settings = Settings(
        _env_file=None,
        github_project_token="ghp_secret",
        github_repo_token="github_pat_secret",
        openrouter_api_key="sk-or-secret",
    )

    assert "ghp_secret" not in repr(settings)
    assert "github_pat_secret" not in repr(settings)
    assert "sk-or-secret" not in repr(settings)
