"""Unit tests for centralized LLM Settings and ChatModelFactory (no real API calls)."""

from unittest.mock import MagicMock, patch

import pytest

from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.infrastructure.adapters.llm import (
    ChatModelFactory,
    LLMConfigurationError,
)

BASE_DB_URL = "postgresql+asyncpg://orchestrator_user:testpass@localhost:5433/orchestrator_db"


def test_settings_loads_without_llm_credentials_or_model(monkeypatch):
    """Unrelated app startup succeeds when GROQ_API_KEY and GROQ_MODEL are unset."""
    monkeypatch.setenv("DATABASE_URL", BASE_DB_URL)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    settings = Settings(_env_file=None)
    assert settings.llm_provider == "groq"
    assert settings.groq_api_key is None
    assert settings.groq_model is None
    assert settings.llm_temperature == 0.0
    assert settings.llm_max_tokens is None


def test_settings_reads_groq_env_vars_and_redacts_secret(monkeypatch):
    """Settings reads Groq env vars and does not expose GROQ_API_KEY in repr/str."""
    secret_val = "gsk_fake_test_secret_98765"
    monkeypatch.setenv("DATABASE_URL", BASE_DB_URL)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", secret_val)
    monkeypatch.setenv("GROQ_MODEL", "test-model-id")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.2")
    monkeypatch.setenv("LLM_MAX_TOKENS", "512")

    settings = Settings(_env_file=None)
    assert settings.llm_provider == "groq"
    assert settings.groq_model == "test-model-id"
    assert settings.llm_temperature == 0.2
    assert settings.llm_max_tokens == 512
    assert settings.groq_api_key is not None
    assert settings.groq_api_key.get_secret_value() == secret_val
    assert secret_val not in repr(settings)
    assert secret_val not in str(settings)


def test_factory_constructs_chat_groq_with_configured_values(monkeypatch):
    """ChatModelFactory passes model_name, groq_api_key, temperature, and max_tokens."""
    secret_val = "gsk_fake_factory_key_123"
    monkeypatch.setenv("DATABASE_URL", BASE_DB_URL)
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.setenv("GROQ_API_KEY", secret_val)
    monkeypatch.setenv("GROQ_MODEL", "configured-groq-model")
    monkeypatch.setenv("LLM_TEMPERATURE", "0.3")
    monkeypatch.setenv("LLM_MAX_TOKENS", "1024")

    settings = Settings(_env_file=None)
    factory = ChatModelFactory(settings)

    mock_model = MagicMock()
    with patch(
        "support_agent_orchestrator.infrastructure.adapters.llm.ChatGroq",
        return_value=mock_model,
    ) as mock_chat_groq:
        result = factory.create_chat_model()

    assert result is mock_model
    mock_chat_groq.assert_called_once()
    call_kwargs = mock_chat_groq.call_args.kwargs
    assert call_kwargs["model_name"] == "configured-groq-model"
    assert call_kwargs["groq_api_key"].get_secret_value() == secret_val
    assert call_kwargs["temperature"] == 0.3
    assert call_kwargs["max_tokens"] == 1024


def test_factory_raises_clear_error_on_missing_api_key(monkeypatch):
    """Missing GROQ_API_KEY raises LLMConfigurationError without leaking secrets."""
    monkeypatch.setenv("DATABASE_URL", BASE_DB_URL)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.setenv("GROQ_MODEL", "configured-groq-model")

    factory = ChatModelFactory(Settings(_env_file=None))
    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY"):
        factory.create_chat_model()


def test_factory_raises_clear_error_on_missing_model_name(monkeypatch):
    """Missing GROQ_MODEL raises LLMConfigurationError without falling back."""
    secret_val = "gsk_fake_key_no_leak"
    monkeypatch.setenv("DATABASE_URL", BASE_DB_URL)
    monkeypatch.setenv("GROQ_API_KEY", secret_val)
    monkeypatch.delenv("GROQ_MODEL", raising=False)

    factory = ChatModelFactory(Settings(_env_file=None))
    with pytest.raises(LLMConfigurationError, match="GROQ_MODEL") as exc_info:
        factory.create_chat_model()
    assert secret_val not in str(exc_info.value)


def test_factory_raises_clear_error_on_unsupported_provider(monkeypatch):
    """Unsupported LLM_PROVIDER raises LLMConfigurationError."""
    monkeypatch.setenv("DATABASE_URL", BASE_DB_URL)
    monkeypatch.setenv("LLM_PROVIDER", "unsupported_provider")

    factory = ChatModelFactory(Settings(_env_file=None))
    with pytest.raises(LLMConfigurationError, match="Unsupported LLM_PROVIDER"):
        factory.create_chat_model()
