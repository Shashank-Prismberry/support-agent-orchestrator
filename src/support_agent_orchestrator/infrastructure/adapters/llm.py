"""Infrastructure model factory for constructing LangChain chat models from Settings."""

from __future__ import annotations

from typing import Final

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

from support_agent_orchestrator.config.settings import Settings

SUPPORTED_LLM_PROVIDERS: Final[frozenset[str]] = frozenset({"groq", "gemini"})


class LLMConfigurationError(ValueError):
    """Raised when LLM provider configuration is missing or invalid (never contains secrets)."""


class ChatModelFactory:
    """Reusable factory constructing LangChain chat models from centralized Settings."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def create_chat_model(self) -> BaseChatModel:
        """Construct and return a configured LangChain BaseChatModel."""
        provider = (self._settings.llm_provider or "").strip().lower()
        if provider not in SUPPORTED_LLM_PROVIDERS:
            raise LLMConfigurationError(
                f"Unsupported LLM_PROVIDER '{self._settings.llm_provider}'. "
                f"Supported providers: {sorted(SUPPORTED_LLM_PROVIDERS)}."
            )

        if provider == "groq":
            return self._create_groq_model()
        if provider == "gemini":
            return self._create_gemini_model()

        raise LLMConfigurationError(f"Unsupported LLM_PROVIDER '{provider}'.")

    def _create_groq_model(self) -> ChatGroq:
        api_key = self._settings.groq_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise LLMConfigurationError(
                "GROQ_API_KEY must be configured before constructing a Groq chat model."
            )

        model_name = (self._settings.groq_model or "").strip()
        if not model_name:
            raise LLMConfigurationError(
                "GROQ_MODEL must be configured before constructing a Groq chat model."
            )

        kwargs: dict[str, object] = {
            "model_name": model_name,
            "groq_api_key": api_key,
            "temperature": self._settings.llm_temperature,
        }
        if self._settings.llm_max_tokens is not None:
            kwargs["max_tokens"] = self._settings.llm_max_tokens

        return ChatGroq(**kwargs)  # type: ignore[arg-type]

    def _create_gemini_model(self) -> ChatGoogleGenerativeAI:
        api_key = self._settings.gemini_api_key
        if api_key is None or not api_key.get_secret_value().strip():
            raise LLMConfigurationError(
                "GEMINI_API_KEY must be configured before constructing a Gemini chat model."
            )

        model_name = (self._settings.gemini_model or "").strip()
        if not model_name:
            raise LLMConfigurationError(
                "GEMINI_MODEL must be configured before constructing a Gemini chat model."
            )

        kwargs: dict[str, object] = {
            "model": model_name,
            "google_api_key": api_key.get_secret_value(),
            "temperature": self._settings.llm_temperature,
        }
        if self._settings.llm_max_tokens is not None:
            kwargs["max_output_tokens"] = self._settings.llm_max_tokens

        return ChatGoogleGenerativeAI(**kwargs)  # type: ignore[arg-type]
