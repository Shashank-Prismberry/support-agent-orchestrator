"""Unit tests for LangChainSupervisorRouter (no live Groq API calls)."""

import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

from support_agent_orchestrator.application.supervisor import SupervisorRoutingError
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.infrastructure.adapters.supervisor_router import (
    LangChainSupervisorRouter,
)
from support_agent_orchestrator.ports.routing import RoutingInput, RoutingMessage

SECRET_MARKER = "gsk_secret_do_not_leak_999"


class _FakeStructuredModel:
    def __init__(self, response: Any = None, exc: BaseException | None = None) -> None:
        self._response = response
        self._exc = exc
        self.calls: list[Any] = []
        self.invoke_called = False

    async def ainvoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._exc is not None:
            raise self._exc
        return self._response

    def invoke(self, messages: Any) -> Any:
        self.invoke_called = True
        raise AssertionError("Synchronous invoke must not be used")


class _FakeChatModel:
    def __init__(self, structured_model: _FakeStructuredModel) -> None:
        self._structured = structured_model
        self.schema_passed: Any = None

    def with_structured_output(self, schema: Any) -> _FakeStructuredModel:
        self.schema_passed = schema
        return self._structured


@pytest.mark.asyncio
async def test_protocol_and_factory_reuse():
    """LangChainSupervisorRouter satisfies SupervisorRouter and reuses factory model."""
    fake_model = _FakeChatModel(_FakeStructuredModel())
    factory = MagicMock(spec=ChatModelFactory)
    factory.create_chat_model.return_value = fake_model

    router = LangChainSupervisorRouter(model_factory=factory)
    assert callable(getattr(router, "route", None))
    factory.create_chat_model.assert_called_once()
    assert fake_model.schema_passed is not None


@pytest.mark.parametrize(
    ("user_text", "expected_specialist"),
    [
        ("Please check ticket TCK-101 status", "triage"),
        ("How do I configure SSO in the dashboard?", "knowledge"),
        ("I need a refund for invoice inv-55", "billing"),
    ],
)
@pytest.mark.asyncio
async def test_routes_triage_knowledge_and_billing(user_text: str, expected_specialist: str):
    """Verify triage, knowledge, and billing specialist selection."""
    fake_structured = _FakeStructuredModel(
        response={"specialist": expected_specialist, "reason": "Matched domain"}
    )
    router = LangChainSupervisorRouter(chat_model=_FakeChatModel(fake_structured))  # type: ignore[arg-type]

    result = await router.route(
        RoutingInput(messages=(RoutingMessage(role="human", content=user_text),))
    )
    assert result == expected_specialist
    assert len(fake_structured.calls) == 1
    assert fake_structured.invoke_called is False
    assert user_text in fake_structured.calls[0][1].content


@pytest.mark.asyncio
async def test_unknown_specialist_and_invalid_output_raise_without_fallback():
    """Unknown specialist or invalid structured output raises SupervisorRoutingError."""
    for bad_resp in (
        {"specialist": "invented_agent", "reason": "oops"},
        {"wrong_key": "triage"},
    ):
        fake_structured = _FakeStructuredModel(response=bad_resp)
        router = LangChainSupervisorRouter(chat_model=_FakeChatModel(fake_structured))  # type: ignore[arg-type]
        with pytest.raises(SupervisorRoutingError):
            await router.route(
                RoutingInput(messages=(RoutingMessage(role="human", content="Help"),))
            )


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError(f"API error {SECRET_MARKER}"),
        TimeoutError(f"Timeout {SECRET_MARKER}"),
    ],
)
@pytest.mark.asyncio
async def test_provider_and_timeout_errors_never_leak_secrets(exc: BaseException, caplog):
    """Provider/timeout errors raise SupervisorRoutingError without leaking secrets."""
    fake_structured = _FakeStructuredModel(exc=exc)
    router = LangChainSupervisorRouter(chat_model=_FakeChatModel(fake_structured))  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING):
        with pytest.raises(SupervisorRoutingError) as exc_info:
            await router.route(
                RoutingInput(messages=(RoutingMessage(role="human", content="Check ticket"),))
            )

    assert SECRET_MARKER not in str(exc_info.value)
    assert SECRET_MARKER not in caplog.text
