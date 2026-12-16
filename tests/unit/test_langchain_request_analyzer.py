"""Unit tests for LangChainRequestAnalyzer (no live Groq API calls)."""

import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

from support_agent_orchestrator.application.request_analysis import (
    InvalidRequestAnalysisOutputError,
    RequestAnalyzerProviderError,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.infrastructure.adapters.request_analyzer import (
    LangChainRequestAnalyzer,
)
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.routing import RoutingMessage

pytestmark = pytest.mark.asyncio


class _FakeStructuredModel:
    def __init__(self, response: Any = None, exc: BaseException | None = None) -> None:
        self._response = response
        self._exc = exc
        self.calls: list[Any] = []

    async def ainvoke(self, messages: Any) -> Any:
        self.calls.append(messages)
        if self._exc is not None:
            raise self._exc
        return self._response


class _FakeChatModel:
    def __init__(self, structured_model: _FakeStructuredModel) -> None:
        self._structured = structured_model
        self.schema_passed: Any = None

    def with_structured_output(self, schema: Any) -> _FakeStructuredModel:
        self.schema_passed = schema
        return self._structured


async def test_protocol_compatibility():
    """LangChainRequestAnalyzer satisfies the RequestAnalyzer Protocol."""
    fake_model = _FakeChatModel(_FakeStructuredModel())
    analyzer = LangChainRequestAnalyzer(chat_model=fake_model)  # type: ignore[arg-type]
    assert isinstance(analyzer, RequestAnalyzer)
    assert fake_model.schema_passed is not None


async def test_factory_injection_reuses_single_model_instance():
    """Passing model_factory constructs the chat model once at adapter initialization."""
    fake_model = _FakeChatModel(_FakeStructuredModel())
    factory = MagicMock(spec=ChatModelFactory)
    factory.create_chat_model.return_value = fake_model

    analyzer = LangChainRequestAnalyzer(model_factory=factory)
    assert isinstance(analyzer, RequestAnalyzer)
    factory.create_chat_model.assert_called_once()


async def test_valid_quick_context_and_deep_classifications():
    """Verify Quick, Context, and Deep classifications return validated RequestAnalysis."""
    cases = [
        (
            RequestAnalysisInput(current_request="Where is my invoice #123?"),
            RequestAnalysis(
                mode="quick",
                intent="billing",
                requested_outcomes=("Locate invoice #123",),
            ),
        ),
        (
            RequestAnalysisInput(
                current_request="Can you refund that charge?",
                conversation_context=(
                    RoutingMessage(role="human", content="I was double-charged on invoice inv-9."),
                ),
            ),
            RequestAnalysis(
                mode="context",
                intent="billing",
                requested_outcomes=("Check double-charge refund eligibility for invoice inv-9",),
            ),
        ),
        (
            RequestAnalysisInput(
                current_request=(
                    "Check ticket TCK-10, update its status, and explain our refund policy."
                )
            ),
            RequestAnalysis(
                mode="deep",
                intent="mixed",
                requested_outcomes=(
                    "Retrieve ticket TCK-10",
                    "Update ticket TCK-10 status",
                    "Explain refund policy",
                ),
            ),
        ),
    ]

    for req, expected in cases:
        fake_structured = _FakeStructuredModel(response=expected)
        fake_model = _FakeChatModel(fake_structured)
        analyzer = LangChainRequestAnalyzer(chat_model=fake_model)  # type: ignore[arg-type]

        result = await analyzer.analyze(req)
        assert result == expected
        assert len(fake_structured.calls) == 1
        prompt_messages = fake_structured.calls[0]
        assert req.current_request in prompt_messages[1].content


async def test_invalid_structured_output_raises_validation_error():
    """Invalid structured output raises InvalidRequestAnalysisOutputError (no fallback)."""
    fake_structured = _FakeStructuredModel(
        response={"mode": "invalid_mode", "intent": "billing", "requested_outcomes": ["x"]}
    )
    fake_model = _FakeChatModel(fake_structured)
    analyzer = LangChainRequestAnalyzer(chat_model=fake_model)  # type: ignore[arg-type]

    with pytest.raises(InvalidRequestAnalysisOutputError):
        await analyzer.analyze(RequestAnalysisInput(current_request="Help me"))


@pytest.mark.parametrize(
    "exc",
    [
        RuntimeError("Provider 500 gsk_secret_do_not_leak"),
        TimeoutError("Request timed out gsk_secret_do_not_leak"),
    ],
)
async def test_provider_and_timeout_errors_raise_safe_error_without_secrets(
    exc: BaseException,
    caplog,
):
    """Provider/timeout errors raise RequestAnalyzerProviderError without leaking secrets."""
    fake_structured = _FakeStructuredModel(exc=exc)
    fake_model = _FakeChatModel(fake_structured)
    analyzer = LangChainRequestAnalyzer(chat_model=fake_model)  # type: ignore[arg-type]

    with caplog.at_level(logging.WARNING):
        with pytest.raises(RequestAnalyzerProviderError) as exc_info:
            await analyzer.analyze(RequestAnalysisInput(current_request="Check my ticket"))

    assert "gsk_secret_do_not_leak" not in str(exc_info.value)
    assert "gsk_secret_do_not_leak" not in caplog.text


async def test_domain_aware_classification_cases() -> None:
    """Tests A-E: billing-only, triage+billing, knowledge+billing, conversational, context."""
    cases = [
        (
            RequestAnalysisInput(current_request="Check the status of invoice A and invoice B."),
            {
                "mode": "quick",
                "intent": "billing",
                "requested_outcomes": ["Check invoice A", "Check invoice B"],
                "required_specialists": ["billing"],
            },
            RequestAnalysis(
                mode="quick",
                intent="billing",
                requested_outcomes=("Check invoice A", "Check invoice B"),
                required_specialists=("billing",),
            ),
        ),
        (
            RequestAnalysisInput(
                current_request=(
                    "Retrieve all support tickets for customer Alice and prepare a $125 refund "
                    "for a duplicate charge."
                )
            ),
            {
                "mode": "deep",
                "intent": "mixed",
                "requested_outcomes": ["Retrieve tickets for Alice", "Prepare $125 refund"],
                "required_specialists": ["triage", "billing"],
            },
            RequestAnalysis(
                mode="deep",
                intent="mixed",
                requested_outcomes=("Retrieve tickets for Alice", "Prepare $125 refund"),
                required_specialists=("triage", "billing"),
            ),
        ),
        (
            RequestAnalysisInput(
                current_request=(
                    "Find the refund policy and check whether invoice A qualifies for a refund."
                )
            ),
            {
                "mode": "deep",
                "intent": "mixed",
                "requested_outcomes": ["Find refund policy", "Check invoice A eligibility"],
                "required_specialists": ["knowledge", "billing"],
            },
            RequestAnalysis(
                mode="deep",
                intent="mixed",
                requested_outcomes=("Find refund policy", "Check invoice A eligibility"),
                required_specialists=("knowledge", "billing"),
            ),
        ),
        (
            RequestAnalysisInput(current_request="Explain what a refund means."),
            {
                "mode": "conversational",
                "intent": "general_support",
                "requested_outcomes": ["Explain what a refund means"],
                "required_specialists": [],
            },
            RequestAnalysis(
                mode="conversational",
                intent="general_support",
                requested_outcomes=("Explain what a refund means",),
                required_specialists=(),
            ),
        ),
        (
            RequestAnalysisInput(
                current_request="Can you refund that charge?",
                conversation_context=(
                    RoutingMessage(role="human", content="I was double-charged on invoice A."),
                ),
            ),
            {
                "mode": "context",
                "intent": "billing",
                "requested_outcomes": ["Refund invoice A charge"],
                "required_specialists": ["billing"],
            },
            RequestAnalysis(
                mode="context",
                intent="billing",
                requested_outcomes=("Refund invoice A charge",),
                required_specialists=("billing",),
            ),
        ),
    ]

    for req, wire_dict, expected in cases:
        fake_model = _FakeChatModel(_FakeStructuredModel(response=wire_dict))
        analyzer = LangChainRequestAnalyzer(chat_model=fake_model)  # type: ignore[arg-type]
        result = await analyzer.analyze(req)
        assert result == expected


async def test_groq_oss_model_uses_strict_json_schema(monkeypatch: pytest.MonkeyPatch) -> None:
    """Groq GPT-OSS models bind _RequestAnalysisWire with method='json_schema', strict=True."""
    from langchain_groq import ChatGroq

    captured: list[dict[str, Any]] = []
    model = ChatGroq(model="openai/gpt-oss-20b", api_key="test-key")  # type: ignore[arg-type]

    def _fake_with_structured_output(self: Any, schema: Any, **kwargs: Any) -> Any:
        captured.append({"schema": schema, **kwargs})
        return _FakeStructuredModel()

    monkeypatch.setattr(ChatGroq, "with_structured_output", _fake_with_structured_output)
    LangChainRequestAnalyzer(chat_model=model)
    assert len(captured) == 1
    assert captured[0]["method"] == "json_schema"
    assert captured[0]["strict"] is True
