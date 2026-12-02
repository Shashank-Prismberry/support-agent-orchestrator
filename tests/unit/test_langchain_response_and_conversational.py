"""Unit tests for LangChainResponseSynthesizer and LangChainConversationalGenerator."""

import logging
from typing import Any
from unittest.mock import MagicMock

import pytest

from support_agent_orchestrator.application.conversational import (
    ConversationalResponseError,
    generate_conversational_response,
)
from support_agent_orchestrator.application.response_synthesis import ResponseSynthesizer
from support_agent_orchestrator.domain.aggregation import (
    AggregatedEvidence,
    AggregatedExecutionOutcome,
    TaskOutcomeSummary,
)
from support_agent_orchestrator.domain.execution import EvidenceRef
from support_agent_orchestrator.infrastructure.adapters.conversational_generator import (
    LangChainConversationalGenerator,
)
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.infrastructure.adapters.response_synthesizer import (
    LangChainResponseSynthesizer,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.routing import RoutingMessage

pytestmark = pytest.mark.asyncio
SECRET_MARKER = "gsk_secret_synth_999"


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
        self._structured_model = structured_model

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FakeStructuredModel:
        return self._structured_model


def _outcome(
    disposition: str = "completed",
    evidence: tuple[AggregatedEvidence, ...] = (),
    task_outcomes: tuple[TaskOutcomeSummary, ...] | None = None,
) -> AggregatedExecutionOutcome:
    tasks = task_outcomes or (
        TaskOutcomeSummary(
            task_id="t1",
            specialist="triage",
            status="succeeded" if disposition == "completed" else "failed",
            summary="Checked ticket TCK-1." if disposition == "completed" else "Failed.",
        ),
    )
    return AggregatedExecutionOutcome(
        disposition=disposition,  # type: ignore[arg-type]
        task_outcomes=tasks,
        evidence=evidence,
    )


async def test_response_synthesizer_protocol_and_model_reuse() -> None:
    """LangChainResponseSynthesizer conforms to ResponseSynthesizer and reuses model."""
    fake_structured = _FakeStructuredModel(
        response={"response_text": "Ticket [ticket:TCK-1] is open."}
    )
    fake_chat = _FakeChatModel(fake_structured)
    factory = MagicMock(spec=ChatModelFactory)
    factory.create_chat_model.return_value = fake_chat

    synth = LangChainResponseSynthesizer(model_factory=factory)
    assert isinstance(synth, ResponseSynthesizer)
    factory.create_chat_model.assert_called_once()

    ev = (
        AggregatedEvidence(
            evidence=EvidenceRef(source_type="ticket", identifier="TCK-1", summary="Open ticket"),
            task_id="t1",
        ),
    )
    out1 = await synth.synthesize(_outcome("completed", evidence=ev))
    out2 = await synth.synthesize(_outcome("completed", evidence=ev))
    assert out1 == "Ticket [ticket:TCK-1] is open."
    assert out2 == "Ticket [ticket:TCK-1] is open."
    factory.create_chat_model.assert_called_once()
    assert len(fake_structured.calls) == 2


async def test_synthesizer_rejects_fabricated_citations_and_falls_back() -> None:
    """Fabricated citations or false success claims trigger deterministic fallback."""
    bad_cite = LangChainResponseSynthesizer(
        chat_model=_FakeChatModel(
            _FakeStructuredModel(response={"response_text": "See [ticket:FAKE-999] for details."})
        )  # type: ignore[arg-type]
    )
    res1 = await bad_cite.synthesize(_outcome("completed", evidence=()))
    assert "FAKE-999" not in res1
    assert "I have completed your request:" in res1

    false_success = LangChainResponseSynthesizer(
        chat_model=_FakeChatModel(
            _FakeStructuredModel(response={"response_text": "All tasks succeeded!"})
        )  # type: ignore[arg-type]
    )
    partial_tasks = (
        TaskOutcomeSummary(
            task_id="t1", specialist="triage", status="succeeded", summary="Checked TCK-1."
        ),
        TaskOutcomeSummary(
            task_id="t2", specialist="billing", status="failed", summary="Refund failed."
        ),
    )
    res2 = await false_success.synthesize(
        _outcome("partial_failure", evidence=(), task_outcomes=partial_tasks)
    )
    assert "All tasks succeeded" not in res2
    assert "partially complete" in res2


async def test_synthesizer_provider_failure_falls_back_safely(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Provider failure falls back deterministically without leaking secrets."""
    synth = LangChainResponseSynthesizer(
        chat_model=_FakeChatModel(
            _FakeStructuredModel(exc=RuntimeError(f"Groq error {SECRET_MARKER}"))
        )  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING):
        res = await synth.synthesize(_outcome("failed"))
    assert "unable to complete" in res
    assert SECRET_MARKER not in res
    assert SECRET_MARKER not in caplog.text


async def test_conversational_generator_and_isolation() -> None:
    """Conversational generator handles greetings, reuses model, and fails safely."""
    fake_structured = _FakeStructuredModel(response={"response_text": "Hello! How can I help?"})
    fake_chat = _FakeChatModel(fake_structured)
    factory = MagicMock(spec=ChatModelFactory)
    factory.create_chat_model.return_value = fake_chat

    gen = LangChainConversationalGenerator(model_factory=factory)
    msg = await generate_conversational_response(gen, "Hi there!")
    assert msg.content == "Hello! How can I help?"
    await gen.generate(
        GenerationRequest(
            system_instruction="Sys",
            messages=(RoutingMessage(role="human", content="Thanks!"),),
        )
    )
    factory.create_chat_model.assert_called_once()
    assert len(fake_structured.calls) == 2

    err_gen = LangChainConversationalGenerator(
        chat_model=_FakeChatModel(_FakeStructuredModel(exc=RuntimeError(f"Boom {SECRET_MARKER}")))  # type: ignore[arg-type]
    )
    with pytest.raises(ConversationalResponseError) as exc_info:
        await generate_conversational_response(err_gen, "Hi")
    assert SECRET_MARKER not in str(exc_info.value)

    empty_gen = LangChainConversationalGenerator(
        chat_model=_FakeChatModel(_FakeStructuredModel(response={"response_text": "   "}))
        # type: ignore[arg-type]
    )
    with pytest.raises(ConversationalResponseError):
        await generate_conversational_response(empty_gen, "Hi")
