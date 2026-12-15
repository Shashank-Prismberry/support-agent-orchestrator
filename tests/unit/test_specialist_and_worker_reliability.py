"""Regression tests for SpecialistGenerator structured output & worker terminal failure."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.exceptions import OutputParserException
from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from support_agent_orchestrator.application.session_orchestration import (
    DuplicateExecutionNotReplayableError,
)
from support_agent_orchestrator.application.specialists import SpecialistExecutionError
from support_agent_orchestrator.application.worker import RedisChatJobProcessor
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.redis_jobs import RedisChatEvent, RedisJobPayload
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    LangChainSpecialistGenerator,
    _SpecialistDecisionWire,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.redis import RedisStreamTransport
from support_agent_orchestrator.ports.routing import RoutingMessage


def _generation_request(prompt: str = "Refund invoice INV-1 for $150.00") -> GenerationRequest:
    return GenerationRequest(
        system_instruction="Handle billing request.",
        messages=(RoutingMessage(role="user", content=prompt),),
    )


class _StubStructuredRunnable:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any]) -> Any:
        self.calls.append(list(messages))
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class _StubChatModel:
    def __init__(self, outcomes: list[Any]) -> None:
        self.runnable = _StubStructuredRunnable(outcomes)
        self.calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def with_structured_output(self, *args: Any, **kwargs: Any) -> _StubStructuredRunnable:
        self.calls.append((args, kwargs))
        return self.runnable


async def test_specialist_generator_valid_respond_and_issue_refund_routing() -> None:
    model_resp = _StubChatModel(
        [
            _SpecialistDecisionWire(
                decision="respond",
                response_text="Your ticket is open.",
                rationale="Answered directly.",
            )
        ]
    )
    gen_resp = LangChainSpecialistGenerator(specialist="triage", chat_model=model_resp)  # type: ignore[arg-type]
    out_resp = await gen_resp.generate(_generation_request("What is my ticket status?"))
    assert out_resp == "Your ticket is open."

    model_refund = _StubChatModel(
        [
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="issue_refund",
                arguments_json=json.dumps(
                    {
                        "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                        "amount": 150.0,
                        "reason": "Duplicate charge",
                    }
                ),
                rationale="Proposing refund tool call.",
            )
        ]
    )
    gen_refund = LangChainSpecialistGenerator(specialist="billing", chat_model=model_refund)  # type: ignore[arg-type]
    out_refund = await gen_refund.generate(_generation_request())
    assert out_refund == {
        "tool_name": "issue_refund",
        "arguments": {
            "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
            "amount": 150.0,
            "reason": "Duplicate charge",
        },
    }


async def test_specialist_generator_bounded_retry_recovers_from_output_parser_exception() -> None:
    model = _StubChatModel(
        [
            OutputParserException("Malformed tool call"),
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="issue_refund",
                arguments_json=(
                    '{"invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f", '
                    '"amount": 120.0, "reason": "billing"}'
                ),
            ),
        ]
    )
    gen = LangChainSpecialistGenerator(specialist="billing", chat_model=model)  # type: ignore[arg-type]
    res = await gen.generate(_generation_request())
    assert isinstance(res, dict) and res["tool_name"] == "issue_refund"
    assert len(model.runnable.calls) == 2
    assert isinstance(model.runnable.calls[1][-1], HumanMessage)
    assert "_SpecialistDecisionWire" in model.runnable.calls[1][-1].content


async def test_specialist_generator_retries_schema_validation_and_exhausts_bounded() -> None:
    # ValidationError / invalid JSON on attempt 1, then valid on attempt 2
    model_ok = _StubChatModel(
        [
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="issue_refund",
                arguments_json="{not-valid-json",
            ),
            _SpecialistDecisionWire(
                decision="respond",
                response_text="Clarified refund details.",
            ),
        ]
    )
    gen_ok = LangChainSpecialistGenerator(specialist="billing", chat_model=model_ok)  # type: ignore[arg-type]
    assert await gen_ok.generate(_generation_request()) == "Clarified refund details."
    assert len(model_ok.runnable.calls) == 2

    # Exhausts after 2 attempts (max_parse_retries=1)
    model_fail = _StubChatModel(
        [
            OutputParserException("bad 1"),
            OutputParserException("bad 2"),
            _SpecialistDecisionWire(decision="respond", response_text="Should never be reached"),
        ]
    )
    gen_fail = LangChainSpecialistGenerator(specialist="billing", chat_model=model_fail)  # type: ignore[arg-type]
    with pytest.raises(SpecialistExecutionError):
        await gen_fail.generate(_generation_request())
    assert len(model_fail.runnable.calls) == 2


async def test_specialist_generator_does_not_retry_non_parse_provider_errors() -> None:
    model = _StubChatModel(
        [
            ConnectionError("Network down"),
            _SpecialistDecisionWire(decision="respond", response_text="Should not retry"),
        ]
    )
    gen = LangChainSpecialistGenerator(specialist="billing", chat_model=model)  # type: ignore[arg-type]
    with pytest.raises(SpecialistExecutionError, match="ConnectionError"):
        await gen.generate(_generation_request())
    assert len(model.runnable.calls) == 1


def test_specialist_generator_uses_strict_json_schema_for_groq_oss_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    recorded: list[dict[str, Any]] = []
    orig = ChatGroq.with_structured_output

    def _spy(self: ChatGroq, schema: Any, **kwargs: Any) -> Any:
        recorded.append({"model_name": self.model_name, "kwargs": kwargs})
        return orig(self, schema, **kwargs)

    monkeypatch.setattr(ChatGroq, "with_structured_output", _spy)

    oss_model = ChatGroq(model="openai/gpt-oss-20b", api_key="test-key")  # type: ignore[arg-type]
    LangChainSpecialistGenerator(specialist="billing", chat_model=oss_model)
    assert recorded[-1]["kwargs"] == {"method": "json_schema", "strict": True}

    llama_model = ChatGroq(model="llama-3.3-70b-versatile", api_key="test-key")  # type: ignore[arg-type]
    LangChainSpecialistGenerator(specialist="billing", chat_model=llama_model)
    assert recorded[-1]["kwargs"] == {}


class _FakeRedisTransport(RedisStreamTransport):
    def __init__(self) -> None:
        self.events: dict[str, list[RedisChatEvent]] = {}
        self.terminal_results: dict[str, str] = {}
        self.acked: list[tuple[str, str, str]] = []
        self.dlq: list[tuple[str, dict[str, Any]]] = []
        self.delivery_counts: dict[str, int] = {}
        self.locks: set[str] = set()
        self.kv: dict[str, str] = {}

    async def ensure_consumer_group(self, stream_key: str, group_name: str) -> None:
        return None

    async def read_group(
        self, stream_key: str, group_name: str, consumer_name: str, *, count: int, block_ms: int
    ) -> list[tuple[str, dict[str, Any]]]:
        return []

    async def autoclaim(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        min_idle_ms: int,
        start_id: str = "0-0",
        count: int = 10,
    ) -> list[tuple[str, dict[str, Any]]]:
        return []

    async def get_delivery_count(self, stream_key: str, group_name: str, entry_id: str) -> int:
        return self.delivery_counts.get(entry_id, 1)

    async def ack_message(self, stream_key: str, group_name: str, entry_id: str) -> None:
        self.acked.append((stream_key, group_name, entry_id))

    async def add_to_dlq(self, dlq_stream_key: str, payload: dict[str, Any]) -> str:
        self.dlq.append((dlq_stream_key, payload))
        return "dlq-1"

    async def acquire_job_lock(self, job_id: str, owner_token: str, ttl_seconds: int) -> bool:
        if job_id in self.locks:
            return False
        self.locks.add(job_id)
        return True

    async def renew_job_lock(self, job_id: str, owner_token: str, ttl_seconds: int) -> bool:
        return job_id in self.locks

    async def release_job_lock(self, job_id: str, owner_token: str) -> None:
        self.locks.discard(job_id)

    async def get_history_length(self, job_id: str) -> int:
        return len(self.events.get(job_id, []))

    async def has_terminal_result(self, job_id: str) -> bool:
        return job_id in self.terminal_results

    async def emit_atomic_event(
        self, job_id: str, event: RedisChatEvent, *, ttl_seconds: int
    ) -> None:
        self.events.setdefault(job_id, []).append(event)
        if event.is_terminal:
            self.terminal_results[job_id] = event.to_json()

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        if key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def renew_key_lock(self, key: str, owner_token: str, ttl_seconds: int) -> bool:
        return True

    async def get_key(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set_key(self, key: str, value: str, *, ttl_seconds: int) -> None:
        self.kv[key] = value

    async def delete_key(self, key: str) -> None:
        self.kv.pop(key, None)


def _sample_job_fields(mode: str = "copilot") -> tuple[str, dict[str, str]]:
    job_id = str(uuid4())
    thread_id = str(uuid4())
    payload = RedisJobPayload(
        job_id=UUID(job_id),
        thread_id=UUID(thread_id),
        mode=mode,  # type: ignore[arg-type]
        message="Call issue_refund for invoice inv-1",
        created_at="2026-12-14T00:00:00Z",
        context=TrustedUserContext(
            org_id=UUID("11111111-1111-1111-1111-111111111111"),
            id=UUID("bbbbbbb1-1111-1111-1111-111111111111"),
            role="support_agent" if mode == "copilot" else "customer",
            permissions=("refund.issue", "ticket.read:org"),
            authorized_kb_tiers=("public", "internal_staff"),
        ),
    )
    return job_id, {"payload": payload.model_dump_json()}


class _StubSessionOrchestrator:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls = 0

    async def handle_turn(self, **kwargs: Any) -> Any:
        self.calls += 1
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


async def test_worker_permanent_specialist_error_emits_terminal_error_and_acks() -> None:
    transport = _FakeRedisTransport()
    orch = _StubSessionOrchestrator([SpecialistExecutionError("OutputParserException")])
    processor = RedisChatJobProcessor(transport=transport, session_orchestrator=orch)  # type: ignore[arg-type]
    job_id, fields = _sample_job_fields("copilot")

    outcome = await processor.process_entry("1-0", fields)
    assert outcome == "failed"
    assert len(transport.acked) == 1
    assert await transport.has_terminal_result(job_id) is True
    events = transport.events[job_id]
    assert [e.type for e in events] == ["status", "error"]
    assert events[-1].data["code"] == "INTERNAL_ERROR"


async def test_worker_redelivery_of_terminal_failed_execution_recovers_and_acks_once() -> None:
    transport = _FakeRedisTransport()
    orch = _StubSessionOrchestrator(
        [
            # Simulates crash after mark_failed() in DB before emit("error")
            DuplicateExecutionNotReplayableError(
                "Duplicate request cannot replay execution in status 'failed'",
                execution_id=uuid4(),
                execution_status="failed",
            )
        ]
    )
    processor = RedisChatJobProcessor(transport=transport, session_orchestrator=orch)  # type: ignore[arg-type]
    job_id, fields = _sample_job_fields("customer")

    outcome1 = await processor.process_entry("2-0", fields)
    assert outcome1 == "failed"
    assert len(transport.acked) == 1
    assert [e.type for e in transport.events[job_id]] == ["status", "error"]

    # Second redelivery (crash between emit("error") and ack): must ack w/o duplicate event
    outcome2 = await processor.process_entry("2-0", fields)
    assert outcome2 == "already_completed"
    assert orch.calls == 1
    assert len(transport.acked) == 2
    assert [e.type for e in transport.events[job_id]] == ["status", "error"]


async def test_worker_non_terminal_duplicate_error_is_not_blindly_acked() -> None:
    transport = _FakeRedisTransport()
    orch = _StubSessionOrchestrator(
        [
            DuplicateExecutionNotReplayableError(
                "Unknown status",
                execution_id=uuid4(),
                execution_status=None,
            )
        ]
    )
    processor = RedisChatJobProcessor(transport=transport, session_orchestrator=orch)  # type: ignore[arg-type]
    job_id, fields = _sample_job_fields("customer")

    with pytest.raises(DuplicateExecutionNotReplayableError):
        await processor.process_entry("3-0", fields)
    assert transport.acked == []
    assert await transport.has_terminal_result(job_id) is False


async def test_worker_transient_failure_remains_retryable_until_dlq() -> None:
    transport = _FakeRedisTransport()
    orch = _StubSessionOrchestrator([TimeoutError("Transient timeout")])
    processor = RedisChatJobProcessor(
        transport=transport,
        session_orchestrator=orch,  # type: ignore[arg-type]
        max_delivery_attempts=2,
    )
    job_id, fields = _sample_job_fields("customer")

    transport.delivery_counts["4-0"] = 1
    with pytest.raises(TimeoutError):
        await processor.process_entry("4-0", fields)
    assert transport.acked == []
    assert await transport.has_terminal_result(job_id) is False

    # Retry exhaustion -> DLQ + terminal error + ack
    transport.delivery_counts["4-0"] = 3
    outcome = await processor.process_entry("4-0", fields)
    assert outcome == "dlq"
    assert len(transport.dlq) == 1
    assert len(transport.acked) == 1
    assert await transport.has_terminal_result(job_id) is True
    assert transport.events[job_id][-1].type == "error"
