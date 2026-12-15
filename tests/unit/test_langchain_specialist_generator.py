"""Deterministic unit tests for LangChainSpecialistGenerator and MCP tool security."""

import asyncio
import json
import logging
from typing import Any
from unittest.mock import MagicMock
from uuid import UUID

import pytest

from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
)
from support_agent_orchestrator.application.specialists import SpecialistExecutionError
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.planning import SpecialistName
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    LangChainSpecialistGenerator,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.routing import RoutingMessage

pytestmark = pytest.mark.asyncio
SECRET_JWT = "eyJ.secret.jwt.token.999"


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
        self.with_structured_output_calls: list[dict[str, Any]] = []

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FakeStructuredModel:
        self.with_structured_output_calls.append({"schema": schema, **kwargs})
        return self._structured_model


class _FakeMCPResult:
    def __init__(
        self,
        *,
        success: bool = True,
        data: Any = None,
        error: dict[str, Any] | None = None,
        is_error: bool = False,
    ) -> None:
        self.success = success
        self.data = data
        self.error = error
        self.is_error = is_error


class _FakeMCPClient:
    def __init__(self, result: _FakeMCPResult | None = None) -> None:
        self._result = result or _FakeMCPResult(success=True, data={"ticket_id": "TCK-1"})
        self.calls: list[tuple[str, dict[str, Any], TrustedUserContext]] = []

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> _FakeMCPResult:
        self.calls.append((tool_name, arguments, user_context))
        return self._result


_DEFAULT_UID = UUID("11111111-1111-1111-1111-111111111111")


def _sample_user_context(user_id: UUID = _DEFAULT_UID) -> TrustedUserContext:
    return TrustedUserContext(
        id=user_id,
        org_id=UUID("22222222-2222-2222-2222-222222222222"),
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org", "refund.issue"),
        authorized_kb_tiers=("public",),
    )


def _task_request(
    specialist: SpecialistName = "triage",
    objective: str = "Check ticket TCK-1",
    task_id: str = "t1",
    *,
    user_context: TrustedUserContext | None = None,
    use_default_context: bool = True,
) -> SpecialistTaskRequest:
    resolved = (
        _sample_user_context() if (user_context is None and use_default_context) else user_context
    )
    return SpecialistTaskRequest(
        task_id=task_id,
        specialist=specialist,
        objective=objective,
        expected_outputs=("Provide factual outcome",),
        user_context=resolved,
    )


async def test_protocol_and_model_reuse() -> None:
    """LangChainSpecialistGenerator conforms to AgentResponseGenerator and reuses model."""
    fake_structured = _FakeStructuredModel(
        response={
            "decision": "respond",
            "response_text": "Here is the information.",
            "rationale": "No tool needed.",
        }
    )
    fake_chat = _FakeChatModel(fake_structured)
    factory = MagicMock(spec=ChatModelFactory)
    factory.create_chat_model.return_value = fake_chat

    gen = LangChainSpecialistGenerator(specialist="triage", model_factory=factory)
    assert callable(gen.generate)
    factory.create_chat_model.assert_called_once()

    req = GenerationRequest(
        system_instruction="Sys",
        messages=(RoutingMessage(role="human", content="Hi"),),
    )
    out1 = await gen.generate(req)
    out2 = await gen.generate(req)
    assert out1 == "Here is the information."
    assert out2 == "Here is the information."
    factory.create_chat_model.assert_called_once()
    assert len(fake_structured.calls) == 2


async def test_triage_no_tool_and_allowed_tool_with_evidence() -> None:
    """Triage can respond without tools or propose an allowed tool that produces evidence."""
    no_tool_gen = LangChainSpecialistGenerator(
        specialist="triage",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(
                response={"decision": "respond", "response_text": "Ticket is already closed."}
            )
        ),  # type: ignore[arg-type]
    )
    dispatcher_no_tool = SpecialistTaskDispatcher(triage=no_tool_gen)
    res1 = await dispatcher_no_tool.execute(_task_request("triage"))
    assert res1.status == "succeeded"
    assert res1.summary == "Ticket is already closed."
    assert res1.evidence == ()

    tool_gen = LangChainSpecialistGenerator(
        specialist="triage",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(
                response={
                    "decision": "call_tool",
                    "tool_name": "get_ticket_details",
                    "arguments_json": json.dumps({"ticket_id": "TCK-101"}),
                    "rationale": "Need ticket details.",
                }
            )
        ),  # type: ignore[arg-type]
    )
    mcp = _FakeMCPClient(
        _FakeMCPResult(success=True, data={"ticket_id": "TCK-101", "status": "open"})
    )
    dispatcher_tool = SpecialistTaskDispatcher(triage=tool_gen, mcp_client=mcp)
    res2 = await dispatcher_tool.execute(_task_request("triage"))
    assert res2.status == "succeeded"
    assert len(res2.evidence) == 1
    assert res2.evidence[0].identifier == "TCK-101"
    assert len(mcp.calls) == 1
    assert mcp.calls[0][0] == "get_ticket_details"
    assert mcp.calls[0][1] == {"ticket_id": "TCK-101"}
    assert mcp.calls[0][2].id == UUID("11111111-1111-1111-1111-111111111111")


async def test_provider_and_invalid_output_errors_never_leak_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Provider failures and invalid structured output fail safely without leaking secrets."""
    err_gen = LangChainSpecialistGenerator(
        specialist="triage",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(exc=RuntimeError(f"Groq failed with {SECRET_JWT}"))
        ),  # type: ignore[arg-type]
    )
    with caplog.at_level(logging.WARNING), pytest.raises(SpecialistExecutionError) as exc_info:
        await err_gen.generate(
            GenerationRequest(
                system_instruction="Sys",
                messages=(RoutingMessage(role="human", content="Hi"),),
            )
        )
    assert SECRET_JWT not in str(exc_info.value)
    assert SECRET_JWT not in caplog.text

    bad_gen = LangChainSpecialistGenerator(
        specialist="triage",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(response={"decision": "call_tool", "tool_name": ""})
        ),  # type: ignore[arg-type]
    )
    with pytest.raises(SpecialistExecutionError):
        await bad_gen.generate(
            GenerationRequest(
                system_instruction="Sys",
                messages=(RoutingMessage(role="human", content="Hi"),),
            )
        )


@pytest.mark.parametrize(
    ("specialist", "tool_name", "args", "expected_code"),
    [
        ("triage", "issue_refund", {"invoice_id": "INV-1", "amount": "10.00"}, "FORBIDDEN"),
        ("billing", "get_ticket_details", {"ticket_id": "TCK-1"}, "FORBIDDEN"),
        ("knowledge", "search_tickets", {"query": "login"}, "FORBIDDEN"),
        ("triage", "drop_database", {}, "FORBIDDEN"),
        (
            "triage",
            "get_ticket_details",
            {"ticket_id": "TCK-1", "user_id": "u1"},
            "VALIDATION_ERROR",
        ),
        (
            "triage",
            "get_ticket_details",
            {"ticket_id": "TCK-1", "org_id": "o1"},
            "VALIDATION_ERROR",
        ),
        (
            "triage",
            "get_ticket_details",
            {"ticket_id": "TCK-1", "authorization": "x"},
            "VALIDATION_ERROR",
        ),
        (
            "triage",
            "get_ticket_details",
            {"ticket_id": "TCK-1", "session_token": "x"},
            "VALIDATION_ERROR",
        ),
        (
            "billing",
            "issue_refund",
            {"invoice_id": "INV-1", "amount": "10.00", "approval_token": "tok"},
            "VALIDATION_ERROR",
        ),
        ("triage", "get_ticket_details", {}, "VALIDATION_ERROR"),
        ("triage", "search_tickets", {"limit": "10"}, "VALIDATION_ERROR"),
        (
            "triage",
            "update_ticket_status",
            {"ticket_id": "TCK-1", "status": 123},
            "VALIDATION_ERROR",
        ),
    ],
)
async def test_tool_security_and_allowlists_enforced(
    specialist: SpecialistName,
    tool_name: str,
    args: dict[str, Any],
    expected_code: str,
) -> None:
    """Dispatcher rejects cross-specialist, unknown, forbidden-arg, and invalid-arg tool calls."""
    gen = LangChainSpecialistGenerator(
        specialist=specialist,
        chat_model=_FakeChatModel(
            _FakeStructuredModel(
                response={
                    "decision": "call_tool",
                    "tool_name": tool_name,
                    "arguments_json": json.dumps(args),
                }
            )
        ),  # type: ignore[arg-type]
    )
    mcp = _FakeMCPClient()
    dispatcher = SpecialistTaskDispatcher(default_generator=gen, mcp_client=mcp)
    res = await dispatcher.execute(_task_request(specialist))
    assert res.status == "failed"
    assert res.safe_error_code == expected_code
    assert mcp.calls == []


async def test_missing_auth_fails_closed() -> None:
    """Missing authentication token fails closed without calling MCP."""
    gen = LangChainSpecialistGenerator(
        specialist="triage",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(
                response={
                    "decision": "call_tool",
                    "tool_name": "get_ticket_details",
                    "arguments_json": json.dumps({"ticket_id": "TCK-1"}),
                }
            )
        ),  # type: ignore[arg-type]
    )
    mcp = _FakeMCPClient()
    dispatcher = SpecialistTaskDispatcher(triage=gen, mcp_client=mcp)
    res = await dispatcher.execute(_task_request("triage", use_default_context=False))
    assert res.status == "failed"
    assert res.safe_error_code == "UNAUTHORIZED"
    assert mcp.calls == []


async def test_refund_approval_gate_and_failed_mcp_no_fabricated_evidence() -> None:
    """Refunds > $100 require approval without MCP call; <= $100 executes."""
    over_gen = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(
                response={
                    "decision": "call_tool",
                    "tool_name": "issue_refund",
                    "arguments_json": json.dumps(
                        {
                            "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                            "amount": "150.00",
                            "reason": "dup",
                            "idempotency_key": "idem-key-0001",
                        }
                    ),
                }
            )
        ),  # type: ignore[arg-type]
    )
    mcp = _FakeMCPClient(
        _FakeMCPResult(
            success=True,
            data={"invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f", "amount": "50.00"},
        )
    )
    dispatcher = SpecialistTaskDispatcher(billing=over_gen, mcp_client=mcp)
    res_over = await dispatcher.execute(_task_request("billing"))
    assert res_over.status == "failed"
    assert res_over.safe_error_code == "REQUIRES_APPROVAL"
    assert mcp.calls == []

    under_gen = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(
                response={
                    "decision": "call_tool",
                    "tool_name": "issue_refund",
                    "arguments_json": json.dumps(
                        {
                            "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                            "amount": "50.00",
                            "reason": "dup",
                            "idempotency_key": "idem-key-0002",
                        }
                    ),
                }
            )
        ),  # type: ignore[arg-type]
    )
    dispatcher_ok = SpecialistTaskDispatcher(billing=under_gen, mcp_client=mcp)
    res_ok = await dispatcher_ok.execute(_task_request("billing"))
    assert res_ok.status == "succeeded"
    assert len(res_ok.evidence) == 1
    assert res_ok.evidence[0].source_type == "invoice"

    fail_mcp = _FakeMCPClient(
        _FakeMCPResult(success=False, error={"code": "NOT_FOUND", "message": "Invoice not found"})
    )
    dispatcher_fail = SpecialistTaskDispatcher(billing=under_gen, mcp_client=fail_mcp)
    res_fail = await dispatcher_fail.execute(_task_request("billing"))
    assert res_fail.status == "failed"
    assert res_fail.safe_error_code == "NOT_FOUND"
    assert res_fail.evidence == ()


async def test_concurrent_request_auth_isolation() -> None:
    """Concurrent requests keep their TrustedUserContext values isolated."""
    gen = LangChainSpecialistGenerator(
        specialist="triage",
        chat_model=_FakeChatModel(
            _FakeStructuredModel(
                response={
                    "decision": "call_tool",
                    "tool_name": "get_ticket_details",
                    "arguments_json": json.dumps({"ticket_id": "TCK-1"}),
                }
            )
        ),  # type: ignore[arg-type]
    )
    mcp = _FakeMCPClient()
    dispatcher = SpecialistTaskDispatcher(triage=gen, mcp_client=mcp)

    async def _run(uid: UUID) -> None:
        await asyncio.sleep(0.01)
        await dispatcher.execute(
            _task_request("triage", user_context=_sample_user_context(user_id=uid))
        )

    uid_a = UUID("aaaaaaa1-1111-1111-1111-111111111111")
    uid_b = UUID("bbbbbbb1-1111-1111-1111-111111111111")
    await asyncio.gather(_run(uid_a), _run(uid_b))
    users_seen = {call[2].id for call in mcp.calls}
    assert users_seen == {uid_a, uid_b}


async def test_specialist_generator_uses_default_structured_output() -> None:
    """LangChainSpecialistGenerator uses default with_structured_output without json_schema."""
    from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
        _SpecialistDecisionWire,
    )

    recorded: list[tuple[tuple[object, ...], dict[str, object]]] = []

    class _SpyChatModel:
        def with_structured_output(self, *args: object, **kwargs: object) -> object:
            recorded.append((args, kwargs))
            return object()

    LangChainSpecialistGenerator(specialist="triage", chat_model=_SpyChatModel())  # type: ignore[arg-type]
    assert len(recorded) == 1
    args, kwargs = recorded[0]
    assert args == (_SpecialistDecisionWire,)
    assert "method" not in kwargs
    assert "include_raw" not in kwargs
