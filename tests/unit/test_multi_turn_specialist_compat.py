"""Regression tests for multi-turn specialist structured output and native tool-call prevention."""

from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import httpx
import pytest
from groq import BadRequestError
from langchain_groq import ChatGroq

from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    _validate_tool_arguments,
    extract_pending_refund_approval,
)
from support_agent_orchestrator.application.specialists import SpecialistExecutionError
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    SPECIALIST_REASONING_SYSTEM_PROMPT,
    LangChainSpecialistGenerator,
    _build_structured_specialist_model,
    _SpecialistDecisionWire,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.mcp import MCPToolClient
from support_agent_orchestrator.ports.routing import RoutingMessage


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

    def with_structured_output(self, *args: Any, **kwargs: Any) -> _StubStructuredRunnable:
        return self.runnable


class _RecordingMCPClient(MCPToolClient):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> object:
        self.calls.append((name, dict(arguments or {})))
        return SimpleNamespace(
            success=True,
            is_error=False,
            data={"id": "63c791a5-ffb1-400c-8cf4-18f45815872a", "status": "open"},
            error=None,
        )


def _ctx() -> TrustedUserContext:
    return TrustedUserContext(
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        id=UUID("ccccccc1-1111-1111-1111-111111111111"),
        role="customer",
        permissions=("ticket.read:own", "ticket.write:own", "refund.issue"),
        authorized_kb_tiers=("public",),
    )


async def test_single_and_multi_turn_triage_tool_selection_and_response() -> None:
    # Test 1: Single-turn create_ticket
    model1 = _StubChatModel(
        [
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="create_ticket",
                arguments_json=json.dumps(
                    {
                        "title": "API Gateway 502",
                        "description": "502 errors for 3 hours",
                        "category": "technical",
                        "priority": "high",
                    }
                ),
            )
        ]
    )
    gen1 = LangChainSpecialistGenerator(specialist="triage", chat_model=model1)  # type: ignore[arg-type]
    out1 = await gen1.generate(
        GenerationRequest(
            system_instruction="Triage",
            messages=(RoutingMessage(role="user", content="Escalate 502 errors"),),
        )
    )
    assert isinstance(out1, dict) and out1["tool_name"] == "create_ticket"

    # Test 2: Multi-turn get_ticket_details lookup
    model2 = _StubChatModel(
        [
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="get_ticket_details",
                arguments_json=json.dumps({"ticket_id": "63c791a5-ffb1-400c-8cf4-18f45815872a"}),
            )
        ]
    )
    gen2 = LangChainSpecialistGenerator(specialist="triage", chat_model=model2)  # type: ignore[arg-type]
    out2 = await gen2.generate(
        GenerationRequest(
            system_instruction="Triage",
            messages=(
                RoutingMessage(role="user", content="Escalate 502 errors"),
                RoutingMessage(
                    role="ai",
                    content="Created ticket 63c791a5-ffb1-400c-8cf4-18f45815872a.",
                ),
                RoutingMessage(
                    role="user",
                    content="Check status of ticket 63c791a5-ffb1-400c-8cf4-18f45815872a",
                ),
            ),
        )
    )
    assert out2 == {
        "tool_name": "get_ticket_details",
        "arguments": {"ticket_id": "63c791a5-ffb1-400c-8cf4-18f45815872a"},
    }

    # Test 3: Multi-turn tool result handling -> structured response
    mcp = _RecordingMCPClient()
    dispatcher = SpecialistTaskDispatcher(
        mcp_client=mcp,
        triage=gen2,
        knowledge=gen2,
        billing=gen2,
    )
    res = await dispatcher.execute_tool_decision(
        SpecialistTaskRequest(
            task_id="quick_triage_2_xyz",
            specialist="triage",
            objective="Check ticket",
            expected_outputs=("Ticket details",),
            user_context=_ctx(),
        ),
        out2["tool_name"],
        out2["arguments"],
    )
    assert res.status == "succeeded"
    assert len(mcp.calls) == 1 and mcp.calls[0][0] == "get_ticket_details"


def test_native_tool_call_prevention_and_multi_specialist_binding() -> None:
    # Test 4 & 6: Prompt forbids native tool calls; ChatGroq binds json_schema with no native tools
    assert "NO native/function-calling tools bound" in SPECIALIST_REASONING_SYSTEM_PROMPT
    assert "NEVER emit a native tool call" in SPECIALIST_REASONING_SYSTEM_PROMPT

    groq_model = ChatGroq(model="openai/gpt-oss-20b", api_key="test-key")  # type: ignore[arg-type]
    for specialist in ("triage", "billing", "knowledge"):
        gen = LangChainSpecialistGenerator(specialist=specialist, chat_model=groq_model)
        bound = _build_structured_specialist_model(gen._chat_model)
        kwargs = getattr(bound.first, "kwargs", {})
        assert "tools" not in kwargs
        assert kwargs.get("response_format", {}).get("type") == "json_schema"
        assert kwargs.get("response_format", {}).get("json_schema", {}).get("strict") is True


async def test_invalid_arguments_and_billing_hitl_and_http_400_no_retry() -> None:
    # Test 5: Invalid structured arguments rejected before MCP
    assert (
        _validate_tool_arguments("create_ticket", {"title": "x", "category": "InvalidCat"})
        is not None
    )

    # Test 7: Billing $120 refund still triggers HITL threshold
    pending = extract_pending_refund_approval(
        {
            "invoice_id": "d9698d30-800b-5c69-b821-1d4555ec8d54",
            "amount": "120.00",
            "reason": "duplicate",
            "idempotency_key": "k-12345678",
        }
    )
    assert pending is not None and float(pending.amount) == 120.0

    # Test 9: HTTP 400 BadRequestError (tool_use_failed) is NOT retried identically
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(400, request=req)
    bad_req = BadRequestError(
        "Tool choice is none, but model called a tool",
        response=resp,
        body={"error": {"code": "tool_use_failed"}},
    )
    model = _StubChatModel([bad_req])
    gen = LangChainSpecialistGenerator(specialist="triage", chat_model=model)  # type: ignore[arg-type]
    with pytest.raises(SpecialistExecutionError, match="BadRequestError"):
        await gen.generate(
            GenerationRequest(
                system_instruction="Triage",
                messages=(RoutingMessage(role="user", content="Check ticket"),),
            )
        )
    assert len(model.runnable.calls) == 1


async def test_groq_tool_use_failed_switches_to_function_calling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp = httpx.Response(400, request=req)
    tool_use_err = BadRequestError(
        "Tool choice is none, but model called a tool",
        response=resp,
        body={"error": {"code": "tool_use_failed"}},
    )
    methods_seen: list[str | None] = []
    json_schema_runnable = _StubStructuredRunnable([tool_use_err])
    fc_runnable = _StubStructuredRunnable(
        [
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="get_ticket_details",
                arguments_json='{"ticket_id": "63c791a5-ffb1-400c-8cf4-18f45815872a"}',
            )
        ]
    )

    def _fake_wso(self: ChatGroq, schema: Any, **kwargs: Any) -> Any:
        methods_seen.append(kwargs.get("method"))
        if kwargs.get("method") == "function_calling":
            return fc_runnable
        return json_schema_runnable

    monkeypatch.setattr(ChatGroq, "with_structured_output", _fake_wso)
    groq_model = ChatGroq(model="openai/gpt-oss-20b", api_key="test-key")  # type: ignore[arg-type]
    gen = LangChainSpecialistGenerator(specialist="triage", chat_model=groq_model)
    out = await gen.generate(
        GenerationRequest(
            system_instruction="Triage",
            messages=(RoutingMessage(role="user", content="Check ticket"),),
        )
    )
    assert out == {
        "tool_name": "get_ticket_details",
        "arguments": {"ticket_id": "63c791a5-ffb1-400c-8cf4-18f45815872a"},
    }
    assert methods_seen == ["json_schema", "function_calling"]
    assert len(json_schema_runnable.calls) == 1
    assert len(fc_runnable.calls) == 1
