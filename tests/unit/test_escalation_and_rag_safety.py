"""Regression tests for customer create_ticket escalation and RAG-disabled knowledge safety."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from uuid import UUID

from langchain_core.messages import HumanMessage

from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    _validate_tool_arguments,
    execution_idempotency_scope,
)
from support_agent_orchestrator.application.specialists import SpecialistNode
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    SPECIALIST_REASONING_SYSTEM_PROMPT,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.mcp import MCPToolClient


class _RecordingMCPClient(MCPToolClient):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], TrustedUserContext, str | None]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> object:
        self.calls.append((name, dict(arguments or {}), user_context, idempotency_key))
        return SimpleNamespace(
            success=True,
            is_error=False,
            data={"id": "12345678-1234-5678-1234-567812345678", "status": "open"},
            error=None,
        )


class _CapturingGenerator:
    def __init__(self, response: object) -> None:
        self._response = response
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> object:
        self.requests.append(request)
        return self._response


def _customer_context() -> TrustedUserContext:
    return TrustedUserContext(
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        id=UUID("ccccccc1-1111-1111-1111-111111111111"),
        role="customer",
        permissions=("ticket.read:own", "ticket.write:own", "kb.read:public"),
        authorized_kb_tiers=("public",),
    )


def test_triage_prompt_specifies_canonical_create_ticket_enums_and_dedup() -> None:
    assert '["billing", "technical", "account", "general", "product", "security"]' in (
        SPECIALIST_REASONING_SYSTEM_PROMPT
    )
    assert '["low", "medium", "high", "urgent"]' in SPECIALIST_REASONING_SYSTEM_PROMPT
    assert "no ticket for this issue already exists" in SPECIALIST_REASONING_SYSTEM_PROMPT


async def test_create_ticket_valid_arguments_and_idempotency_reach_mcp() -> None:
    mcp = _RecordingMCPClient()
    dispatcher = SpecialistTaskDispatcher(
        mcp_client=mcp,
        triage=_CapturingGenerator("ok"),
        knowledge=_CapturingGenerator("ok"),
        billing=_CapturingGenerator("ok"),
    )
    ctx = _customer_context()
    req = SpecialistTaskRequest(
        task_id="quick_triage_1_abc",
        specialist="triage",
        objective="Escalate 502 error",
        expected_outputs=("Ticket ID",),
        user_context=ctx,
    )
    args = {
        "title": "Production API Gateway 502 errors",
        "description": "API gateway returning 502 errors for 3 hours.",
        "category": "technical",
        "priority": "high",
        "channel": "chat",
    }
    with execution_idempotency_scope("job-escalate-1"):
        res1 = await dispatcher.execute_tool_decision(req, "create_ticket", args)
        res2 = await dispatcher.execute_tool_decision(req, "create_ticket", args)

    assert res1.status == "succeeded", res1.summary
    assert res2.status == "succeeded"
    assert len(mcp.calls) == 2
    assert mcp.calls[0][0] == "create_ticket"
    assert mcp.calls[0][2] == ctx
    assert mcp.calls[0][3] is not None and mcp.calls[0][3] == mcp.calls[1][3]


async def test_create_ticket_invalid_category_or_forbidden_identity_rejected() -> None:
    err_cat = _validate_tool_arguments(
        "create_ticket",
        {
            "title": "API Gateway 502",
            "description": "Returning 502 errors for 3 hours.",
            "category": "API Gateway",
            "priority": "high",
        },
    )
    assert err_cat is not None and "category" in err_cat

    err_org = _validate_tool_arguments(
        "create_ticket",
        {
            "title": "API Gateway 502",
            "description": "Returning 502 errors for 3 hours.",
            "category": "technical",
            "org_id": "22222222-2222-2222-2222-222222222222",
        },
    )
    assert err_org is not None and "Forbidden" in err_org

    mcp = _RecordingMCPClient()
    dispatcher = SpecialistTaskDispatcher(
        mcp_client=mcp,
        triage=_CapturingGenerator("ok"),
        knowledge=_CapturingGenerator("ok"),
        billing=_CapturingGenerator("ok"),
    )
    req = SpecialistTaskRequest(
        task_id="quick_triage_1_bad",
        specialist="triage",
        objective="Escalate",
        expected_outputs=("Ticket ID",),
        user_context=_customer_context(),
    )
    res = await dispatcher.execute_tool_decision(
        req,
        "create_ticket",
        {"title": "Bad", "description": "Valid description", "category": "API Gateway"},
    )
    assert res.status == "failed"
    assert res.safe_error_code == "VALIDATION_ERROR"
    assert mcp.calls == []


async def test_rag_unavailable_injects_non_fabrication_notice_in_quick_and_deep() -> None:
    gen = _CapturingGenerator(
        "The knowledge base is currently unavailable to verify company policies."
    )
    node = SpecialistNode("knowledge", gen, knowledge_service=None)
    state: AgentState = {
        "active_agent": "knowledge",
        "user_context": _customer_context(),
        "messages": [HumanMessage(content="What are your enterprise SLA guarantees?")],
        "conversation_channel": "customer",
    }
    out = await node(state)
    assert "unavailable" in out["messages"][0].content.lower()
    assert len(gen.requests) == 1
    assert "KNOWLEDGE RETRIEVAL UNAVAILABLE" in gen.requests[0].system_instruction

    # Deep mode dispatcher with knowledge_service=None
    deep_gen = _CapturingGenerator(
        "The knowledge base is currently unavailable to verify company policies."
    )
    dispatcher = SpecialistTaskDispatcher(
        mcp_client=_RecordingMCPClient(),
        triage=_CapturingGenerator("ok"),
        knowledge=deep_gen,
        billing=_CapturingGenerator("ok"),
        knowledge_service=None,
    )
    deep_res = await dispatcher.execute(
        SpecialistTaskRequest(
            task_id="deep_kb_1",
            specialist="knowledge",
            objective="What are your SLA uptime guarantees?",
            expected_outputs=("Grounded policy summary",),
            user_context=_customer_context(),
        )
    )
    assert deep_res.status == "succeeded"
    assert "KNOWLEDGE RETRIEVAL UNAVAILABLE" in deep_gen.requests[0].messages[0].content
