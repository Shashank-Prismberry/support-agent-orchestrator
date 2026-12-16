"""Unit tests for sequential MCP tool chaining in quick/context and deep DAG workflows."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import HumanMessage

from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    _extract_mcp_structured_outputs,
    _format_mcp_success_summary,
)
from support_agent_orchestrator.application.specialists import SpecialistNode
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
    EXECUTION_PLANNER_SYSTEM_PROMPT,
)
from support_agent_orchestrator.infrastructure.adapters.mcp_client import MCPToolResult
from support_agent_orchestrator.infrastructure.adapters.request_analyzer import (
    REQUEST_CLASSIFICATION_SYSTEM_PROMPT,
)
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    SPECIALIST_REASONING_SYSTEM_PROMPT,
)
from support_agent_orchestrator.ports.agents import GenerationRequest

ORG_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_ID = UUID("22222222-2222-2222-2222-222222222222")
CUSTOMER_ID = UUID("33333333-3333-3333-3333-333333333333")
LATEST_INV_ID = "bd13bdda-d875-48b9-b7f9-0fa8937436da"
OLDER_INV_ID = "161acfa9-3250-431c-af54-6c00dd5ee3ba"


def _customer_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=USER_ID,
        email="charlie@customer.com",
        full_name="Charlie Customer",
        org_id=ORG_ID,
        customer_id=CUSTOMER_ID,
        role="Customer",
        permissions=("ticket.read:own", "ticket.create"),
        authorized_kb_tiers=("public",),
    )


class _SequenceGenerator:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> object:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("Generator ran out of scripted responses")
        return self._responses.pop(0)


class _ChainingMCPClient:
    def __init__(self, handlers: dict[str, MCPToolResult]) -> None:
        self._handlers = handlers
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> MCPToolResult:
        del user_context, idempotency_key
        self.calls.append((name, dict(arguments or {})))
        return self._handlers[name]


@pytest.mark.asyncio
async def test_specialist_node_chains_list_invoices_then_get_invoice_details() -> None:
    mcp = _ChainingMCPClient(
        {
            "list_invoices": MCPToolResult(
                tool_name="list_invoices",
                success=True,
                data=[
                    {
                        "id": LATEST_INV_ID,
                        "product_name": "Enterprise Plan",
                        "status": "partially_refunded",
                        "amount": "300.00",
                        "currency": "USD",
                        "refunded_amount": "125.00",
                        "remaining_balance": "175.00",
                        "refund_eligible": True,
                        "created_at": "2026-12-16T10:00:00Z",
                    },
                    {
                        "id": OLDER_INV_ID,
                        "product_name": "Older Plan",
                        "status": "paid",
                        "amount": "100.00",
                        "currency": "USD",
                        "refunded_amount": "0.00",
                        "remaining_balance": "100.00",
                        "refund_eligible": True,
                        "created_at": "2026-12-01T10:00:00Z",
                    },
                ],
            ),
            "get_invoice_details": MCPToolResult(
                tool_name="get_invoice_details",
                success=True,
                data={
                    "id": LATEST_INV_ID,
                    "product_name": "Enterprise Plan",
                    "status": "partially_refunded",
                    "amount": "300.00",
                    "currency": "USD",
                    "refunded_amount": "125.00",
                    "remaining_balance": "175.00",
                    "refund_eligible": True,
                    "created_at": "2026-12-16T10:00:00Z",
                },
            ),
        }
    )
    gen = _SequenceGenerator(
        [
            {"tool_name": "list_invoices", "arguments": {"limit": 1}},
            {"tool_name": "get_invoice_details", "arguments": {"invoice_id": LATEST_INV_ID}},
            "Your latest invoice bd13bdda-d875-48b9-b7f9-0fa8937436da has $125.00 USD refunded out of $300.00 USD ($175.00 USD remaining).",
        ]
    )
    dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=mcp)  # type: ignore[arg-type]
    node = SpecialistNode("billing", gen, dispatcher, max_tool_steps=4)

    state = create_internal_graph_input(
        user_context=_customer_context(),
        messages=[HumanMessage(content="Check whether my refund has been credited in my latest invoice")],
    ).to_state()
    state["active_agent"] = "billing"

    update = await node(state)

    assert mcp.calls == [
        ("list_invoices", {"limit": 1}),
        ("get_invoice_details", {"invoice_id": LATEST_INV_ID}),
    ]
    assert len(gen.requests) == 3
    assert LATEST_INV_ID in gen.requests[1].messages[-1].content
    assert "125.00" in gen.requests[1].messages[-1].content

    reply = update["messages"][0].content
    assert "$125.00 USD refunded" in reply
    assert f"[invoice:{LATEST_INV_ID}]" in reply
    assert update["last_task_result"].status == "succeeded"


@pytest.mark.asyncio
async def test_specialist_node_chaining_halts_immediately_on_tool_failure() -> None:
    mcp = _ChainingMCPClient(
        {
            "list_invoices": MCPToolResult(
                tool_name="list_invoices",
                success=True,
                data=[{"id": LATEST_INV_ID, "status": "paid", "amount": "100.00"}],
            ),
            "get_invoice_details": MCPToolResult(
                tool_name="get_invoice_details",
                success=False,
                error={"code": "FORBIDDEN", "message": "Access denied"},
            ),
        }
    )
    gen = _SequenceGenerator(
        [
            {"tool_name": "list_invoices", "arguments": {}},
            {"tool_name": "get_invoice_details", "arguments": {"invoice_id": LATEST_INV_ID}},
            "Should never reach step 3",
        ]
    )
    dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=mcp)  # type: ignore[arg-type]
    node = SpecialistNode("billing", gen, dispatcher, max_tool_steps=4)

    state = create_internal_graph_input(
        user_context=_customer_context(),
        messages=[HumanMessage(content="Show latest invoice details")],
    ).to_state()
    state["active_agent"] = "billing"

    update = await node(state)

    assert len(gen.requests) == 2
    assert update["last_task_result"].status == "failed"
    assert update["last_task_result"].safe_error_code == "FORBIDDEN"
    assert "permission" in update["messages"][0].content.lower()


@pytest.mark.asyncio
async def test_specialist_node_chaining_respects_max_tool_steps_cap() -> None:
    mcp = _ChainingMCPClient(
        {
            "list_invoices": MCPToolResult(
                tool_name="list_invoices",
                success=True,
                data=[
                    {
                        "id": LATEST_INV_ID,
                        "status": "partially_refunded",
                        "amount": "300.00",
                        "currency": "USD",
                        "refunded_amount": "125.00",
                        "remaining_balance": "175.00",
                    }
                ],
            ),
            "get_invoice_details": MCPToolResult(
                tool_name="get_invoice_details",
                success=True,
                data={
                    "id": LATEST_INV_ID,
                    "status": "partially_refunded",
                    "amount": "300.00",
                    "currency": "USD",
                    "refunded_amount": "125.00",
                    "remaining_balance": "175.00",
                    "refund_eligible": True,
                },
            ),
        }
    )
    gen = _SequenceGenerator(
        [
            {"tool_name": "list_invoices", "arguments": {}},
            {"tool_name": "get_invoice_details", "arguments": {"invoice_id": LATEST_INV_ID}},
        ]
    )
    dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=mcp)  # type: ignore[arg-type]
    node = SpecialistNode("billing", gen, dispatcher, max_tool_steps=2)

    state = create_internal_graph_input(
        user_context=_customer_context(),
        messages=[HumanMessage(content="Show latest invoice details")],
    ).to_state()
    state["active_agent"] = "billing"

    update = await node(state)

    assert len(mcp.calls) == 2
    reply = update["messages"][0].content
    assert "refunded 125.00 USD" in reply
    assert f"Verified references: [invoice:{LATEST_INV_ID}]" in reply


def test_list_invoices_extracts_chaining_fields_and_formats_refunded_amount() -> None:
    row = {
        "id": LATEST_INV_ID,
        "ticket_id": "769a2504-7c6c-5950-88f9-6382cfeafd12",
        "product_name": "Enterprise Plan",
        "status": "partially_refunded",
        "amount": "300.00",
        "currency": "USD",
        "refunded_amount": "125.00",
        "remaining_balance": "175.00",
        "refund_eligible": True,
        "created_at": "2026-12-16T10:00:00Z",
    }
    structured = _extract_mcp_structured_outputs("list_invoices", [row])
    assert structured == (row,)

    summary = _format_mcp_success_summary("list_invoices", [row])
    assert "newest first" in summary
    assert "refunded 125.00 USD" in summary
    assert "created_at 2026-12-16T10:00:00Z" in summary


def test_chaining_guidance_present_in_prompts() -> None:
    assert "CHAINING dependent MCP tools" in REQUEST_CLASSIFICATION_SYSTEM_PROMPT
    assert "list_invoices -> get_invoice_details -> issue_refund" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert "newest-first" in SPECIALIST_REASONING_SYSTEM_PROMPT
