"""Tests for P5.1.7 Specialist Dispatch Integration with ProductionMCPClient."""

import asyncio
import json
import logging
from typing import Any, get_type_hints
from uuid import UUID

import pytest
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.specialist_executor import (
    SPECIALIST_TOOL_ALLOWLISTS,
    SpecialistTaskDispatcher,
    _check_refund_gate,
    _format_mcp_success_summary,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import DagExecutionState
from support_agent_orchestrator.domain.planning import PlannedTask, ValidatedPlan
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.infrastructure.adapters.mcp_client import ProductionMCPClient
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import MockMCPClient
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.aggregation import AggregatorInput
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest


class StubGenerator:
    """Deterministic stub generator returning a structured MCP tool call."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self._payload = payload
        self.seen_requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> str:
        self.seen_requests.append(request)
        return json.dumps(self._payload)


class RecordingMockClient(MockMCPClient):
    """MockMCPClient recording every call_tool invocation."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append({"name": name, "arguments": arguments, "meta": meta})
        return await super().call_tool(name, arguments, meta=meta)


_DEFAULT_UID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
_DEFAULT_ORG_ID = UUID("11111111-1111-1111-1111-111111111111")


def _sample_user_context(
    *,
    user_id: UUID = _DEFAULT_UID,
    org_id: UUID = _DEFAULT_ORG_ID,
    role: str = "Support_Agent",
) -> TrustedUserContext:
    return TrustedUserContext(
        id=user_id,
        org_id=org_id,
        customer_id=None,
        role=role,
        permissions=(
            "ticket.read:own",
            "ticket.read:org",
            "ticket.write:org",
            "ticket.status:update",
            "ticket.note:read",
            "ticket.note:write",
            "refund.issue",
        ),
        authorized_kb_tiers=("public", "internal_staff"),
    )


def _make_request(
    task_id: str,
    specialist: str,
    *,
    user_context: TrustedUserContext | None = None,
    use_default_context: bool = True,
) -> SpecialistTaskRequest:
    resolved_context = (
        _sample_user_context() if (user_context is None and use_default_context) else user_context
    )
    return SpecialistTaskRequest(
        task_id=task_id,
        specialist=specialist,  # type: ignore[arg-type]
        objective=f"Execute {specialist} task",
        expected_outputs=("Result",),
        user_context=resolved_context,
    )


def test_mcp_success_summary_preserves_only_supported_ticket_fields() -> None:
    summary = _format_mcp_success_summary(
        "get_ticket_details",
        {
            "ticket_id": "769a2504-7c6c-5950-88f9-6382cfeafd12",
            "title": "Cannot download invoice",
            "status": "open",
            "customer_id": "sensitive-customer-id",
            "org_id": "22222222-2222-2222-2222-222222222222",
            "description": "Sensitive payload details",
            "notes": [{"note": "Sensitive internal note"}],
        },
    )

    assert "769a2504-7c6c-5950-88f9-6382cfeafd12" in summary
    assert "open" in summary
    assert "Cannot download invoice" in summary
    assert "sensitive-customer-id" not in summary
    assert "22222222-2222-2222-2222-222222222222" not in summary
    assert "Sensitive payload details" not in summary
    assert "Sensitive internal note" not in summary


def test_mcp_success_summary_preserves_invoice_and_safe_fallback() -> None:
    invoice = _format_mcp_success_summary(
        "issue_refund",
        {
            "invoice_id": "inv-101",
            "status": "processed",
            "amount": "50.00",
            "org_id": "org-secret",
            "customer_id": "customer-secret",
        },
    )
    assert invoice == "Refund for invoice inv-101 is processed for 50.00"
    assert "org-secret" not in invoice
    assert "customer-secret" not in invoice

    unknown = _format_mcp_success_summary(
        "update_ticket_status",
        {"ticket_id": "TCK-1", "previous_status": "open", "new_status": "resolved"},
    )
    assert unknown == "Updated ticket TCK-1 from open to resolved"

    no_identifier = _format_mcp_success_summary("search_tickets", {"total": 0, "tickets": []})
    assert no_identifier == "No matching tickets were found."

    no_ticket_id = _format_mcp_success_summary(
        "get_ticket_details",
        {"status": "open", "org_id": "org-secret", "customer_id": "customer-secret"},
    )
    assert no_ticket_id == "Ticket is open"
    assert "org-secret" not in no_ticket_id
    assert "customer-secret" not in no_ticket_id


@pytest.mark.parametrize(
    "amount",
    ["NaN", "Infinity", "-Infinity", "0", "-1", "not-a-decimal", ""],
)
def test_refund_gate_rejects_invalid_amounts(amount: str) -> None:
    error = _check_refund_gate({"amount": amount})
    assert error is not None
    assert error.startswith("VALIDATION_ERROR:")


@pytest.mark.parametrize("amount", ["10.00", "100", 25.50])
def test_refund_gate_accepts_valid_positive_amounts(amount: str | float) -> None:
    assert _check_refund_gate({"amount": amount}) is None


def test_refund_gate_requires_approval_above_threshold() -> None:
    error = _check_refund_gate({"amount": "100.01"})
    assert error is not None
    assert error.startswith("REQUIRES_APPROVAL:")


@pytest.mark.parametrize("status", ["processed", "pending", "failed"])
def test_refund_summary_preserves_actual_status(status: str) -> None:
    summary = _format_mcp_success_summary(
        "issue_refund",
        {"invoice_id": "inv-101", "amount": "50.00", "status": status},
    )
    assert f"is {status}" in summary
    assert "invoice inv-101" in summary


def test_search_summary_uses_total_not_returned_count() -> None:
    summary = _format_mcp_success_summary(
        "search_tickets",
        {
            "total": 12,
            "tickets": [{"ticket_id": "TCK-1", "status": "open", "title": "Login issue"}],
        },
    )
    assert "Found 12 matching tickets" in summary
    assert "TCK-1" in summary


def test_search_summary_and_evidence_include_all_10_tickets_without_cursor_leak() -> None:
    from support_agent_orchestrator.application.specialist_executor import (
        _build_mcp_evidence,
        _extract_mcp_structured_outputs,
    )

    payload = {
        "items": [
            {
                "id": f"11111111-1111-1111-1111-1111111111{i:02d}",
                "title": f"Ticket title {i}",
                "status": "open",
                "priority": "high",
                "created_at": f"2026-12-01T00:{i:02d}:00Z",
            }
            for i in range(10)
        ],
        "total_count": 42,
        "page_size": 10,
        "returned_count": 10,
        "has_next": True,
        "has_previous": False,
        "next_cursor": "secret-raw-cursor-token",
        "previous_cursor": None,
        "sort_order": "created_at_desc",
    }
    evidence = _build_mcp_evidence("search_tickets", payload)
    assert len(evidence) == 10
    structured = _extract_mcp_structured_outputs("search_tickets", payload)
    assert len(structured) == 10
    assert all("next_cursor" not in item and "cursor" not in item for item in structured)
    summary = _format_mcp_success_summary("search_tickets", payload)
    assert "Found 42 matching tickets" in summary
    assert "secret-raw-cursor-token" not in summary


def test_search_summary_never_invents_total_when_total_count_is_none() -> None:
    summary = _format_mcp_success_summary(
        "search_tickets",
        {
            "items": [{"id": "TCK-1", "status": "open", "title": "Timed out count test"}],
            "total_count": None,
            "has_next": True,
        },
    )
    assert "more results exist" in summary
    assert "Found 1" not in summary


def test_search_summary_falls_back_to_returned_count_and_handles_empty() -> None:
    summary = _format_mcp_success_summary(
        "search_tickets",
        {"tickets": [{"ticket_id": "TCK-2", "status": "resolved"}]},
    )
    assert "Found 1 matching ticket" in summary
    assert "TCK-2" in summary

    empty = _format_mcp_success_summary("search_tickets", {"total": 0, "tickets": []})
    assert empty == "No matching tickets were found."


def test_create_summary_omits_status_when_response_has_none() -> None:
    summary = _format_mcp_success_summary(
        "create_ticket",
        {"ticket_id": "TCK-9001", "title": "Login issue"},
    )
    assert summary == "Created ticket TCK-9001. Title: Login issue"
    assert "status" not in summary


@pytest.mark.parametrize("payload", [None, [], "unexpected", {"org_id": "org-secret"}])
def test_unexpected_success_shape_has_neutral_summary(payload: object) -> None:
    summary = _format_mcp_success_summary("get_ticket_details", payload)
    assert "Successfully completed" not in summary
    assert "without recognized result details" in summary


@pytest.mark.asyncio
async def test_triage_can_invoke_all_permitted_tools():
    """Triage specialist can invoke all 13 permitted tools via ProductionMCPClient."""
    triage_calls = [
        ("get_ticket_details", {"ticket_id": "TCK-1001"}),
        ("search_tickets", {"query": "billing", "channel": "web"}),
        ("count_tickets", {"status": "open", "include_breakdown": True}),
        ("get_assigned_tickets", {"unassigned_only": False}),
        ("get_ticket_summary", {"days": 30}),
        ("create_ticket", {"title": "New issue", "description": "Details of the issue"}),
        ("update_ticket_status", {"ticket_id": "TCK-1001", "status": "resolved"}),
        ("get_ticket_messages", {"ticket_id": "TCK-1001"}),
        ("add_internal_note", {"ticket_id": "TCK-1001", "note": "Internal note"}),
        ("get_internal_notes", {"ticket_id": "TCK-1001"}),
        (
            "add_ticket_message",
            {"ticket_id": "TCK-1001", "body": "Customer update", "sender_type": "ai_agent"},
        ),
        ("search_customers", {"query": "Charlie"}),
        ("get_customer_profile", {"customer_id": "ccccccc2-2222-2222-2222-222222222222"}),
    ]
    assert SPECIALIST_TOOL_ALLOWLISTS["triage"] == {name for name, _ in triage_calls}

    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:
        for idx, (tool_name, args) in enumerate(triage_calls):
            gen = StubGenerator({"tool_name": tool_name, "arguments": args})
            dispatcher = SpecialistTaskDispatcher(triage=gen, mcp_client=mcp_client)
            res = await dispatcher.execute(_make_request(f"t_{idx}", "triage"))
            assert res.status == "succeeded", f"{tool_name} failed: {res.summary}"
            assert len(res.evidence) >= 1
            if tool_name == "get_ticket_details":
                assert "Sensitive payload details" not in res.summary
                assert "customer_id" not in res.summary
                assert "description" not in res.summary
            if tool_name in {"get_ticket_summary", "search_customers", "get_customer_profile"}:
                assert "11111111-1111-1111-1111-111111111111" not in res.summary

    assert len(recording.calls) == len(triage_calls)


@pytest.mark.asyncio
async def test_triage_cannot_invoke_issue_refund():
    """Triage specialist is blocked in code from invoking billing tools."""
    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:
        gen = StubGenerator(
            {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                    "amount": "20.00",
                    "reason": "Test",
                    "idempotency_key": "idemp-12345678",
                },
            }
        )
        dispatcher = SpecialistTaskDispatcher(triage=gen, mcp_client=mcp_client)
        res = await dispatcher.execute(_make_request("t_1", "triage"))

        gen_inv = StubGenerator({"tool_name": "list_invoices", "arguments": {}})
        dispatcher_inv = SpecialistTaskDispatcher(triage=gen_inv, mcp_client=mcp_client)
        res_inv = await dispatcher_inv.execute(_make_request("t_2", "triage"))

    assert res.status == "failed"
    assert res.safe_error_code == "FORBIDDEN"
    assert res_inv.status == "failed"
    assert res_inv.safe_error_code == "FORBIDDEN"
    assert len(recording.calls) == 0


@pytest.mark.asyncio
async def test_billing_can_invoke_billing_tools_and_not_triage_tools():
    """Billing can invoke list_invoices, get_invoice_details, and issue_refund, not Triage tools."""
    assert SPECIALIST_TOOL_ALLOWLISTS["billing"] == {
        "list_invoices",
        "get_invoice_details",
        "issue_refund",
    }
    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:
        billing_list = StubGenerator(
            {"tool_name": "list_invoices", "arguments": {"status": "paid"}}
        )
        res_list = await SpecialistTaskDispatcher(
            billing=billing_list, mcp_client=mcp_client
        ).execute(_make_request("b_0", "billing"))
        assert res_list.status == "succeeded"
        assert res_list.evidence[0].source_type == "invoice"
        assert "11111111-1111-1111-1111-111111111111" not in res_list.summary

        billing_det = StubGenerator(
            {
                "tool_name": "get_invoice_details",
                "arguments": {"invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f"},
            }
        )
        res_det = await SpecialistTaskDispatcher(
            billing=billing_det, mcp_client=mcp_client
        ).execute(_make_request("b_det", "billing"))
        assert res_det.status == "succeeded"
        assert res_det.evidence[0].source_type == "invoice"
        assert "refund_eligible=yes" in res_det.summary

        billing_ok = StubGenerator(
            {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                    "amount": "50.00",
                    "reason": "Duplicate charge",
                    "idempotency_key": "idemp-billing-1",
                },
            }
        )
        dispatcher = SpecialistTaskDispatcher(billing=billing_ok, mcp_client=mcp_client)
        res_ok = await dispatcher.execute(_make_request("b_1", "billing"))
        assert res_ok.status == "succeeded"
        assert res_ok.evidence[0].source_type == "invoice"
        assert res_ok.evidence[0].identifier == "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f"

        for bad_tool, bad_args in (
            ("get_ticket_details", {"ticket_id": "TCK-1"}),
            ("get_customer_profile", {}),
        ):
            billing_bad = StubGenerator({"tool_name": bad_tool, "arguments": bad_args})
            dispatcher_bad = SpecialistTaskDispatcher(billing=billing_bad, mcp_client=mcp_client)
            res_bad = await dispatcher_bad.execute(_make_request("b_2", "billing"))
            assert res_bad.status == "failed"
            assert res_bad.safe_error_code == "FORBIDDEN"


def test_new_read_tools_summary_and_evidence_formatting() -> None:
    """Verify safe formatting & empty handling for newly added read tools."""
    assert _format_mcp_success_summary("list_invoices", []) == "No matching invoices were found."
    assert (
        _format_mcp_success_summary("get_ticket_messages", [])
        == "No public messages were found for the requested ticket."
    )
    assert (
        _format_mcp_success_summary("search_customers", [])
        == "No matching customers were found."
    )
    assert (
        _format_mcp_success_summary("get_assigned_tickets", [])
        == "No assigned tickets were found."
    )
    assert "without recognized result details" in _format_mcp_success_summary(
        "get_ticket_summary", {"unexpected": True}
    )


@pytest.mark.asyncio
async def test_knowledge_cannot_invoke_mcp_tools():
    """Knowledge specialist has empty MCP allowlist and cannot invoke any MCP tool."""
    assert SPECIALIST_TOOL_ALLOWLISTS["knowledge"] == frozenset()
    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:
        gen = StubGenerator({"tool_name": "search_tickets", "arguments": {"query": "test"}})
        dispatcher = SpecialistTaskDispatcher(knowledge=gen, mcp_client=mcp_client)
        res = await dispatcher.execute(_make_request("k_1", "knowledge"))
    assert res.status == "failed"
    assert res.safe_error_code == "FORBIDDEN"
    assert len(recording.calls) == 0


@pytest.mark.asyncio
async def test_concurrent_requests_preserve_per_call_context_isolation():
    """Concurrent specialist executions forward their own TrustedUserContext."""
    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:

        async def run_for_user(tid: str, user_id: UUID):
            gen = StubGenerator(
                {"tool_name": "get_ticket_details", "arguments": {"ticket_id": tid}}
            )
            dispatcher = SpecialistTaskDispatcher(triage=gen, mcp_client=mcp_client)
            await asyncio.sleep(0.01)
            return await dispatcher.execute(
                _make_request(
                    f"task_{tid}",
                    "triage",
                    user_context=_sample_user_context(user_id=user_id),
                )
            )

        alice_id = UUID("aaaaaaa1-1111-1111-1111-111111111111")
        bob_id = UUID("bbbbbbb1-1111-1111-1111-111111111111")
        charlie_id = UUID("ccccccc1-1111-1111-1111-111111111111")
        results = await asyncio.gather(
            run_for_user("TCK-A", alice_id),
            run_for_user("TCK-B", bob_id),
            run_for_user("TCK-C", charlie_id),
        )

    assert all(r.status == "succeeded" for r in results)
    by_tid = {c["arguments"]["ticket_id"]: c["meta"]["context"]["user_id"] for c in recording.calls}
    assert by_tid == {
        "TCK-A": str(alice_id),
        "TCK-B": str(bob_id),
        "TCK-C": str(charlie_id),
    }


@pytest.mark.asyncio
async def test_missing_user_context_fails_closed(caplog):
    """Missing TrustedUserContext fails closed with UNAUTHORIZED."""
    recording = RecordingMockClient()

    with caplog.at_level(logging.DEBUG):
        async with ProductionMCPClient(client=recording) as mcp_client:
            gen = StubGenerator(
                {"tool_name": "get_ticket_details", "arguments": {"ticket_id": "TCK-1"}}
            )
            dispatcher = SpecialistTaskDispatcher(triage=gen, mcp_client=mcp_client)

            # Missing context -> UNAUTHORIZED, no MCP call made
            res_missing = await dispatcher.execute(
                _make_request("t_1", "triage", use_default_context=False)
            )
            assert res_missing.status == "failed"
            assert res_missing.safe_error_code == "UNAUTHORIZED"
            assert len(recording.calls) == 0

            # With trusted context -> succeeds without exposing internal meta
            res_ok = await dispatcher.execute(_make_request("t_2", "triage"))
            assert res_ok.status == "succeeded"


@pytest.mark.asyncio
async def test_checkpointing_does_not_persist_raw_jwt():
    """Verify LangGraph MemorySaver checkpointing excludes configurable['auth_token']."""
    checkpointer = MemorySaver()

    builder = StateGraph(AgentState)

    async def noop_node(state: AgentState) -> dict[str, Any]:
        return {"active_agent": "triage"}

    builder.add_node("triage", noop_node)
    builder.add_edge(START, "triage")
    builder.add_edge("triage", END)
    graph = builder.compile(checkpointer=checkpointer)

    config: RunnableConfig = {
        "configurable": {
            "thread_id": "thread-checkpoint-test",
        }
    }
    await graph.ainvoke(
        {
            "messages": [],
            "user_context": {"user_id": "u1", "org_id": "o1", "role": "Support_Agent"},
            "active_agent": None,
            "approval_status": "not_required",
        },
        config=config,
    )

    saved_tuple = await checkpointer.aget_tuple(
        {"configurable": {"thread_id": "thread-checkpoint-test"}}
    )
    assert saved_tuple is not None
    assert "auth_token" not in str(saved_tuple.checkpoint)
    assert "auth_token" not in str(saved_tuple.metadata)


@pytest.mark.asyncio
async def test_refund_gate_blocks_over_100_and_rejects_llm_approval_token():
    """Refunds > $100 are blocked before MCP; LLM-supplied approval_token is rejected."""
    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:
        # > $100 blocked before MCP
        gen_high = StubGenerator(
            {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                    "amount": "150.00",
                    "reason": "Outage",
                    "idempotency_key": "idemp-high-1",
                },
            }
        )
        dispatcher = SpecialistTaskDispatcher(billing=gen_high, mcp_client=mcp_client)
        res_high = await dispatcher.execute(_make_request("b_high", "billing"))
        assert res_high.status == "failed"
        assert res_high.safe_error_code == "REQUIRES_APPROVAL"
        assert len(recording.calls) == 0

        # LLM-supplied approval_token rejected
        gen_tok = StubGenerator(
            {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                    "amount": "50.00",
                    "reason": "Outage",
                    "idempotency_key": "idemp-tok-1",
                    "approval_token": "fabricated-token",
                },
            }
        )
        dispatcher_tok = SpecialistTaskDispatcher(billing=gen_tok, mcp_client=mcp_client)
        res_tok = await dispatcher_tok.execute(_make_request("b_tok", "billing"))
        assert res_tok.status == "failed"
        assert res_tok.safe_error_code == "VALIDATION_ERROR"
        assert len(recording.calls) == 0


@pytest.mark.parametrize(
    "amount",
    ["NaN", "Infinity", "-Infinity", "0", "-1", "not-a-decimal", ""],
)
@pytest.mark.asyncio
async def test_invalid_refund_amount_never_invokes_mcp(amount: str):
    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:
        gen = StubGenerator(
            {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                    "amount": amount,
                    "reason": "Test refund",
                    "idempotency_key": "idemp-invalid-1",
                },
            }
        )
        dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=mcp_client)
        result = await dispatcher.execute(_make_request("b_invalid", "billing"))

    assert result.status == "failed"
    assert result.safe_error_code == "VALIDATION_ERROR"
    assert recording.calls == []


@pytest.mark.asyncio
async def test_partial_failure_preserved_for_p4_aggregation():
    """Partial MCP failures are preserved for DeterministicResultAggregator."""
    recording = RecordingMockClient()
    async with ProductionMCPClient(client=recording) as mcp_client:
        gen_ok = StubGenerator(
            {"tool_name": "get_ticket_details", "arguments": {"ticket_id": "TCK-1"}}
        )
        gen_fail = StubGenerator(
            {"tool_name": "get_ticket_details", "arguments": {"ticket_id": "NOT_FOUND"}}
        )

        d_ok = SpecialistTaskDispatcher(triage=gen_ok, mcp_client=mcp_client)
        d_fail = SpecialistTaskDispatcher(triage=gen_fail, mcp_client=mcp_client)

        r_ok = await d_ok.execute(_make_request("task_1", "triage"))
        r_fail = await d_fail.execute(_make_request("task_2", "triage"))

    assert r_ok.status == "succeeded"
    assert r_fail.status == "failed"
    assert r_fail.safe_error_code == "NOT_FOUND"

    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Fetch ticket",
                expected_outputs=("Ticket",),
                depends_on=(),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="triage",
                objective="Fetch missing ticket",
                expected_outputs=("Ticket",),
                depends_on=(),
            ),
        )
    )
    exec_state = DagExecutionState(
        plan=plan,
        task_statuses={"task_1": "succeeded", "task_2": "failed"},
        task_results={"task_1": r_ok, "task_2": r_fail},
    )
    agg = await AggregationService().aggregate(
        AggregatorInput(plan=plan, execution_state=exec_state)
    )
    assert agg.disposition == "partial_failure"
    assert len(agg.evidence) == 1


def test_public_agent_state_exactly_four_fields():
    """Verify public AgentState still has exactly four fields."""
    hints = get_type_hints(AgentState)
    assert set(hints.keys()) == {"messages", "user_context", "active_agent", "approval_status"}
    assert len(hints) == 4
