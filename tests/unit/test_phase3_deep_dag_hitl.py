"""Focused tests for Phase 3: Deep DAG HITL Interruption, Checkpointing, and Resumption."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    execution_idempotency_scope,
    request_approval_token,
)
from support_agent_orchestrator.application.specialists import (
    SpecialistExecutionError,
    SpecialistNode,
    format_safe_error_message,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    InvalidTaskTransitionError,
    PendingApprovalOperation,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import (
    PlannedTask,
    PlanProposal,
    ValidatedPlan,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter


def _trusted_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=uuid4(),
        org_id=uuid4(),
        role="customer",
        permissions=("billing:read", "billing:refund", "tickets:write"),
        authorized_kb_tiers=("public",),
    )


@dataclass
class _FakeMcpResult:
    success: bool = True
    is_error: bool = False
    data: Any = None
    error: dict[str, Any] | None = None


class _DeepHitlMcpClient:
    """Fake MCP client recording calls, idempotency keys, and simulating idempotent replay."""

    def __init__(
        self,
        *,
        invoice_id: str,
        refund_error: dict[str, Any] | None = None,
    ) -> None:
        self.invoice_id = invoice_id
        self.refund_error = refund_error
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []
        self._completed_refunds: dict[str, dict[str, Any]] = {}

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> _FakeMcpResult:
        self.calls.append((tool_name, dict(arguments), idempotency_key))
        if tool_name == "list_invoices":
            return _FakeMcpResult(
                data=[{"id": self.invoice_id, "status": "paid", "amount": "150.00"}]
            )
        if tool_name == "get_invoice_details":
            return _FakeMcpResult(
                data={
                    "id": self.invoice_id,
                    "status": "paid",
                    "amount": "150.00",
                    "remaining_balance": "150.00",
                    "refund_eligible": True,
                }
            )
        if tool_name == "issue_refund":
            if self.refund_error is not None:
                return _FakeMcpResult(success=False, is_error=True, error=self.refund_error)
            key = idempotency_key or str(arguments.get("idempotency_key") or "")
            if key in self._completed_refunds:
                return _FakeMcpResult(data=self._completed_refunds[key])
            payload = {
                "invoice_id": self.invoice_id,
                "status": "refunded",
                "amount": "150.00",
                "remaining_balance": "0.00",
            }
            self._completed_refunds[key] = payload
            return _FakeMcpResult(data=payload)
        if tool_name == "add_internal_note":
            return _FakeMcpResult(data={"id": str(uuid4()), "status": "ok"})
        return _FakeMcpResult(data={"status": "ok"})


class _DeepAnalyzer(RequestAnalyzer):
    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        return RequestAnalysis(
            mode="deep",
            intent="billing",
            requested_outcomes=("check invoices", "issue refund", "log follow-up"),
        )


class _FixedPlanner(Planner):
    def __init__(self, proposal: PlanProposal) -> None:
        self._proposal = proposal

    async def plan(self, request: PlanningInput) -> PlanProposal:
        return self._proposal


class _UnusedRouter(SupervisorRouter):
    async def route(self, routing_input: Any) -> object:
        return {"active_agent": "billing"}


class _ScriptedGenerator(AgentResponseGenerator):
    def __init__(self, responses: dict[str, str], *, delay: float = 0.0) -> None:
        self._responses = responses
        self._delay = delay
        self.invocations: list[str] = []

    async def generate(self, request: GenerationRequest) -> object:
        if self._delay > 0:
            await asyncio.sleep(self._delay)
        prompt = request.messages[-1].content
        for task_id, output in self._responses.items():
            if f"Task ID: {task_id}\n" in prompt:
                self.invocations.append(task_id)
                return output
        return "Completed."


def _build_deep_graph(
    *,
    proposal: PlanProposal,
    mcp_client: _DeepHitlMcpClient,
    generator: AgentResponseGenerator,
    checkpointer: MemorySaver,
) -> Any:
    dispatcher = SpecialistTaskDispatcher(
        billing=generator,
        triage=generator,
        knowledge=generator,
        mcp_client=mcp_client,
    )
    specialists = {
        "triage": SpecialistNode("triage", generator, task_executor=dispatcher),
        "knowledge": SpecialistNode("knowledge", generator, task_executor=dispatcher),
        "billing": SpecialistNode("billing", generator, task_executor=dispatcher),
    }
    return build_orchestration_graph(
        _UnusedRouter(),
        analyzer=_DeepAnalyzer(),
        planning_service=PlanningService(_FixedPlanner(proposal)),
        conversational_generator=generator,
        specialists=specialists,
        dag_scheduler=DagScheduler(dispatcher),
        checkpointer=checkpointer,
    )


# ---------------------------------------------------------------------------
# A. Domain state & transition invariants
# ---------------------------------------------------------------------------


class TestPendingApprovalDomainState:
    def test_waiting_for_approval_transitions_and_pending_metadata_invariants(self) -> None:
        t1 = PlannedTask(
            task_id="refund_inv",
            specialist="billing",
            objective="Refund",
            expected_outputs=("refund",),
        )
        plan = ValidatedPlan(tasks=(t1,))
        state = create_initial_execution_state(plan)
        state = transition_task(state, "refund_inv", "running")

        pending = PendingApprovalOperation(
            task_id="refund_inv",
            specialist="billing",
            tool_name="issue_refund",
            arguments={"invoice_id": str(uuid4()), "amount": "150.00", "reason": "Dup"},
            invoice_id=str(uuid4()),
            amount="150.00",
            reason="Dup",
            idempotency_key="job1:refund_inv:issue_refund",
        )
        state = transition_task(
            state,
            "refund_inv",
            "waiting_for_approval",
            pending_approval=pending,
        )
        assert not state.is_terminal
        assert state.pending_approval == pending
        assert state.get_status("refund_inv") == "waiting_for_approval"

        # Cannot transition directly to succeeded without running
        with pytest.raises(InvalidTaskTransitionError):
            transition_task(state, "refund_inv", "succeeded")

        # Sensitive keys rejected from PendingApprovalOperation.arguments
        with pytest.raises(ValidationError, match="Sensitive key"):
            PendingApprovalOperation(
                task_id="refund_inv",
                specialist="billing",
                tool_name="issue_refund",
                arguments={"approval_token": "secret"},
                invoice_id=str(uuid4()),
                amount="150.00",
                reason="Dup",
                idempotency_key="k1",
            )


# ---------------------------------------------------------------------------
# B. Deep DAG interruption, resumption, and worker restart simulation
# ---------------------------------------------------------------------------


class TestDeepDagHitlLifecycle:
    @pytest.mark.asyncio
    async def test_interrupt_approve_resume_and_no_upstream_rerun(self) -> None:
        inv_id = str(uuid4())
        proposal = PlanProposal(
            disposition="ready",
            tasks=(
                PlannedTask(
                    task_id="list_inv",
                    specialist="billing",
                    objective="List invoices",
                    expected_outputs=("invoices",),
                ),
                PlannedTask(
                    task_id="get_inv",
                    specialist="billing",
                    objective="Get invoice details",
                    expected_outputs=("details",),
                    depends_on=("list_inv",),
                ),
                PlannedTask(
                    task_id="refund_inv",
                    specialist="billing",
                    objective="Issue refund for $150 duplicate charge",
                    expected_outputs=("refund",),
                    depends_on=("get_inv",),
                ),
                PlannedTask(
                    task_id="follow_up",
                    specialist="triage",
                    objective="Summarize completed refund",
                    expected_outputs=("summary",),
                    depends_on=("refund_inv",),
                ),
            ),
        )
        mcp = _DeepHitlMcpClient(invoice_id=inv_id)
        gen = _ScriptedGenerator(
            {
                "list_inv": json.dumps({"tool_name": "list_invoices", "arguments": {}}),
                "get_inv": json.dumps(
                    {"tool_name": "get_invoice_details", "arguments": {"invoice_id": inv_id}}
                ),
                "refund_inv": json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "invoice_id": inv_id,
                            "amount": 150,
                            "reason": "Double charge",
                        },
                    }
                ),
                "follow_up": "Refund confirmed and follow-up recorded.",
            }
        )
        saver = MemorySaver()
        graph = _build_deep_graph(
            proposal=proposal, mcp_client=mcp, generator=gen, checkpointer=saver
        )
        ctx = _trusted_context()
        thread_id = f"thread-{uuid4()}"
        exec_id = str(uuid4())

        # 1. Invoke graph -> pauses at refund_inv
        with execution_idempotency_scope(exec_id):
            paused = await graph.ainvoke(
                create_internal_graph_input(
                    messages=[HumanMessage(content="Refund my double charge")],
                    user_context=ctx,
                    thread_id=thread_id,
                )
            )

        assert paused.disposition == "waiting_for_approval"
        assert paused.interrupt_payload is not None
        assert paused.interrupt_payload["type"] == "refund_approval_required"
        assert paused.interrupt_payload["mode"] == "deep"
        assert paused.interrupt_payload["task_id"] == "refund_inv"
        assert paused.interrupt_payload["invoice_id"] == inv_id
        assert paused.interrupt_payload["amount"] == "150.00"
        saved_idem_key = paused.interrupt_payload["idempotency_key"]
        assert isinstance(saved_idem_key, str) and saved_idem_key.startswith(exec_id)

        assert paused.dag_execution is not None
        assert paused.dag_execution.get_status("list_inv") == "succeeded"
        assert paused.dag_execution.get_status("get_inv") == "succeeded"
        assert paused.dag_execution.get_status("refund_inv") == "waiting_for_approval"
        assert paused.dag_execution.get_status("follow_up") == "pending"
        assert [c[0] for c in mcp.calls] == ["list_invoices", "get_invoice_details"]
        assert gen.invocations == ["list_inv", "get_inv", "refund_inv"]

        # 2. Simulate worker restart: rebuild a brand-new graph with the same checkpointer
        restarted_graph = _build_deep_graph(
            proposal=proposal, mcp_client=mcp, generator=gen, checkpointer=saver
        )

        # Approved without approval_token fails closed
        with pytest.raises(SpecialistExecutionError, match="approval token"):
            await restarted_graph.aresume(
                thread_id=thread_id,
                resume_value={"decision": "approved"},
            )

        # 3. Resume with valid approval_token -> executes ONLY refund_inv and follow_up
        with request_approval_token("backend-approved-tok"), execution_idempotency_scope(exec_id):
            resumed = await restarted_graph.aresume(
                thread_id=thread_id,
                resume_value={"decision": "approved"},
            )

        assert resumed.disposition == "ready"
        assert resumed.dag_execution is not None
        assert resumed.dag_execution.is_terminal
        assert resumed.dag_execution.get_status("list_inv") == "succeeded"
        assert resumed.dag_execution.get_status("get_inv") == "succeeded"
        assert resumed.dag_execution.get_status("refund_inv") == "succeeded"
        assert resumed.dag_execution.get_status("follow_up") == "succeeded"
        assert resumed.aggregated_outcome is not None
        assert resumed.aggregated_outcome.disposition == "completed"

        # Upstream tasks were NEVER rerun; issue_refund used exact original idempotency_key
        assert [c[0] for c in mcp.calls] == [
            "list_invoices",
            "get_invoice_details",
            "issue_refund",
        ]
        assert mcp.calls[2][1]["approval_token"] == "backend-approved-tok"
        assert mcp.calls[2][2] == saved_idem_key
        assert gen.invocations == ["list_inv", "get_inv", "refund_inv", "follow_up"]

    @pytest.mark.asyncio
    async def test_rejection_blocks_downstream_and_never_calls_mcp_refund(self) -> None:
        inv_id = str(uuid4())
        proposal = PlanProposal(
            disposition="ready",
            tasks=(
                PlannedTask(
                    task_id="get_inv",
                    specialist="billing",
                    objective="Get invoice details",
                    expected_outputs=("details",),
                ),
                PlannedTask(
                    task_id="refund_inv",
                    specialist="billing",
                    objective="Issue refund",
                    expected_outputs=("refund",),
                    depends_on=("get_inv",),
                ),
                PlannedTask(
                    task_id="notify",
                    specialist="triage",
                    objective="Notify customer of refund completion",
                    expected_outputs=("note",),
                    depends_on=("refund_inv",),
                ),
            ),
        )
        mcp = _DeepHitlMcpClient(invoice_id=inv_id)
        gen = _ScriptedGenerator(
            {
                "get_inv": json.dumps(
                    {"tool_name": "get_invoice_details", "arguments": {"invoice_id": inv_id}}
                ),
                "refund_inv": json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "invoice_id": inv_id,
                            "amount": 150,
                            "reason": "Double charge",
                        },
                    }
                ),
                "notify": "Notified.",
            }
        )
        saver = MemorySaver()
        graph = _build_deep_graph(
            proposal=proposal, mcp_client=mcp, generator=gen, checkpointer=saver
        )
        thread_id = f"thread-{uuid4()}"
        with execution_idempotency_scope(str(uuid4())):
            paused = await graph.ainvoke(
                create_internal_graph_input(
                    messages=[HumanMessage(content="Refund my invoice")],
                    user_context=_trusted_context(),
                    thread_id=thread_id,
                )
            )
        assert paused.disposition == "waiting_for_approval"

        resumed = await graph.aresume(
            thread_id=thread_id,
            resume_value={"decision": "rejected"},
        )
        assert resumed.disposition == "ready"
        assert resumed.dag_execution is not None
        assert resumed.dag_execution.get_status("get_inv") == "succeeded"
        assert resumed.dag_execution.get_status("refund_inv") == "failed"
        assert resumed.dag_execution.get_result("refund_inv").safe_error_code == "APPROVAL_REJECTED"
        assert resumed.dag_execution.get_status("notify") == "blocked"
        assert resumed.aggregated_outcome is not None
        assert resumed.aggregated_outcome.disposition == "partial_failure"
        # Only get_invoice_details was called; issue_refund was NEVER called
        assert [c[0] for c in mcp.calls] == ["get_invoice_details"]

    @pytest.mark.asyncio
    async def test_parallel_independent_branch_drains_cleanly_before_interrupt(self) -> None:
        inv_id = str(uuid4())
        proposal = PlanProposal(
            disposition="ready",
            tasks=(
                PlannedTask(
                    task_id="refund_inv",
                    specialist="billing",
                    objective="Issue refund",
                    expected_outputs=("refund",),
                ),
                PlannedTask(
                    task_id="policy_info",
                    specialist="knowledge",
                    objective="Explain refund timeline",
                    expected_outputs=("policy",),
                ),
            ),
        )
        mcp = _DeepHitlMcpClient(invoice_id=inv_id)
        gen = _ScriptedGenerator(
            {
                "refund_inv": json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "invoice_id": inv_id,
                            "amount": 150,
                            "reason": "Double charge",
                        },
                    }
                ),
                "policy_info": "Refunds take 5-7 business days.",
            },
            delay=0.02,
        )
        saver = MemorySaver()
        graph = _build_deep_graph(
            proposal=proposal, mcp_client=mcp, generator=gen, checkpointer=saver
        )
        thread_id = f"thread-{uuid4()}"
        with execution_idempotency_scope(str(uuid4())):
            paused = await graph.ainvoke(
                create_internal_graph_input(
                    messages=[HumanMessage(content="Refund and explain policy")],
                    user_context=_trusted_context(),
                    thread_id=thread_id,
                )
            )

        assert paused.disposition == "waiting_for_approval"
        assert paused.dag_execution is not None
        # Independent parallel branch completed and its result was preserved
        assert paused.dag_execution.get_status("policy_info") == "succeeded"
        assert paused.dag_execution.get_status("refund_inv") == "waiting_for_approval"

    @pytest.mark.asyncio
    async def test_crash_after_refund_execution_replays_idempotently_and_timeout_is_safe(
        self,
    ) -> None:
        inv_id = str(uuid4())
        proposal = PlanProposal(
            disposition="ready",
            tasks=(
                PlannedTask(
                    task_id="refund_inv",
                    specialist="billing",
                    objective="Issue refund",
                    expected_outputs=("refund",),
                ),
            ),
        )
        mcp = _DeepHitlMcpClient(invoice_id=inv_id)
        gen = _ScriptedGenerator(
            {
                "refund_inv": json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "invoice_id": inv_id,
                            "amount": 150,
                            "reason": "Double charge",
                        },
                    }
                ),
            }
        )
        saver = MemorySaver()
        graph = _build_deep_graph(
            proposal=proposal, mcp_client=mcp, generator=gen, checkpointer=saver
        )
        thread_id = f"thread-{uuid4()}"
        exec_id = str(uuid4())
        with execution_idempotency_scope(exec_id):
            paused = await graph.ainvoke(
                create_internal_graph_input(
                    messages=[HumanMessage(content="Refund")],
                    user_context=_trusted_context(),
                    thread_id=thread_id,
                )
            )
        assert paused.dag_execution is not None
        pending = paused.dag_execution.pending_approval
        assert pending is not None

        # Simulate crash after MCP refund succeeded: MCP already recorded the idempotency_key
        with request_approval_token("tok-1"), execution_idempotency_scope(exec_id):
            await mcp.call_tool(
                "issue_refund",
                dict(pending.arguments),
                user_context=_trusted_context(),
                idempotency_key=pending.idempotency_key,
            )
            resumed = await graph.aresume(
                thread_id=thread_id,
                resume_value={"decision": "approved"},
            )

        assert resumed.disposition == "ready"
        assert resumed.dag_execution is not None
        assert resumed.dag_execution.get_status("refund_inv") == "succeeded"
        # Both MCP calls carried the exact same idempotency_key (simulated pre-crash + replay)
        assert mcp.calls[0][2] == mcp.calls[1][2] == pending.idempotency_key

        # Verify safe error messages distinguish rejection, expiry, and timeout
        assert "rejected" in format_safe_error_message("APPROVAL_REJECTED").lower()
        assert "expired" in format_safe_error_message("APPROVAL_EXPIRED").lower()
        assert "timed out" in format_safe_error_message("TASK_TIMEOUT").lower()
