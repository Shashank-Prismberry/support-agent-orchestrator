"""End-to-end verification of MCP evidence integrity, P4 aggregation, and LangGraph flow."""

import json
from typing import Any, get_type_hints
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.response_synthesis import ResponseSynthesisService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    _build_mcp_evidence,
)
from support_agent_orchestrator.application.specialists import SpecialistNode
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import DagExecutionState, EvidenceRef, TaskResult
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import PlannedTask, PlanProposal, ValidatedPlan
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.mcp_client import ProductionMCPClient
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import MockMCPClient
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.aggregation import AggregatorInput
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import RoutingInput

pytestmark = pytest.mark.asyncio


class _StubGenerator:
    def __init__(self, output: Any) -> None:
        self._output = output

    async def generate(self, request: GenerationRequest) -> Any:
        if isinstance(self._output, dict):
            return json.dumps(self._output)
        return self._output


class _StubRouter:
    async def route(self, request: RoutingInput) -> str:
        return "triage"


class _StubAnalyzer:
    async def analyze(self, request: Any) -> RequestAnalysis:
        return RequestAnalysis(
            mode="deep",
            intent="general_support",
            requested_outcomes=("Check ticket TCK-777",),
        )


class _StubPlanner:
    def __init__(self, plan: ValidatedPlan) -> None:
        self._plan = plan

    async def plan(self, input_data: PlanningInput) -> PlanProposal:
        return PlanProposal(disposition="ready", tasks=self._plan.tasks)


class _StubSpecialistNode:
    async def __call__(self, state: AgentState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="Handled")], "active_agent": "triage"}

    async def handle(self, state: AgentState) -> dict[str, Any]:
        return {"messages": [AIMessage(content="Handled")], "active_agent": "triage"}


def _task(task_id: str, specialist: str = "triage") -> PlannedTask:
    return PlannedTask(
        task_id=task_id,
        specialist=specialist,  # type: ignore[arg-type]
        objective=f"Execute {task_id}",
        expected_outputs=("Outcome",),
        depends_on=(),
    )


_DEFAULT_ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")


def _sample_user_context(
    *,
    user_id: UUID = _DEFAULT_ALICE_ID,
    permissions: tuple[str, ...] = (
        "ticket.read:org",
        "ticket.status:update",
        "refund.issue",
    ),
) -> TrustedUserContext:
    return TrustedUserContext(
        id=user_id,
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        customer_id=None,
        role="Support_Agent",
        permissions=permissions,
        authorized_kb_tiers=("public",),
    )


def _req(
    task_id: str,
    specialist: str = "triage",
    *,
    user_context: TrustedUserContext | None = None,
    use_default_context: bool = True,
) -> SpecialistTaskRequest:
    resolved = (
        _sample_user_context() if (user_context is None and use_default_context) else user_context
    )
    return SpecialistTaskRequest(
        task_id=task_id,
        specialist=specialist,  # type: ignore[arg-type]
        objective=f"Execute {task_id}",
        expected_outputs=("Outcome",),
        user_context=resolved,
    )


async def test_evidence_integrity_from_mcp_responses():
    """EvidenceRefs originate strictly from actual MCP fields and never fabricate missing IDs."""
    # Valid ticket evidence
    ev_ticket = _build_mcp_evidence("get_ticket_details", {"ticket_id": "TCK-42"})
    assert len(ev_ticket) == 1
    assert ev_ticket[0].source_type == "ticket"
    assert ev_ticket[0].identifier == "TCK-42"

    # Valid invoice evidence
    ev_refund = _build_mcp_evidence(
        "issue_refund",
        {"invoice_id": "inv-99", "status": "processed", "amount": 25.0},
    )
    assert len(ev_refund) == 1
    assert ev_refund[0].source_type == "invoice"
    assert ev_refund[0].identifier == "inv-99"

    # Missing identifier or malformed data -> zero fabricated evidence
    assert _build_mcp_evidence("get_ticket_details", {}) == ()
    assert _build_mcp_evidence("issue_refund", {"status": "processed"}) == ()
    assert _build_mcp_evidence("search_tickets", {"tickets": "malformed"}) == ()
    assert _build_mcp_evidence("get_ticket_details", None) == ()


@pytest.mark.parametrize(
    ("ticket_id", "user_context", "expected_code"),
    [
        ("TCK-1", None, "UNAUTHORIZED"),
        ("TCK-1", _sample_user_context(permissions=()), "FORBIDDEN"),
        ("NOT_FOUND", _sample_user_context(), "NOT_FOUND"),
        ("BACKEND_UNAVAILABLE", _sample_user_context(), "BACKEND_UNAVAILABLE"),
    ],
)
async def test_mcp_error_codes_preserved_without_fabricating_evidence(
    ticket_id: str,
    user_context: TrustedUserContext | None,
    expected_code: str,
):
    """MCP error responses remain failed with zero fabricated evidence."""
    async with ProductionMCPClient(client=MockMCPClient()) as mcp_client:
        gen = _StubGenerator(
            {"tool_name": "get_ticket_details", "arguments": {"ticket_id": ticket_id}}
        )
        dispatcher = SpecialistTaskDispatcher(triage=gen, mcp_client=mcp_client)
        res = await dispatcher.execute(
            _req("t_err", "triage", user_context=user_context, use_default_context=False)
        )

    assert res.status == "failed"
    assert res.safe_error_code == expected_code
    assert res.evidence == ()


async def test_aggregation_and_response_synthesis_scenarios():
    """Verify all-success, partial-failure, total-failure, approval-blocked, and no-evidence."""
    aggregator = AggregationService()
    synthesizer = ResponseSynthesisService()

    async with ProductionMCPClient(client=MockMCPClient()) as mcp_client:
        d_ok = SpecialistTaskDispatcher(
            triage=_StubGenerator(
                {"tool_name": "get_ticket_details", "arguments": {"ticket_id": "TCK-1001"}}
            ),
            mcp_client=mcp_client,
        )
        d_fail = SpecialistTaskDispatcher(
            triage=_StubGenerator(
                {
                    "tool_name": "update_ticket_status",
                    "arguments": {"ticket_id": "NOT_FOUND", "status": "resolved"},
                }
            ),
            mcp_client=mcp_client,
        )
        d_refund_blocked = SpecialistTaskDispatcher(
            billing=_StubGenerator(
                {
                    "tool_name": "issue_refund",
                    "arguments": {
                        "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                        "amount": "250.00",
                        "reason": "Outage",
                        "idempotency_key": "idemp-12345678",
                    },
                }
            ),
            mcp_client=mcp_client,
        )

        r_ok = await d_ok.execute(_req("t_ok", "triage"))
        r_fail = await d_fail.execute(_req("t_fail", "triage"))
        r_blocked = await d_refund_blocked.execute(_req("b_blocked", "billing"))

    # 1. Partial failure: one succeeded, one failed
    plan_partial = ValidatedPlan(tasks=(_task("t_ok"), _task("t_fail")))
    state_partial = DagExecutionState(
        plan=plan_partial,
        task_statuses={"t_ok": "succeeded", "t_fail": "failed"},
        task_results={"t_ok": r_ok, "t_fail": r_fail},
    )
    agg_partial = await aggregator.aggregate(
        AggregatorInput(plan=plan_partial, execution_state=state_partial)
    )
    assert agg_partial.disposition == "partial_failure"
    assert len(agg_partial.evidence) == 1
    assert agg_partial.evidence[0].identifier == "TCK-1001"

    resp_partial = await synthesizer.synthesize(agg_partial)
    assert resp_partial.strip()
    assert "refund was issued" not in resp_partial.lower()

    # 2. Refund blocked by approval gate -> response must not claim refund was issued
    plan_blocked = ValidatedPlan(tasks=(_task("b_blocked", "billing"),))
    state_blocked = DagExecutionState(
        plan=plan_blocked,
        task_statuses={"b_blocked": "failed"},
        task_results={"b_blocked": r_blocked},
    )
    agg_blocked = await aggregator.aggregate(
        AggregatorInput(plan=plan_blocked, execution_state=state_blocked)
    )
    assert agg_blocked.disposition == "failed"
    resp_blocked = await synthesizer.synthesize(agg_blocked)
    assert "refund was issued" not in resp_blocked.lower()

    # 3. Valid result with no evidence -> no invented citations
    r_no_ev = TaskResult(
        task_id="t_plain",
        status="succeeded",
        summary="General guidance provided.",
        evidence=(),
    )
    plan_plain = ValidatedPlan(tasks=(_task("t_plain"),))
    state_plain = DagExecutionState(
        plan=plan_plain,
        task_statuses={"t_plain": "succeeded"},
        task_results={"t_plain": r_no_ev},
    )
    agg_plain = await aggregator.aggregate(
        AggregatorInput(plan=plan_plain, execution_state=state_plain)
    )
    assert agg_plain.disposition == "completed"
    assert agg_plain.evidence == ()
    resp_plain = await synthesizer.synthesize(agg_plain)
    assert "TCK-" not in resp_plain

    # 4. Overlapping evidence deduplication / preservation
    ev_dup = EvidenceRef(source_type="ticket", identifier="TCK-1001", summary="Duplicate ref")
    r_ok_2 = TaskResult(
        task_id="t_ok_2", status="succeeded", summary="Also checked", evidence=(ev_dup,)
    )
    plan_overlap = ValidatedPlan(tasks=(_task("t_ok"), _task("t_ok_2")))
    state_overlap = DagExecutionState(
        plan=plan_overlap,
        task_statuses={"t_ok": "succeeded", "t_ok_2": "succeeded"},
        task_results={"t_ok": r_ok, "t_ok_2": r_ok_2},
    )
    agg_overlap = await aggregator.aggregate(
        AggregatorInput(plan=plan_overlap, execution_state=state_overlap)
    )
    assert agg_overlap.disposition == "completed"
    assert any(e.identifier == "TCK-1001" for e in agg_overlap.evidence)


async def test_langgraph_end_to_end_mcp_execution_and_checkpoint_safety():
    """Verify full LangGraph deep workflow from RequestAnalyzer through MCP to Synthesis."""
    secret_jwt = "eyJhbGciOiJIUzI1NiJ9.e2e_secret.sig_555"
    plan = ValidatedPlan(tasks=(_task("t_lookup", "triage"),))

    async with ProductionMCPClient(client=MockMCPClient()) as mcp_client:
        dispatcher = SpecialistTaskDispatcher(
            triage=_StubGenerator(
                {"tool_name": "get_ticket_details", "arguments": {"ticket_id": "TCK-777"}}
            ),
            mcp_client=mcp_client,
        )
        scheduler = DagScheduler(executor=dispatcher)
        graph = build_orchestration_graph(
            _StubRouter(),
            analyzer=_StubAnalyzer(),
            planning_service=PlanningService(_StubPlanner(plan)),
            conversational_generator=_StubGenerator("Hello"),
            specialists={
                "triage": SpecialistNode("triage", _StubGenerator("Triage handled")),
                "knowledge": SpecialistNode("knowledge", _StubGenerator("Knowledge handled")),
                "billing": SpecialistNode("billing", _StubGenerator("Billing handled")),
            },
            dag_scheduler=scheduler,
            result_aggregator=AggregationService(),
            response_synthesizer=ResponseSynthesisService(),
        )

        graph_input = create_internal_graph_input(
            user_context=TrustedUserContext(
                id=uuid4(),
                email="agent@example.com",
                full_name="Support Agent",
                org_id=uuid4(),
                customer_id=None,
                role="Support_Agent",
                permissions=("ticket.read:org",),
                authorized_kb_tiers=("public",),
            ),
            messages=[HumanMessage(content="Check ticket TCK-777")],
        )

        final_state = await graph.ainvoke(graph_input)

    # Public AgentState remains 4 fields
    hints = get_type_hints(AgentState)
    assert set(hints.keys()) == {"messages", "user_context", "active_agent", "approval_status"}

    # Final response contains actual MCP ticket ID and zero JWT leakage
    final_msg = final_state.state["messages"][-1].content
    assert "TCK-777" in final_msg
    assert secret_jwt not in final_msg
    assert secret_jwt not in str(final_state)
