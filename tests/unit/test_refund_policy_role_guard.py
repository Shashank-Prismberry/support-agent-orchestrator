"""Unit tests for role-aware refund policy checks and End_Customer refund guard."""

from __future__ import annotations

from uuid import UUID

import pytest
from langchain_core.messages import HumanMessage

from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.prompts import (
    build_specialist_instruction,
    get_request_caller_can_issue_refund,
)
from support_agent_orchestrator.application.request_analysis import (
    AnalyzedRequest,
    RequestAnalysisService,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import PlanProposal
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import _planning_node
from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
    EXECUTION_PLANNER_SYSTEM_PROMPT,
    _format_planning_prompt,
)
from support_agent_orchestrator.infrastructure.adapters.request_analyzer import (
    REQUEST_CLASSIFICATION_SYSTEM_PROMPT,
)
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    SPECIALIST_REASONING_SYSTEM_PROMPT,
)
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.planning import PlanningInput

_ORG_ID = UUID("22222222-2222-2222-2222-222222222222")
_CUST_UID = UUID("eeeeeeee-1111-1111-1111-111111111111")
_STAFF_UID = UUID("bbbbbbbb-1111-1111-1111-111111111111")


def _customer_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=_CUST_UID,
        org_id=_ORG_ID,
        customer_id=UUID("eeeeeeee-2222-2222-2222-222222222222"),
        role="End_Customer",
        permissions=("ticket.read:own", "ticket.create:own"),
        authorized_kb_tiers=("public",),
    )


def _staff_refund_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=_STAFF_UID,
        org_id=_ORG_ID,
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org", "refund.issue"),
        authorized_kb_tiers=("public", "internal_staff"),
    )


class _CapturingPlanner:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def plan(self, request: PlanningInput) -> PlanProposal:
        self.prompts.append(_format_planning_prompt(request))
        return PlanProposal(
            disposition="clarification_required",
            clarification_question="Which order is this for?",
        )


@pytest.mark.asyncio
async def test_planning_node_propagates_refund_capability_to_planner_prompt() -> None:
    planner = _CapturingPlanner()
    node = _planning_node(PlanningService(planner))

    analysis = RequestAnalysis(
        mode="deep",
        intent="billing",
        requested_outcomes=("Request a refund because the service is no longer needed",),
        required_specialists=("knowledge", "billing"),
    )
    req_input = RequestAnalysisInput(
        current_request="I want a refund on this cause i no longer need this"
    )
    analyzed = AnalyzedRequest(analysis=analysis, request=req_input)

    cust_state = create_internal_graph_input(
        user_context=_customer_context(),
        messages=[HumanMessage(content=req_input.current_request)],
    ).to_state()
    cust_state["analyzed_request"] = analyzed

    await node(cust_state)
    assert len(planner.prompts) == 1
    assert "Caller refund execution capability: false" in planner.prompts[0]
    assert get_request_caller_can_issue_refund() is None

    staff_state = create_internal_graph_input(
        user_context=_staff_refund_context(),
        messages=[HumanMessage(content=req_input.current_request)],
    ).to_state()
    staff_state["analyzed_request"] = analyzed

    await node(staff_state)
    assert len(planner.prompts) == 2
    assert "Caller refund execution capability: true" in planner.prompts[1]
    assert get_request_caller_can_issue_refund() is None


def test_build_specialist_instruction_adds_refund_boundary_only_without_permission() -> None:
    cust_instr = build_specialist_instruction("billing", _customer_context())
    assert "REFUND EXECUTION BOUNDARY" in cust_instr

    staff_instr = build_specialist_instruction("billing", _staff_refund_context())
    assert "REFUND EXECUTION BOUNDARY" not in staff_instr


def test_prompts_enforce_refund_policy_check_and_end_customer_guard() -> None:
    assert '"knowledge"' in REQUEST_CLASSIFICATION_SYSTEM_PROMPT
    assert "refund policy" in REQUEST_CLASSIFICATION_SYSTEM_PROMPT.lower()
    assert "Explain how refunds work" not in REQUEST_CLASSIFICATION_SYSTEM_PROMPT
    assert "REFUND POLICY & ROLE-AWARE REFUND WORKFLOW" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert "Caller refund execution capability: false" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert "REFUND EXECUTION BOUNDARY" in SPECIALIST_REASONING_SYSTEM_PROMPT


class _ConversationalPolicyMisclassifier:
    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        return RequestAnalysis(
            mode="conversational",
            intent="general_support",
            requested_outcomes=("Explain refund and return policies",),
            required_specialists=(),
        )


@pytest.mark.asyncio
async def test_request_analysis_service_promotes_misclassified_policy_query_to_knowledge() -> None:
    service = RequestAnalysisService(_ConversationalPolicyMisclassifier())
    analyzed = await service.analyze_with_input(
        "i want to return a product can you tell me about your refund policies"
    )
    assert analyzed.analysis.mode == "quick"
    assert analyzed.analysis.intent == "knowledge"
    assert analyzed.analysis.required_specialists == ("knowledge",)


def test_planner_uses_function_calling_for_gemini() -> None:
    from unittest.mock import MagicMock

    from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
        _PlanProposalWire,
        _build_structured_planner_model,
    )

    class ChatGoogleGenerativeAI:
        pass

    fake_gemini = ChatGoogleGenerativeAI()
    fake_gemini.with_structured_output = MagicMock(return_value="bound")  # type: ignore[attr-defined]
    res = _build_structured_planner_model(fake_gemini)  # type: ignore[arg-type]
    assert res == "bound"
    fake_gemini.with_structured_output.assert_called_once_with(
        _PlanProposalWire,
        method="function_calling",
        include_raw=False,
    )


def test_validate_and_convert_proposal_normalizes_string_null_fields() -> None:
    from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
        _PlannedTaskWire,
        _PlanProposalWire,
        _TaskConditionWire,
        _validate_and_convert_proposal,
    )

    wire = _PlanProposalWire(
        disposition="ready",
        tasks=[
            _PlannedTaskWire(
                task_id="task_1",
                specialist="knowledge",
                objective="Check refund policy",
                expected_outputs=["Refund policy summary"],
                depends_on=[],
                condition=None,
            ),
            _PlannedTaskWire(
                task_id="task_2",
                specialist="triage",
                objective="Review refund request",
                expected_outputs=["Ticket or policy response"],
                depends_on=["task_1"],
                condition=_TaskConditionWire(
                    source_task_id="task_1",
                    kind="non_empty_output",
                    field_name="null",
                    expected_value="null",
                ),
            ),
        ],
        clarification_question="null",
    )
    proposal = _validate_and_convert_proposal(wire)
    assert proposal.clarification_question is None
    assert proposal.tasks[1].condition is not None
    assert proposal.tasks[1].condition.field_name is None
    assert proposal.tasks[1].condition.expected_value is None
