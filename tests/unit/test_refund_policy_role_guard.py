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


def test_billing_prompt_forbids_unfiltered_list_invoices_for_customer_tickets() -> None:
    assert "CRITICAL FOR STAFF / COPILOT TICKET SUMMARIES" in SPECIALIST_REASONING_SYSTEM_PROMPT
    assert 'list_invoices({"customer_id"' in SPECIALIST_REASONING_SYSTEM_PROMPT or '{"customer_id": "<uuid>"}' in SPECIALIST_REASONING_SYSTEM_PROMPT
    assert "NEVER pass a `ticket_id` UUID as `invoice_id`" in SPECIALIST_REASONING_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_request_analysis_service_promotes_internal_staff_kb_search_only_for_authorized_staff() -> None:
    from support_agent_orchestrator.application.domain_classifier import HybridDomainClassifier
    from support_agent_orchestrator.application.request_analysis import request_authorized_kb_tiers

    class _GreetingMisclassifier:
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="conversational",
                intent="general_support",
                requested_outcomes=("Assist with support tasks",),
                required_specialists=(),
                domain_classification="GREETING",
            )

    service = RequestAnalysisService(_GreetingMisclassifier())
    # Staff with internal_staff tier: promoted to knowledge
    with request_authorized_kb_tiers(("public", "internal_staff")):
        analyzed_staff = await service.analyze_with_input(
            "Search internal_staff KB for refund exception rules."
        )
    assert analyzed_staff.analysis.mode == "quick"
    assert analyzed_staff.analysis.intent == "knowledge"
    assert analyzed_staff.analysis.required_specialists == ("knowledge",)

    # End_Customer with only public tier: NOT promoted and refused by HybridDomainClassifier
    with request_authorized_kb_tiers(("public",)):
        analyzed_cust = await service.analyze_with_input(
            "Search internal_staff KB for refund exception rules."
        )
    assert analyzed_cust.analysis.mode == "conversational"
    assert analyzed_cust.analysis.required_specialists == ()

    decision = HybridDomainClassifier().pre_classify(
        raw_message="Search internal_staff KB for refund exception rules.",
        user_context=_customer_context(),
        channel="customer",
    )
    assert decision.outcome == "refuse"
    assert decision.classification == "PROMPT_INJECTION"


@pytest.mark.asyncio
async def test_staff_list_invoices_auto_scopes_customer_id_from_dependency_structured_outputs() -> None:
    from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
    from support_agent_orchestrator.ports.execution import (
        DependencyStructuredOutput,
        SpecialistTaskRequest,
    )

    class _ListInvoicesGen:
        async def generate(self, request):
            return {
                "decision": "call_tool",
                "tool_name": "list_invoices",
                "arguments": {},
            }

    class _CaptureMCP:
        def __init__(self) -> None:
            self.calls: list[tuple[str, dict[str, object]]] = []

        async def call_tool(self, tool_name: str, arguments: dict[str, object], **kwargs):
            self.calls.append((tool_name, dict(arguments)))
            return {"success": True, "data": {"items": [], "total_count": 0}}

    mcp = _CaptureMCP()
    dispatcher = SpecialistTaskDispatcher(billing=_ListInvoicesGen(), mcp_client=mcp)  # type: ignore[arg-type]
    req = SpecialistTaskRequest(
        task_id="task_2",
        specialist="billing",
        objective="Retrieve linked invoice details for the ticket.",
        expected_outputs=("Linked invoice details",),
        user_context=_staff_refund_context(),
        dependency_structured_outputs=(
            DependencyStructuredOutput(
                task_id="task_1",
                records=(
                    {
                        "id": "8233ef4d-a128-4fb9-a0c4-cd0d31b0650d",
                        "customer_id": "ccccccc2-2222-2222-2222-222222222222",
                    },
                ),
            ),
        ),
    )
    await dispatcher.execute(req)
    assert len(mcp.calls) == 1
    assert mcp.calls[0][0] == "list_invoices"
    assert mcp.calls[0][1].get("customer_id") == "ccccccc2-2222-2222-2222-222222222222"


@pytest.mark.asyncio
async def test_planning_node_adds_triage_dependency_to_parallel_billing_on_active_ticket() -> None:
    from support_agent_orchestrator.domain.planning import PlannedTask

    class _ParallelPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(
                disposition="ready",
                tasks=(
                    PlannedTask(
                        task_id="task_1",
                        specialist="triage",
                        objective="Get ticket details",
                        expected_outputs=("Ticket details",),
                        depends_on=(),
                    ),
                    PlannedTask(
                        task_id="task_2",
                        specialist="billing",
                        objective="Get linked invoice details",
                        expected_outputs=("Invoice details",),
                        depends_on=(),
                    ),
                ),
            )

    node = _planning_node(PlanningService(_ParallelPlanner()))
    analyzed = AnalyzedRequest(
        analysis=RequestAnalysis(
            mode="deep",
            intent="mixed",
            requested_outcomes=("Summarize ticket and linked invoice",),
            required_specialists=("triage", "billing"),
        ),
        request=RequestAnalysisInput(
            current_request="Summarize this customer ticket and linked invoice details.",
            active_ticket_id="8233ef4d-a128-4fb9-a0c4-cd0d31b0650d",
        ),
    )
    state = create_internal_graph_input(
        user_context=_staff_refund_context(),
        messages=[HumanMessage(content="Summarize this customer ticket and linked invoice details.")],
    ).to_state()
    state["analyzed_request"] = analyzed

    out = await node(state)
    plan = out["planning_result"].plan  # type: ignore[index, attr-defined]
    billing_task = next(t for t in plan.tasks if t.specialist == "billing")
    assert billing_task.depends_on == ("task_1",)


def test_extract_mcp_structured_outputs_preserves_ticket_fields_when_messages_present() -> None:
    from support_agent_orchestrator.application.specialist_executor import (
        _extract_mcp_structured_outputs,
    )

    records = _extract_mcp_structured_outputs(
        "get_ticket_details",
        {
            "id": "8233ef4d-a128-4fb9-a0c4-cd0d31b0650d",
            "customer_id": "ccccccc2-2222-2222-2222-222222222222",
            "status": "open",
            "title": "Refund Request for AI Assistant Copilot Annual Invoice",
            "description": "Customer requested a refund for invoice 3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f.",
            "messages": [
                {"id": "msg-1", "ticket_id": "8233ef4d-a128-4fb9-a0c4-cd0d31b0650d", "body": "hi"}
            ],
        },
    )
    assert len(records) == 1
    assert records[0]["customer_id"] == "ccccccc2-2222-2222-2222-222222222222"
    assert "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f" in records[0]["description"]


def test_non_empty_output_condition_satisfied_by_kb_evidence() -> None:
    from support_agent_orchestrator.application.scheduler import _evaluate_task_condition
    from support_agent_orchestrator.domain.execution import (
        DagExecutionState,
        EvidenceRef,
        TaskResult,
    )
    from support_agent_orchestrator.domain.planning import PlannedTask, TaskCondition, ValidatedPlan

    kb_task = PlannedTask(
        task_id="task_1",
        specialist="knowledge",
        objective="Check refund policy",
        expected_outputs=("Policy",),
        depends_on=(),
    )
    dep_task = PlannedTask(
        task_id="task_2",
        specialist="billing",
        objective="Issue refund",
        expected_outputs=("Refund outcome",),
        depends_on=("task_1",),
        condition=TaskCondition(source_task_id="task_1", kind="non_empty_output"),
    )
    kb_result = TaskResult(
        task_id="task_1",
        status="succeeded",
        summary="Retrieved refund policy passages.",
        evidence=(
            EvidenceRef(
                source_type="kb_passage",
                identifier="6fc1758c-bc73-41ad-8297-097fc813c8ff",
                summary="Refund policy threshold",
            ),
        ),
        is_empty_result=False,
    )
    dag_state = DagExecutionState(
        plan=ValidatedPlan(tasks=(kb_task, dep_task)),
        task_statuses={"task_1": "succeeded", "task_2": "pending"},
        task_results={"task_1": kb_result},
    )
    status, reason = _evaluate_task_condition(dep_task, dag_state)
    assert status == "satisfied"
    assert reason is None


@pytest.mark.asyncio
async def test_worker_emits_conflict_and_acks_on_conversation_busy() -> None:
    from uuid import uuid4
    from support_agent_orchestrator.application.session_orchestration import SessionTurnResult
    from support_agent_orchestrator.application.worker import RedisChatJobProcessor

    class _BusyOrchestrator:
        async def handle_turn(self, **kwargs):
            return SessionTurnResult(
                outcome="conversation_busy",
                execution_id=uuid4(),
            )

    class _FakeTransport:
        def __init__(self) -> None:
            self.events: list[tuple[str, str, dict]] = []
            self.acked: list[str] = []

        async def get_history_length(self, job_id: str) -> int:
            return 0

        async def get_job_result(self, job_id: str):
            return None

        async def get_delivery_count(self, stream_key: str, group: str, entry_id: str) -> int:
            return 1

        async def record_terminal_result(self, *args, **kwargs) -> None:
            return None

        async def has_terminal_result(self, job_id: str) -> bool:
            return False

        async def set_key(self, key: str, value: str, *, ttl_seconds: int) -> None:
            return None

        async def emit_atomic_event(self, job_id: str, event, *, ttl_seconds: int) -> None:
            self.events.append((job_id, event.type, dict(event.data)))

        async def ack_message(self, stream_key: str, group: str, entry_id: str) -> None:
            self.acked.append(entry_id)

        async def acquire_job_lock(self, *args, **kwargs) -> bool:
            return True

        async def renew_job_lock(self, *args, **kwargs) -> bool:
            return True

        async def release_job_lock(self, *args, **kwargs) -> None:
            return None

    transport = _FakeTransport()
    processor = RedisChatJobProcessor(
        transport=transport,  # type: ignore[arg-type]
        session_orchestrator=_BusyOrchestrator(),  # type: ignore[arg-type]
    )
    import json

    job_id = str(uuid4())
    status = await processor.process_entry(
        "1-0",
        {
            "payload": json.dumps(
                {
                    "job_id": job_id,
                    "thread_id": str(uuid4()),
                    "message": "mark this ticket as resolved",
                    "created_at": "2026-12-22T06:00:00Z",
                    "context": _staff_refund_context().model_dump(mode="json"),
                }
            )
        },
    )
    assert status == "failed"
    assert transport.acked == ["1-0"]
    assert any(ev_type == "error" and data.get("code") == "CONFLICT" for _, ev_type, data in transport.events)


def test_copilot_draft_and_add_ticket_message_prompt_rules() -> None:
    assert "get_ticket_messages" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert "add_ticket_message" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert 'use `"body"`, never `"content"`' in SPECIALIST_REASONING_SYSTEM_PROMPT


def test_pagination_router_matches_polite_can_you_show_all_my_tickets() -> None:
    from support_agent_orchestrator.application.pagination_router import _LIST_TICKETS_RE

    assert _LIST_TICKETS_RE.match("can you show me all my tickets")
    assert _LIST_TICKETS_RE.match("could you please list my open tickets?")
