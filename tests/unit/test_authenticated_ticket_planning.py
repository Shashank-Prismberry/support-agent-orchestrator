"""Regression tests for authenticated identity vs. business info in Deep planning & ticket DAGs."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.planning import (
    UNSUPPORTED_PLANNING_MESSAGE,
    PlanningService,
)
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import (
    extract_final_assistant_response,
)
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import SpecialistNode
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import (
    InvalidInternalGraphInputError,
    create_internal_graph_input,
)
from support_agent_orchestrator.domain.planning import (
    PlannedTask,
    PlanProposal,
    TaskCondition,
    ValidatedPlan,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
    EXECUTION_PLANNER_SYSTEM_PROMPT,
    LangChainExecutionPlanner,
)
from support_agent_orchestrator.infrastructure.adapters.mcp_client import MCPToolResult
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.aggregation import AggregatorInput
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.planning import PlanningInput

ORG_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_ID = UUID("ccccccc1-1111-1111-1111-111111111111")
CUSTOMER_ID = UUID("ccccccc2-2222-2222-2222-222222222222")
OTHER_CUSTOMER_ID = "99999999-9999-4999-8999-999999999999"
TICKET_ID = "769a2504-1111-4111-8111-111111111111"
CREATED_TICKET_ID = "88888888-2222-4222-8222-222222222222"


def _customer_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=USER_ID,
        email="charlie@customer.com",
        full_name="Charlie Customer",
        org_id=ORG_ID,
        customer_id=CUSTOMER_ID,
        role="End_Customer",
        permissions=("ticket.read:own", "ticket.write:own"),
        authorized_kb_tiers=("public",),
    )


class _FakeStructuredModel:
    def __init__(self, response: Any) -> None:
        self._response = response
        self.recorded_messages: list[list[Any]] = []

    async def ainvoke(self, messages: list[Any]) -> Any:
        self.recorded_messages.append(list(messages))
        return self._response


class _FakeChatModel:
    def __init__(self, structured_model: _FakeStructuredModel) -> None:
        self._structured_model = structured_model

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FakeStructuredModel:
        del schema, kwargs
        return self._structured_model


class _SequenceGenerator:
    def __init__(self, responses: list[object]) -> None:
        self._responses = list(responses)
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> object:
        self.requests.append(request)
        if not self._responses:
            raise AssertionError("Generator ran out of scripted responses")
        return self._responses.pop(0)


class _RecordingMCPClient:
    def __init__(self, handlers: dict[str, MCPToolResult]) -> None:
        self._handlers = handlers
        self.calls: list[tuple[str, dict[str, Any], TrustedUserContext, str | None]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> MCPToolResult:
        self.calls.append((name, dict(arguments or {}), user_context, idempotency_key))
        return self._handlers[name]


class _DeterministicAnalyzer:
    def __init__(self, analysis: RequestAnalysis) -> None:
        self._analysis = analysis

    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        del request
        return self._analysis


class _DeterministicRouter:
    async def aroute(self, state: Any) -> dict[str, str]:
        del state
        return {"active_agent": "triage"}


def _unused_specialists() -> dict[str, SpecialistNode]:
    unused = _SequenceGenerator([])
    return {
        "triage": SpecialistNode("triage", unused),  # type: ignore[arg-type]
        "knowledge": SpecialistNode("knowledge", unused),  # type: ignore[arg-type]
        "billing": SpecialistNode("billing", unused),  # type: ignore[arg-type]
    }


def _triage_planning_input(text: str) -> PlanningInput:
    return PlanningInput(
        analysis=RequestAnalysis(
            mode="deep",
            intent="general_support",
            requested_outcomes=(text,),
            required_specialists=("triage",),
        ),
        request=RequestAnalysisInput(current_request=text, conversation_context=()),
    )


@pytest.mark.asyncio
async def test_authenticated_user_tickets_never_requests_identity() -> None:
    """Test 1: Customer ticket lookup includes server-side caller scope & preserves context."""
    structured = _FakeStructuredModel(
        {
            "disposition": "ready",
            "tasks": [
                {
                    "task_id": "task_1",
                    "specialist": "triage",
                    "objective": "Search unresolved tickets for the authenticated customer",
                    "expected_outputs": ["unresolved_tickets"],
                    "depends_on": [],
                    "condition": None,
                }
            ],
            "clarification_question": None,
        }
    )
    planner = LangChainExecutionPlanner(chat_model=_FakeChatModel(structured))  # type: ignore[arg-type]
    p_input = _triage_planning_input("Check my unresolved tickets.")
    proposal = await planner.plan(p_input)

    assert proposal.disposition == "ready"
    assert len(proposal.tasks) == 1
    assert proposal.tasks[0].specialist == "triage"
    assert "NEVER ask the user for their `customer_id`" in EXECUTION_PLANNER_SYSTEM_PROMPT
    assert "AUTHENTICATED IDENTITY VS. BUSINESS INFORMATION" in EXECUTION_PLANNER_SYSTEM_PROMPT


@pytest.mark.asyncio
async def test_conditional_ticket_creation_plan_uses_empty_output_condition() -> None:
    """Test 2: Search-then-create plans task_1 -> task_2 with empty_output condition."""
    structured = _FakeStructuredModel(
        {
            "disposition": "ready",
            "tasks": [
                {
                    "task_id": "task_1",
                    "specialist": "triage",
                    "objective": "Search open tickets for internet service not working",
                    "expected_outputs": ["matching_tickets"],
                    "depends_on": [],
                    "condition": None,
                },
                {
                    "task_id": "task_2",
                    "specialist": "triage",
                    "objective": "Create a high-priority ticket for internet service not working",
                    "expected_outputs": ["created_ticket"],
                    "depends_on": ["task_1"],
                    "condition": {
                        "source_task_id": "task_1",
                        "kind": "empty_output",
                        "field_name": None,
                        "expected_value": None,
                    },
                },
            ],
            "clarification_question": None,
        }
    )
    planner = LangChainExecutionPlanner(chat_model=_FakeChatModel(structured))  # type: ignore[arg-type]
    proposal = await planner.plan(
        _triage_planning_input(
            "My internet service is not working. Check whether I already have an "
            "unresolved ticket for this problem. If not, create a high-priority ticket."
        )
    )

    assert proposal.disposition == "ready"
    assert len(proposal.tasks) == 2
    assert proposal.tasks[1].depends_on == ("task_1",)
    assert proposal.tasks[1].condition is not None
    assert proposal.tasks[1].condition.kind == "empty_output"


@pytest.mark.asyncio
async def test_existing_matching_ticket_skips_creation_task() -> None:
    """Test 3: When search_tickets finds an unresolved ticket, create_ticket is skipped."""
    ctx = _customer_context()
    mcp = _RecordingMCPClient(
        {
            "search_tickets": MCPToolResult(
                tool_name="search_tickets",
                success=True,
                data=[
                    {
                        "id": TICKET_ID,
                        "title": "Internet service not working",
                        "status": "open",
                        "priority": "high",
                        "customer_id": str(CUSTOMER_ID),
                    }
                ],
            )
        }
    )
    triage_gen = _SequenceGenerator(
        [
            json.dumps(
                {
                    "tool_name": "search_tickets",
                    "arguments": {"query": "internet service", "status": "open"},
                }
            )
        ]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Search open internet service tickets",
                expected_outputs=("matching_tickets",),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="triage",
                objective="Create high-priority internet service ticket",
                expected_outputs=("created_ticket",),
                depends_on=("task_1",),
                condition=TaskCondition(source_task_id="task_1", kind="empty_output"),
            ),
        )
    )

    state = await DagScheduler(dispatcher).execute_dag(plan, user_context=ctx)
    assert state.get_status("task_1") == "succeeded"
    assert state.get_status("task_2") == "skipped"
    assert len(mcp.calls) == 1
    assert mcp.calls[0][0] == "search_tickets"
    assert mcp.calls[0][2] == ctx

    agg = await AggregationService().aggregate(
        AggregatorInput(plan=plan, execution_state=state, user_context=ctx)
    )
    assert agg.disposition == "completed"
    assert any(ev.evidence.identifier == TICKET_ID for ev in agg.evidence)


@pytest.mark.asyncio
async def test_no_matching_ticket_executes_conditional_creation() -> None:
    """Test 4: When search_tickets returns [], create_ticket executes once with priority=high."""
    ctx = _customer_context()
    mcp = _RecordingMCPClient(
        {
            "search_tickets": MCPToolResult(tool_name="search_tickets", success=True, data=[]),
            "create_ticket": MCPToolResult(
                tool_name="create_ticket",
                success=True,
                data={
                    "id": CREATED_TICKET_ID,
                    "title": "Internet service not working",
                    "status": "open",
                    "priority": "high",
                    "customer_id": str(CUSTOMER_ID),
                },
            ),
        }
    )
    triage_gen = _SequenceGenerator(
        [
            json.dumps(
                {
                    "tool_name": "search_tickets",
                    "arguments": {"query": "internet service", "status": "open"},
                }
            ),
            json.dumps(
                {
                    "tool_name": "create_ticket",
                    "arguments": {
                        "title": "Internet service not working",
                        "description": "Customer reports internet service is not working.",
                        "category": "technical",
                        "priority": "high",
                    },
                }
            ),
        ]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Search open internet service tickets",
                expected_outputs=("matching_tickets",),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="triage",
                objective="Create high-priority internet service ticket",
                expected_outputs=("created_ticket",),
                depends_on=("task_1",),
                condition=TaskCondition(source_task_id="task_1", kind="empty_output"),
            ),
        )
    )

    state = await DagScheduler(dispatcher).execute_dag(plan, user_context=ctx)
    assert state.get_status("task_1") == "succeeded"
    assert state.get_status("task_2") == "succeeded"
    assert [c[0] for c in mcp.calls] == ["search_tickets", "create_ticket"]
    assert mcp.calls[1][1]["priority"] == "high"
    assert mcp.calls[1][2] == ctx

    agg = await AggregationService().aggregate(
        AggregatorInput(plan=plan, execution_state=state, user_context=ctx)
    )
    assert agg.disposition == "completed"
    assert any(ev.evidence.identifier == CREATED_TICKET_ID for ev in agg.evidence)


@pytest.mark.asyncio
async def test_ambiguous_business_request_clarifies_problem_not_identity() -> None:
    """Test 5 & 8: Business ambiguity returns clarification AIMessage safely."""
    question = "Could you describe the problem you want included in the ticket?"

    class _ClarifyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            del request
            return PlanProposal(
                disposition="clarification_required",
                clarification_question=question,
            )

    graph = build_orchestration_graph(
        _DeterministicRouter(),  # type: ignore[arg-type]
        analyzer=_DeterministicAnalyzer(
            RequestAnalysis(
                mode="deep",
                intent="general_support",
                requested_outcomes=("Create ticket",),
                required_specialists=("triage",),
            )
        ),  # type: ignore[arg-type]
        planning_service=PlanningService(_ClarifyPlanner()),
        conversational_generator=_SequenceGenerator([]),  # type: ignore[arg-type]
        specialists=_unused_specialists(),
        dag_scheduler=DagScheduler(SpecialistTaskDispatcher()),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(
            user_context=_customer_context(),
            messages=[HumanMessage(content="Create a ticket for my problem.")],
        )
    )
    assert result.disposition == "clarification_required"
    assert isinstance(result.state["messages"][-1], AIMessage)
    assert extract_final_assistant_response(result) == question


@pytest.mark.asyncio
async def test_missing_trusted_context_fails_closed() -> None:
    """Test 6: Missing or invalid trusted context fails closed with zero MCP calls."""
    with pytest.raises(InvalidInternalGraphInputError):
        create_internal_graph_input(
            user_context=None,  # type: ignore[arg-type]
            messages=[HumanMessage(content="Check my unresolved tickets.")],
        )

    mcp = _RecordingMCPClient({})
    triage_gen = _SequenceGenerator(
        [json.dumps({"tool_name": "search_tickets", "arguments": {"query": "internet"}})]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Search tickets",
                expected_outputs=("tickets",),
            ),
        )
    )
    state = await DagScheduler(dispatcher).execute_dag(plan, user_context=None)
    assert state.get_status("task_1") == "failed"
    assert state.get_result("task_1").safe_error_code == "UNAUTHORIZED"
    assert len(mcp.calls) == 0


@pytest.mark.asyncio
async def test_identity_tampering_cannot_override_authenticated_context() -> None:
    """Test 7: LLM/user-supplied org_id is rejected; authenticated context stays intact."""
    ctx = _customer_context()
    mcp = _RecordingMCPClient(
        {
            "search_tickets": MCPToolResult(
                tool_name="search_tickets",
                success=True,
                data=[],
            )
        }
    )
    # Attempt 1 tries to inject org_id (blocked pre-execution with VALIDATION_ERROR);
    # Attempt 2 runs without org_id and must still carry the authenticated ctx.
    triage_gen = _SequenceGenerator(
        [
            json.dumps(
                {
                    "tool_name": "search_tickets",
                    "arguments": {
                        "org_id": "22222222-2222-2222-2222-222222222222",
                        "customer_id": OTHER_CUSTOMER_ID,
                    },
                }
            ),
            json.dumps({"tool_name": "search_tickets", "arguments": {"query": "internet"}}),
        ]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Search tickets",
                expected_outputs=("tickets",),
            ),
        )
    )
    state = await DagScheduler(dispatcher).execute_dag(plan, user_context=ctx)
    assert state.get_status("task_1") == "succeeded"
    assert len(mcp.calls) == 1
    assert mcp.calls[0][2].org_id == ORG_ID
    assert mcp.calls[0][2].customer_id == CUSTOMER_ID


@pytest.mark.asyncio
async def test_unsupported_disposition_also_returns_ai_message() -> None:
    """Test 8b: Unsupported planner disposition still returns fixed safe AIMessage."""

    class _UnsupportedPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            del request
            return PlanProposal(disposition="unsupported")

    graph = build_orchestration_graph(
        _DeterministicRouter(),  # type: ignore[arg-type]
        analyzer=_DeterministicAnalyzer(
            RequestAnalysis(
                mode="deep",
                intent="general_support",
                requested_outcomes=("Unsupported",),
                required_specialists=("triage",),
            )
        ),  # type: ignore[arg-type]
        planning_service=PlanningService(_UnsupportedPlanner()),
        conversational_generator=_SequenceGenerator([]),  # type: ignore[arg-type]
        specialists=_unused_specialists(),
        dag_scheduler=DagScheduler(SpecialistTaskDispatcher()),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(
            user_context=_customer_context(),
            messages=[HumanMessage(content="Book a flight for me.")],
        )
    )
    assert result.disposition == "unsupported"
    assert isinstance(result.state["messages"][-1], AIMessage)
    assert extract_final_assistant_response(result) == UNSUPPORTED_PLANNING_MESSAGE


def _search_then_create_plan() -> ValidatedPlan:
    return ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Search open internet service tickets",
                expected_outputs=("matching_tickets",),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="triage",
                objective="Create high-priority internet service ticket",
                expected_outputs=("created_ticket",),
                depends_on=("task_1",),
                condition=TaskCondition(source_task_id="task_1", kind="empty_output"),
            ),
        )
    )


@pytest.mark.asyncio
async def test_search_failure_blocks_conditional_ticket_creation() -> None:
    """Safety 3: MCP error on search_tickets never triggers create_ticket."""
    ctx = _customer_context()
    mcp = _RecordingMCPClient(
        {
            "search_tickets": MCPToolResult(
                tool_name="search_tickets",
                success=False,
                data=None,
                error={"code": "INTERNAL_ERROR", "message": "DB down"},
                is_error=True,
            )
        }
    )
    triage_gen = _SequenceGenerator(
        [json.dumps({"tool_name": "search_tickets", "arguments": {"query": "internet"}})]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    state = await DagScheduler(dispatcher).execute_dag(_search_then_create_plan(), user_context=ctx)

    assert state.get_status("task_1") == "failed"
    assert state.get_status("task_2") == "blocked"
    assert len(mcp.calls) == 1


@pytest.mark.asyncio
async def test_search_timeout_blocks_conditional_ticket_creation() -> None:
    """Safety 4: MCP timeout on search_tickets never triggers create_ticket."""
    from support_agent_orchestrator.infrastructure.adapters.mcp_client import MCPConnectionError

    class _TimeoutMCPClient(_RecordingMCPClient):
        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ) -> MCPToolResult:
            self.calls.append((name, dict(arguments or {}), user_context, idempotency_key))
            raise MCPConnectionError("timed out")

    ctx = _customer_context()
    mcp = _TimeoutMCPClient({})
    triage_gen = _SequenceGenerator(
        [json.dumps({"tool_name": "search_tickets", "arguments": {"query": "internet"}})]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    state = await DagScheduler(dispatcher).execute_dag(_search_then_create_plan(), user_context=ctx)

    assert state.get_status("task_1") == "failed"
    assert state.get_status("task_2") == "blocked"
    assert len(mcp.calls) == 1


@pytest.mark.parametrize(
    "bad_data",
    ["not-a-list", {"wrong_key": []}, [123], None],
)
@pytest.mark.asyncio
async def test_malformed_search_result_fails_closed_without_creating_ticket(bad_data: Any) -> None:
    """Safety 5: Malformed search_tickets payloads fail closed and skip create_ticket."""
    ctx = _customer_context()
    mcp = _RecordingMCPClient(
        {
            "search_tickets": MCPToolResult(
                tool_name="search_tickets",
                success=True,
                data=bad_data,
            )
        }
    )
    triage_gen = _SequenceGenerator(
        [json.dumps({"tool_name": "search_tickets", "arguments": {"query": "internet"}})]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    state = await DagScheduler(dispatcher).execute_dag(_search_then_create_plan(), user_context=ctx)

    assert state.get_status("task_1") == "failed"
    assert state.get_status("task_2") == "blocked"
    assert len(mcp.calls) == 1


def test_missing_or_skipped_dependency_never_triggers_empty_output_creation() -> None:
    """Safety 6: Missing result or skipped upstream task never satisfies empty_output."""
    from support_agent_orchestrator.application.scheduler import _evaluate_task_condition
    from support_agent_orchestrator.domain.execution import (
        TaskResult,
        create_initial_execution_state,
        transition_task,
    )

    plan = _search_then_create_plan()
    task_2 = plan.tasks[1]
    initial = create_initial_execution_state(plan)
    outcome_missing, _ = _evaluate_task_condition(task_2, initial)
    assert outcome_missing == "error"

    skipped_state = transition_task(
        initial,
        "task_1",
        "skipped",
        result=TaskResult(task_id="task_1", status="skipped", summary="Skipped"),
    )
    outcome_skipped, _ = _evaluate_task_condition(task_2, skipped_state)
    assert outcome_skipped == "not_satisfied"


@pytest.mark.asyncio
async def test_unrelated_and_resolved_tickets_do_not_block_creation() -> None:
    """Safety 7 & 8: Unrelated open tickets and resolved matching tickets allow creation."""
    fixture_tickets = [
        {
            "id": "11111111-aaaa-4aaa-8aaa-111111111111",
            "title": "Billing refund question",
            "description": "Double charge on invoice",
            "status": "open",
            "customer_id": str(CUSTOMER_ID),
        },
        {
            "id": "22222222-bbbb-4bbb-8bbb-222222222222",
            "title": "Internet service not working",
            "description": "Old outage",
            "status": "resolved",
            "customer_id": str(CUSTOMER_ID),
        },
    ]

    class _FilteringMCPClient(_RecordingMCPClient):
        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ) -> MCPToolResult:
            args = dict(arguments or {})
            self.calls.append((name, args, user_context, idempotency_key))
            if name == "search_tickets":
                q = str(args.get("query") or "").lower()
                st = str(args.get("status") or "").lower()
                matched = [
                    t
                    for t in fixture_tickets
                    if (not q or q in t["title"].lower() or q in t["description"].lower())
                    and (not st or t["status"].lower() == st)
                ]
                return MCPToolResult(tool_name="search_tickets", success=True, data=matched)
            return self._handlers[name]

    ctx = _customer_context()
    mcp = _FilteringMCPClient(
        {
            "create_ticket": MCPToolResult(
                tool_name="create_ticket",
                success=True,
                data={
                    "id": CREATED_TICKET_ID,
                    "title": "Internet service not working",
                    "status": "open",
                    "priority": "high",
                    "customer_id": str(CUSTOMER_ID),
                },
            )
        }
    )
    triage_gen = _SequenceGenerator(
        [
            json.dumps(
                {
                    "tool_name": "search_tickets",
                    "arguments": {"query": "internet service", "status": "open"},
                }
            ),
            json.dumps(
                {
                    "tool_name": "create_ticket",
                    "arguments": {
                        "title": "Internet service not working",
                        "description": "Internet service is currently down.",
                        "category": "technical",
                        "priority": "high",
                    },
                }
            ),
        ]
    )
    dispatcher = SpecialistTaskDispatcher(triage=triage_gen, mcp_client=mcp)  # type: ignore[arg-type]
    state = await DagScheduler(dispatcher).execute_dag(_search_then_create_plan(), user_context=ctx)

    assert state.get_status("task_1") == "succeeded"
    assert state.get_status("task_2") == "succeeded"
    assert [c[0] for c in mcp.calls] == ["search_tickets", "create_ticket"]


@pytest.mark.asyncio
async def test_checkpoint_restoration_and_completed_creation_recovery() -> None:
    """Safety 9 & 10: Checkpoint round-trip preserves skipped/completed tasks on recovery."""
    from support_agent_orchestrator.graph.workflow import _coerce_dag_state
    from support_agent_orchestrator.infrastructure.checkpointing import create_checkpoint_serializer

    ctx = _customer_context()
    plan = _search_then_create_plan()
    serde = create_checkpoint_serializer()

    # Case 9: Skipped creation remains skipped after checkpoint serialization round-trip.
    mcp_found = _RecordingMCPClient(
        {
            "search_tickets": MCPToolResult(
                tool_name="search_tickets",
                success=True,
                data=[{"id": TICKET_ID, "title": "Internet down", "status": "open"}],
            )
        }
    )
    gen_found = _SequenceGenerator(
        [json.dumps({"tool_name": "search_tickets", "arguments": {"query": "internet"}})]
    )
    s_done = await DagScheduler(
        SpecialistTaskDispatcher(triage=gen_found, mcp_client=mcp_found)  # type: ignore[arg-type]
    ).execute_dag(plan, user_context=ctx)
    assert s_done.get_status("task_2") == "skipped"

    restored_state = _coerce_dag_state(serde.loads_typed(serde.dumps_typed(s_done)))
    mcp_noop = _RecordingMCPClient({})
    noop_dispatcher = SpecialistTaskDispatcher(triage=_SequenceGenerator([]), mcp_client=mcp_noop)  # type: ignore[arg-type]
    reloaded = await DagScheduler(noop_dispatcher).continue_dag(
        restored_state, user_context=ctx
    )
    assert reloaded.get_status("task_1") == "succeeded"
    assert reloaded.get_status("task_2") == "skipped"
    assert len(mcp_noop.calls) == 0

    # Case 10: Completed creation task is not repeated during recovery.
    mcp_created = _RecordingMCPClient(
        {
            "search_tickets": MCPToolResult(tool_name="search_tickets", success=True, data=[]),
            "create_ticket": MCPToolResult(
                tool_name="create_ticket",
                success=True,
                data={"id": CREATED_TICKET_ID, "title": "Internet down", "status": "open"},
            ),
        }
    )
    gen_created = _SequenceGenerator(
        [
            json.dumps({"tool_name": "search_tickets", "arguments": {"query": "internet"}}),
            json.dumps(
                {
                    "tool_name": "create_ticket",
                    "arguments": {
                        "title": "Internet down",
                        "description": "Internet service is down.",
                        "priority": "high",
                    },
                }
            ),
        ]
    )
    c_done = await DagScheduler(
        SpecialistTaskDispatcher(triage=gen_created, mcp_client=mcp_created)  # type: ignore[arg-type]
    ).execute_dag(plan, user_context=ctx)
    assert c_done.get_status("task_2") == "succeeded"

    restored_completed = _coerce_dag_state(serde.loads_typed(serde.dumps_typed(c_done)))
    recovered = await DagScheduler(noop_dispatcher).continue_dag(
        restored_completed, user_context=ctx
    )
    assert recovered.get_status("task_1") == "succeeded"
    assert recovered.get_status("task_2") == "succeeded"
    assert len(mcp_noop.calls) == 0
