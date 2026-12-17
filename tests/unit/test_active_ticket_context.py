"""Unit tests for Phase 1 active ticket context propagation across the Orchestrator."""

from __future__ import annotations

from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialist_executor import build_specialist_task_prompt
from support_agent_orchestrator.application.specialists import SpecialistNode
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import TaskResult
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import (
    PlannedTask,
    PlanProposal,
    ValidatedPlan,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
    EXECUTION_PLANNER_SYSTEM_PROMPT,
    _format_planning_prompt,
)
from support_agent_orchestrator.infrastructure.adapters.request_analyzer import (
    REQUEST_CLASSIFICATION_SYSTEM_PROMPT,
    _format_analysis_prompt,
)
from support_agent_orchestrator.infrastructure.adapters.supervisor_router import (
    _format_routing_prompt,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import RoutingInput

TICKET_A = "11111111-1111-4111-8111-111111111111"
TICKET_B = "22222222-2222-4222-8222-222222222222"


def _staff_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        org_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        customer_id=None,
        role="support_agent",
        permissions=("ticket.read:org", "ticket.write:org"),
        authorized_kb_tiers=("public", "internal"),
    )


class _RecordingAnalyzer:
    def __init__(self, analysis: RequestAnalysis) -> None:
        self.analysis = analysis
        self.received: list[RequestAnalysisInput] = []

    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        self.received.append(request)
        return self.analysis


class _RecordingPlanner:
    def __init__(self, proposal_factory: Any) -> None:
        self.proposal_factory = proposal_factory
        self.received: list[PlanningInput] = []

    async def plan(self, request: PlanningInput) -> PlanProposal:
        self.received.append(request)
        return self.proposal_factory(request)


class _RecordingExecutor:
    def __init__(self) -> None:
        self.received: list[SpecialistTaskRequest] = []

    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        self.received.append(request)
        return TaskResult(
            task_id=request.task_id,
            status="succeeded",
            summary=f"Retrieved details for {request.active_ticket_id or 'none'}",
            evidence=(),
        )


class _RecordingRouter:
    def __init__(self, destination: str = "triage") -> None:
        self.destination = destination
        self.received: list[RoutingInput] = []

    async def route(self, routing_input: RoutingInput) -> object:
        self.received.append(routing_input)
        return self.destination


class _RecordingGenerator:
    def __init__(self, response: str = "Ticket summary ready.") -> None:
        self.response = response
        self.received: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> object:
        self.received.append(request)
        return self.response


class _FakeSynthesizer:
    async def synthesize(self, outcome: Any, **kwargs: Any) -> str:
        return " | ".join(t.summary for t in outcome.task_outcomes)


def _make_graph(
    *,
    analyzer: Any,
    planner: Any,
    scheduler: DagScheduler,
    router: Any = None,
    triage_gen: Any = None,
    conv_gen: Any = None,
) -> Any:
    return build_orchestration_graph(
        router or _RecordingRouter(),
        analyzer=analyzer,
        planning_service=PlanningService(planner),
        conversational_generator=conv_gen or _RecordingGenerator(),
        specialists={
            "triage": SpecialistNode("triage", triage_gen or _RecordingGenerator()),
            "knowledge": SpecialistNode("knowledge", _RecordingGenerator()),
            "billing": SpecialistNode("billing", _RecordingGenerator()),
        },
        dag_scheduler=scheduler,
        response_synthesizer=_FakeSynthesizer(),
    )


@pytest.mark.asyncio
async def test_active_ticket_reaches_analyzer_planner_and_deep_dag_specialist() -> None:
    analyzer = _RecordingAnalyzer(
        RequestAnalysis(
            mode="deep",
            intent="general_support",
            requested_outcomes=("Summarize the active ticket and suggest next steps.",),
            required_specialists=("triage",),
        )
    )

    def _plan(planning_input: PlanningInput) -> PlanProposal:
        assert planning_input.request.active_ticket_id == TICKET_A
        return PlanProposal(
            disposition="ready",
            tasks=(
                PlannedTask(
                    task_id="task_1",
                    specialist="triage",
                    objective=(
                        f"Call get_ticket_details for ticket "
                        f"{planning_input.request.active_ticket_id}"
                    ),
                    expected_outputs=("Summary and next steps",),
                ),
            ),
        )

    planner = _RecordingPlanner(_plan)
    executor = _RecordingExecutor()
    scheduler = DagScheduler(executor)

    graph = _make_graph(
        analyzer=analyzer,
        planner=planner,
        scheduler=scheduler,
    )

    graph_input = create_internal_graph_input(
        user_context=_staff_context(),
        messages=[HumanMessage(content="Summarize this customer ticket and suggest next steps.")],
        conversation_channel="copilot",
        ticket_id=TICKET_A,
    )
    result = await graph.ainvoke(graph_input)

    assert len(analyzer.received) == 1
    assert analyzer.received[0].active_ticket_id == TICKET_A
    assert len(planner.received) == 1
    assert planner.received[0].request.active_ticket_id == TICKET_A
    assert len(executor.received) == 1
    assert executor.received[0].active_ticket_id == TICKET_A
    assert TICKET_A in result.state["messages"][-1].content


@pytest.mark.asyncio
async def test_active_ticket_reaches_supervisor_and_quick_specialist() -> None:
    analyzer = _RecordingAnalyzer(
        RequestAnalysis(
            mode="quick",
            intent="general_support",
            requested_outcomes=("Summarize the active ticket.",),
            required_specialists=("triage",),
        )
    )
    router = _RecordingRouter("triage")
    generator = _RecordingGenerator("Summary for active ticket.")

    graph = _make_graph(
        analyzer=analyzer,
        planner=_RecordingPlanner(lambda _: PlanProposal(disposition="unsupported")),
        scheduler=DagScheduler(_RecordingExecutor()),
        router=router,
        triage_gen=generator,
    )

    graph_input = create_internal_graph_input(
        user_context=_staff_context(),
        messages=[HumanMessage(content="Summarize this ticket.")],
        conversation_channel="copilot",
        ticket_id=TICKET_A,
    )
    result = await graph.ainvoke(graph_input)

    assert len(router.received) == 1
    assert router.received[0].active_ticket_id == TICKET_A
    assert len(generator.received) == 1
    assert TICKET_A in generator.received[0].system_instruction
    assert "get_ticket_details" in generator.received[0].system_instruction
    assert isinstance(result.state["messages"][-1], AIMessage)


@pytest.mark.asyncio
async def test_general_unrelated_question_does_not_trigger_ticket_lookup() -> None:
    analyzer = _RecordingAnalyzer(
        RequestAnalysis(
            mode="conversational",
            intent="general_support",
            requested_outcomes=("Explain how refunds work.",),
            required_specialists=(),
        )
    )
    executor = _RecordingExecutor()
    conv_gen = _RecordingGenerator("Refunds are processed back to the original payment method.")

    graph = _make_graph(
        analyzer=analyzer,
        planner=_RecordingPlanner(lambda _: PlanProposal(disposition="unsupported")),
        scheduler=DagScheduler(executor),
        conv_gen=conv_gen,
    )

    graph_input = create_internal_graph_input(
        user_context=_staff_context(),
        messages=[HumanMessage(content="Explain how refunds work.")],
        conversation_channel="copilot",
        ticket_id=TICKET_A,
    )
    result = await graph.ainvoke(graph_input)

    assert len(executor.received) == 0
    assert "original payment method" in result.state["messages"][-1].content


@pytest.mark.asyncio
async def test_missing_active_ticket_context_allows_clarification_when_needed() -> None:
    analyzer = _RecordingAnalyzer(
        RequestAnalysis(
            mode="deep",
            intent="general_support",
            requested_outcomes=("Summarize the ticket.",),
            required_specialists=("triage",),
        )
    )

    def _plan(planning_input: PlanningInput) -> PlanProposal:
        assert planning_input.request.active_ticket_id is None
        return PlanProposal(
            disposition="clarification_required",
            clarification_question="Which ticket ID would you like me to summarize?",
        )

    graph = _make_graph(
        analyzer=analyzer,
        planner=_RecordingPlanner(_plan),
        scheduler=DagScheduler(_RecordingExecutor()),
    )

    graph_input = create_internal_graph_input(
        user_context=_staff_context(),
        messages=[HumanMessage(content="Summarize this ticket.")],
        conversation_channel="copilot",
        ticket_id=None,
    )
    result = await graph.ainvoke(graph_input)
    assert result.state["messages"][-1].content == "Which ticket ID would you like me to summarize?"


def test_prompts_include_active_ticket_precedence_and_non_interference_rules() -> None:
    analysis_input = RequestAnalysisInput(
        current_request=f"Check ticket {TICKET_B} instead of this ticket",
        active_ticket_id=TICKET_A,
    )
    analysis_prompt = _format_analysis_prompt(analysis_input)
    assert TICKET_A in analysis_prompt
    assert (
        "Explicit ticket IDs mentioned in the user request take precedence"
        in REQUEST_CLASSIFICATION_SYSTEM_PROMPT
    )
    assert (
        "Do NOT force the Active UI ticket ID into unrelated general concept questions"
        in REQUEST_CLASSIFICATION_SYSTEM_PROMPT
    )

    planning_prompt = _format_planning_prompt(
        PlanningInput(
            analysis=RequestAnalysis(
                mode="deep",
                intent="general_support",
                requested_outcomes=("Summarize ticket",),
                required_specialists=("triage",),
            ),
            request=analysis_input,
        )
    )
    assert TICKET_A in planning_prompt
    assert (
        "Explicit ticket IDs in the user's latest message take precedence"
        in EXECUTION_PLANNER_SYSTEM_PROMPT
    )
    assert "get_ticket_details" in EXECUTION_PLANNER_SYSTEM_PROMPT

    routing_prompt = _format_routing_prompt(
        RoutingInput(messages=(), active_ticket_id=TICKET_A)
    )
    assert TICKET_A in routing_prompt

    task_prompt = build_specialist_task_prompt(
        SpecialistTaskRequest(
            task_id="task_1",
            specialist="triage",
            objective="Summarize this ticket",
            expected_outputs=("Ticket summary",),
            active_ticket_id=TICKET_A,
        )
    )
    assert TICKET_A in task_prompt
    assert "get_ticket_details" in task_prompt


@pytest.mark.asyncio
async def test_dag_resume_preserves_active_ticket_id_for_downstream_tasks() -> None:
    executor = _RecordingExecutor()
    scheduler = DagScheduler(executor)
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Check ticket",
                expected_outputs=("Status",),
            ),
        )
    )
    state = await scheduler.execute_dag(
        plan, user_context=_staff_context(), active_ticket_id=TICKET_A
    )
    assert state.is_terminal
    assert executor.received[0].active_ticket_id == TICKET_A
