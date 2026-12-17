import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from support_agent_orchestrator.application.planning import (
    UNSUPPORTED_PLANNING_MESSAGE,
    InvalidPlanProposalError,
    PlannerProviderError,
    PlanningService,
    PlanValidationError,
)
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import (
    MAX_SPECIALIST_CONTEXT_CHARACTERS,
    MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS,
    MAX_SPECIALIST_CONTEXT_MESSAGES,
    SPECIALIST_CONTEXT_TRUNCATION_MARKER,
    build_specialist_nodes,
)
from support_agent_orchestrator.application.supervisor import InvalidTrustedContextError
from support_agent_orchestrator.domain.execution import EvidenceRef, TaskResult
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import PlannedTask, PlanProposal, ValidatedPlan
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import (
    AsyncOnlyGraphError,
    build_orchestration_graph,
)
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.execution import (
    SpecialistTaskExecutor,
    SpecialistTaskRequest,
)
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import RoutingInput


class Router:
    def __init__(self, destination):
        self.destination = destination
        self.calls = 0

    async def route(self, request: RoutingInput):
        self.calls += 1
        return self.destination


class Analyzer:
    def __init__(self, mode: str = "quick") -> None:
        self.mode = mode
        self.calls = 0
        self.received: RequestAnalysisInput | None = None

    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        self.calls += 1
        self.received = request
        return RequestAnalysis(
            mode=self.mode, intent="general_support", requested_outcomes=("Answer",)
        )


class FakePlanner:
    def __init__(self, result: object | None = None) -> None:
        self.result = result or PlanProposal(disposition="unsupported")
        self.calls = 0
        self.received: PlanningInput | None = None

    async def plan(self, request: PlanningInput) -> PlanProposal:
        self.calls += 1
        self.received = request
        if isinstance(self.result, BaseException):
            raise self.result
        return self.result  # type: ignore[return-value]


class TrackingPlanningService(PlanningService):
    def __init__(self, planner: FakePlanner) -> None:
        super().__init__(planner)
        self.calls = 0

    async def plan(self, planning_input: PlanningInput):
        self.calls += 1
        return await super().plan(planning_input)


class Generator:
    def __init__(self, text):
        self.text = text
        self.calls = 0
        self.received: GenerationRequest | None = None

    async def generate(self, request: GenerationRequest):
        self.calls += 1
        self.received = request
        return self.text


class ToolGenerator:
    def __init__(self) -> None:
        self.calls = 0

    async def generate(self, request: GenerationRequest):
        self.calls += 1
        return {
            "tool_name": "get_ticket_details",
            "arguments": {"ticket_id": "769a2504-7c6c-5950-88f9-6382cfeafd12"},
        }


class ToolExecutor:
    def __init__(self) -> None:
        self.calls: list[SpecialistTaskRequest] = []

    async def execute_tool_decision(
        self,
        request: SpecialistTaskRequest,
        tool_name: str,
        arguments: dict[str, object],
    ) -> TaskResult:
        self.calls.append(request)
        assert tool_name == "get_ticket_details"
        assert arguments["ticket_id"] == "769a2504-7c6c-5950-88f9-6382cfeafd12"
        return TaskResult(
            task_id=request.task_id,
            status="succeeded",
            summary="Ticket 769a2504-7c6c-5950-88f9-6382cfeafd12 is open.",
            evidence=(
                EvidenceRef(
                    source_type="ticket",
                    identifier="769a2504-7c6c-5950-88f9-6382cfeafd12",
                    summary="Ticket is open.",
                ),
            ),
        )


def specialist_set():
    return build_specialist_nodes(
        triage=Generator("t"), knowledge=Generator("k"), billing=Generator("b")
    )


@pytest.mark.asyncio
async def test_specialist_context_filters_roles_preserves_order_and_sanitizes(
    trusted_context,
) -> None:
    generator = Generator("Answer")
    nodes = build_specialist_nodes(
        triage=generator, knowledge=Generator("k"), billing=Generator("b")
    )
    node = nodes["triage"]
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[
            SystemMessage(content="System-only"),
            HumanMessage(content="Earlier password=private-value"),
            ToolMessage(content="Tool-only", tool_call_id="tool-1"),
            AIMessage(content="Earlier assistant response"),
            HumanMessage(content="Current request"),
        ],
    ).to_state()
    state["active_agent"] = "triage"

    await node(state)

    assert generator.received is not None
    messages = generator.received.messages
    assert [message.role for message in messages] == ["human", "ai", "human"]
    assert [message.content for message in messages] == [
        "Earlier password=[REDACTED_CREDENTIAL]",
        "Earlier assistant response",
        "Current request",
    ]
    assert sum(message.content == "Current request" for message in messages) == 1
    assert "private-value" not in repr(messages)
    assert "System-only" not in repr(messages)
    assert "Tool-only" not in repr(messages)


@pytest.mark.asyncio
async def test_specialist_context_enforces_count_and_character_bounds(trusted_context) -> None:
    generator = Generator("Answer")
    nodes = build_specialist_nodes(
        triage=generator, knowledge=Generator("k"), billing=Generator("b")
    )
    node = nodes["triage"]
    prior = [
        HumanMessage(content=f"turn-{index}:" + "x" * (2_000 - len(f"turn-{index}:")))
        for index in range(12)
    ]
    current = HumanMessage(content="c" * 4_000)
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[*prior, current],
    ).to_state()
    state["active_agent"] = "triage"

    await node(state)

    assert generator.received is not None
    messages = generator.received.messages
    prior_messages = messages[:-1]
    assert len(messages) == 6
    assert len(prior_messages) <= 10
    assert all(len(message.content) <= 2_000 for message in prior_messages)
    assert sum(len(message.content) for message in prior_messages) == 10_000
    assert all(
        message.content.startswith(f"turn-{index}:")
        for message, index in zip(prior_messages, range(7, 12), strict=True)
    )
    assert messages[-1].role == "human"
    assert messages[-1].content == "c" * 4_000
    assert sum(message.content == current.content for message in messages) == 1


@pytest.mark.asyncio
async def test_specialist_context_marks_per_message_truncation_and_preserves_boundary(
    trusted_context,
) -> None:
    generator = Generator("Answer")
    node = build_specialist_nodes(
        triage=generator, knowledge=Generator("k"), billing=Generator("b")
    )["triage"]
    exact_boundary = "e" * MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS
    oversized = "prefix-" + "x" * MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[
            HumanMessage(content=exact_boundary),
            AIMessage(content=oversized),
            HumanMessage(content="Current"),
        ],
    ).to_state()
    state["active_agent"] = "triage"

    await node(state)

    assert generator.received is not None
    prior = generator.received.messages[:-1]
    assert len(prior[0].content) == MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS
    assert not prior[0].content.startswith(SPECIALIST_CONTEXT_TRUNCATION_MARKER)
    assert prior[1].content.startswith(SPECIALIST_CONTEXT_TRUNCATION_MARKER)
    assert len(prior[1].content) == MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS
    assert prior[1].content.endswith("x" * 100)
    assert generator.received.messages[-1].content == "Current"


@pytest.mark.asyncio
async def test_specialist_context_marks_total_budget_truncation_and_preserves_all_limits(
    trusted_context,
) -> None:
    generator = Generator("Answer")
    node = build_specialist_nodes(
        triage=generator, knowledge=Generator("k"), billing=Generator("b")
    )["triage"]
    messages = [HumanMessage(content="o" * 1_800)]
    messages.extend(AIMessage(content="r" * 1_500) for _ in range(6))
    messages.append(HumanMessage(content="Current request"))
    state = create_internal_graph_input(user_context=trusted_context, messages=messages).to_state()
    state["active_agent"] = "triage"

    await node(state)

    assert generator.received is not None
    prepared = generator.received.messages
    prior = prepared[:-1]
    assert len(prior) <= MAX_SPECIALIST_CONTEXT_MESSAGES
    assert sum(len(message.content) for message in prior) == MAX_SPECIALIST_CONTEXT_CHARACTERS
    assert all(
        len(message.content) <= MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS for message in prior
    )
    assert prior[0].content.startswith(SPECIALIST_CONTEXT_TRUNCATION_MARKER)
    assert len(prior[0].content) == 1_000
    assert prepared[-1].content == "Current request"
    assert sum(message.content == "Current request" for message in prepared) == 1


@pytest.mark.asyncio
async def test_specialist_context_keeps_latest_message_count_in_chronological_order(
    trusted_context,
) -> None:
    generator = Generator("Answer")
    node = build_specialist_nodes(
        triage=generator, knowledge=Generator("k"), billing=Generator("b")
    )["triage"]
    state = create_internal_graph_input(
        user_context=trusted_context,
        messages=[
            *(
                HumanMessage(content=f"prior-{index}")
                for index in range(MAX_SPECIALIST_CONTEXT_MESSAGES + 2)
            ),
            HumanMessage(content="Current"),
        ],
    ).to_state()
    state["active_agent"] = "triage"

    await node(state)

    assert generator.received is not None
    prepared = generator.received.messages
    assert [message.content for message in prepared] == [
        *(f"prior-{index}" for index in range(2, MAX_SPECIALIST_CONTEXT_MESSAGES + 2)),
        "Current",
    ]
    assert len(prepared) == MAX_SPECIALIST_CONTEXT_MESSAGES + 1


def unused_planning_service() -> PlanningService:
    return PlanningService(FakePlanner())


class UnusedTaskExecutor(SpecialistTaskExecutor):
    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        raise AssertionError("DAG scheduler must not execute tasks for this test")


def unused_dag_scheduler() -> DagScheduler:
    return DagScheduler(UnusedTaskExecutor())


def make_test_dag_scheduler() -> DagScheduler:
    dispatcher = SpecialistTaskDispatcher(
        triage=Generator("triage task result"),
        knowledge=Generator("knowledge task result"),
        billing=Generator("billing task result"),
    )
    return DagScheduler(executor=dispatcher)


@pytest.mark.asyncio
async def test_conversational_route_uses_only_current_request_and_skips_support_nodes(
    trusted_context,
) -> None:
    analyzer = Analyzer("conversational")
    router = Router("triage")
    specialists = specialist_set()
    planner = FakePlanner()
    planning_service = TrackingPlanningService(planner)
    conversational_generator = Generator("Hello! I can help with support questions.")
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=conversational_generator,
        specialists=specialists,
        dag_scheduler=unused_dag_scheduler(),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(
            user_context=trusted_context,
            messages=[
                HumanMessage(content="Earlier private conversation"),
                AIMessage(content="Earlier response"),
                HumanMessage(content="Hi api_key=private-value"),
            ],
        )
    )

    assert result.disposition == "conversational"
    assert result.plan is None
    assert result.clarification_question is None
    assert result.state["active_agent"] is None
    assert result.state["messages"][-1].content == "Hello! I can help with support questions."
    assert analyzer.calls == 1
    assert conversational_generator.calls == 1
    assert conversational_generator.received is not None
    assert len(conversational_generator.received.messages) == 1
    assert conversational_generator.received.messages[0].content.startswith("Hi ")
    assert "Earlier" not in repr(conversational_generator.received)
    assert "private-value" not in repr(conversational_generator.received)
    assert router.calls == planner.calls == planning_service.calls == 0
    assert sum(node._generator.calls for node in specialists.values()) == 0
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode,destination,text",
    [
        ("quick", "triage", "t"),
        ("quick", "knowledge", "k"),
        ("quick", "billing", "b"),
        ("context", "triage", "t"),
        ("context", "knowledge", "k"),
        ("context", "billing", "b"),
    ],
)
async def test_graph_routes_one_specialist_to_end(
    trusted_context, user_message, mode, destination, text
) -> None:
    analyzer = Analyzer(mode)
    router = Router(destination)
    specialists = specialist_set()
    planner = FakePlanner()
    planning_service = TrackingPlanningService(planner)
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=unused_dag_scheduler(),
    )
    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == mode
    assert result.plan is None
    assert result.clarification_question is None
    assert result.state["active_agent"] == destination
    assert result.state["messages"][-1].content == text
    assert len(result.state["messages"]) == 2
    assert analyzer.calls == 1
    assert planning_service.calls == 0
    assert planner.calls == 0
    assert router.calls == 1
    assert sum(node._generator.calls for node in specialists.values()) == 1
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["quick", "context"])
async def test_graph_dispatches_structured_tool_decision_from_quick_or_context(
    trusted_context,
    user_message,
    mode,
) -> None:
    analyzer = Analyzer(mode)
    router = Router("triage")
    tool_generator = ToolGenerator()
    tool_executor = ToolExecutor()
    specialists = build_specialist_nodes(
        triage=tool_generator,
        knowledge=Generator("k"),
        billing=Generator("b"),
        task_executor=tool_executor,
    )
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=TrackingPlanningService(FakePlanner()),
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=unused_dag_scheduler(),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(
            user_context=trusted_context,
            messages=[user_message],
        )
    )

    assert result.disposition == mode
    assert len(tool_executor.calls) == 1
    assert tool_executor.calls[0].specialist == "triage"
    assert "769a2504-7c6c-5950-88f9-6382cfeafd12" in result.state["messages"][-1].content
    assert "[ticket:769a2504-7c6c-5950-88f9-6382cfeafd12]" in result.state["messages"][-1].content
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}


@pytest.mark.asyncio
async def test_deep_request_ends_without_supervisor_or_specialist(
    trusted_context, user_message
) -> None:
    router = Router("triage")
    analyzer = Analyzer("deep")
    specialists = specialist_set()
    planner = FakePlanner()
    planning_service = TrackingPlanningService(planner)
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=unused_dag_scheduler(),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "unsupported"
    assert result.plan is None
    assert result.clarification_question is None
    assert result.state["messages"][-1].content == UNSUPPORTED_PLANNING_MESSAGE
    assert result.state["active_agent"] is None
    assert analyzer.calls == 1
    assert planning_service.calls == 1
    assert planner.calls == 1
    assert router.calls == 0
    assert sum(node._generator.calls for node in specialists.values()) == 0
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}
    assert planner.received is not None
    assert planner.received.request is analyzer.received


@pytest.mark.asyncio
async def test_deep_ready_returns_validated_plan_only(trusted_context, user_message) -> None:
    proposal = PlanProposal(
        disposition="ready",
        tasks=(
            PlannedTask(
                task_id="task-1",
                specialist="knowledge",
                objective="Find the applicable support policy",
                expected_outputs=("Policy summary",),
            ),
        ),
    )
    analyzer = Analyzer("deep")
    router = Router("triage")
    specialists = specialist_set()
    planner = FakePlanner(proposal)
    planning_service = TrackingPlanningService(planner)
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=make_test_dag_scheduler(),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "ready"
    assert isinstance(result.plan, ValidatedPlan)
    assert result.plan.tasks[0].task_id == "task-1"
    assert result.dag_execution is not None
    assert result.dag_execution.is_terminal is True
    assert result.dag_execution.plan == result.plan
    assert result.dag_execution.task_statuses["task-1"] == "succeeded"
    assert result.dag_execution.task_results["task-1"].summary == "knowledge task result"
    assert len(result.state["messages"]) == 2
    assert result.state["messages"][0].content == user_message.content
    assert isinstance(result.state["messages"][-1], AIMessage)
    assert "completed your request" in result.state["messages"][-1].content
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "completed"
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}
    assert analyzer.calls == planner.calls == planning_service.calls == 1
    assert router.calls == 0
    assert sum(node._generator.calls for node in specialists.values()) == 0


@pytest.mark.asyncio
async def test_deep_partial_failure_preserves_independent_branches_and_blocks_dependents(
    trusted_context, user_message
) -> None:
    # Valid multi-branch DAG plan:
    # task-root-1 (knowledge, succeeds) -> task-dep-1 (knowledge, succeeds)
    # task-root-2 (billing, fails with provider error) -> task-dep-2 (triage, blocked)
    proposal = PlanProposal(
        disposition="ready",
        tasks=(
            PlannedTask(
                task_id="task-root-1",
                specialist="knowledge",
                objective="Retrieve applicable support policy",
                expected_outputs=("Policy summary",),
            ),
            PlannedTask(
                task_id="task-root-2",
                specialist="billing",
                objective="Fetch account subscription status",
                expected_outputs=("Subscription data",),
            ),
            PlannedTask(
                task_id="task-dep-1",
                specialist="knowledge",
                objective="Analyze policy clauses",
                expected_outputs=("Detailed analysis",),
                depends_on=("task-root-1",),
            ),
            PlannedTask(
                task_id="task-dep-2",
                specialist="triage",
                objective="Perform billing-dependent triage action",
                expected_outputs=("Triage verdict",),
                depends_on=("task-root-2",),
            ),
        ),
    )

    class FailingBillingGenerator(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> str:
            raise RuntimeError("Billing provider service unavailable")

    # Real SpecialistTaskDispatcher with failing billing specialist
    dispatcher = SpecialistTaskDispatcher(
        triage=Generator("triage task result"),
        knowledge=Generator("knowledge task result"),
        billing=FailingBillingGenerator(),
    )
    # Real DagScheduler using the real dispatcher
    dag_scheduler = DagScheduler(executor=dispatcher, max_concurrency=4)

    analyzer = Analyzer("deep")
    router = Router("triage")
    specialists = specialist_set()
    planner = FakePlanner(proposal)
    planning_service = TrackingPlanningService(planner)

    # Actual OrchestrationGraph built with real scheduler
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=dag_scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    # 1. WorkflowResult disposition remains ready because DAG execution completed to terminal state
    assert result.disposition == "ready"
    assert isinstance(result.plan, ValidatedPlan)
    assert len(result.plan.tasks) == 4

    # 2. Terminal DAG execution state is attached and valid
    assert result.dag_execution is not None
    assert result.dag_execution.is_terminal is True
    assert result.dag_execution.plan == result.plan

    # 3. Failed task and its safe error code are recorded
    assert result.dag_execution.task_statuses["task-root-2"] == "failed"
    task_2_res = result.dag_execution.task_results["task-root-2"]
    assert task_2_res.status == "failed"
    assert task_2_res.safe_error_code == "PROVIDER_FAILURE"
    assert task_2_res.summary == "Specialist provider failed to generate response"

    # 4. Successful independent tasks and their results are recorded
    assert result.dag_execution.task_statuses["task-root-1"] == "succeeded"
    assert result.dag_execution.task_results["task-root-1"].status == "succeeded"
    assert result.dag_execution.task_results["task-root-1"].summary == "knowledge task result"

    assert result.dag_execution.task_statuses["task-dep-1"] == "succeeded"
    assert result.dag_execution.task_results["task-dep-1"].status == "succeeded"
    assert result.dag_execution.task_results["task-dep-1"].summary == "knowledge task result"

    # 5. Dependent task of failed task is marked blocked with correct direct blocker
    assert result.dag_execution.task_statuses["task-dep-2"] == "blocked"
    task_dep_2_res = result.dag_execution.task_results["task-dep-2"]
    assert task_dep_2_res.status == "blocked"
    assert task_dep_2_res.blocked_by == ("task-root-2",)

    # 6. Public AgentState contains exactly the 4 allowed fields (no private state leaks)
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}
    assert len(result.state["messages"]) == 2
    assert result.state["messages"][0].content == user_message.content
    assert isinstance(result.state["messages"][-1], AIMessage)
    assert "partially complete your request" in result.state["messages"][-1].content
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "partial_failure"

    # 7. Conversational specialist nodes were not called (bypassed for DAG execution)
    assert sum(node._generator.calls for node in specialists.values()) == 0
    assert router.calls == 0


@pytest.mark.asyncio
async def test_deep_clarification_returns_question_without_plan_or_execution(
    trusted_context, user_message
) -> None:
    question = "Which ticket should I investigate?"
    analyzer = Analyzer("deep")
    router = Router("triage")
    specialists = specialist_set()
    planner = FakePlanner(
        PlanProposal(disposition="clarification_required", clarification_question=question)
    )
    planning_service = TrackingPlanningService(planner)
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=unused_dag_scheduler(),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "clarification_required"
    assert result.clarification_question == question
    assert result.plan is None
    assert len(result.state["messages"]) == 2
    assert result.state["messages"][-1].content == question
    assert analyzer.calls == planner.calls == planning_service.calls == 1
    assert router.calls == 0
    assert sum(node._generator.calls for node in specialists.values()) == 0


@pytest.mark.asyncio
async def test_planning_failures_do_not_fall_back_to_supervisor(
    trusted_context, user_message
) -> None:
    analyzer = Analyzer("deep")
    router = Router("triage")
    specialists = specialist_set()
    planner = FakePlanner(RuntimeError("provider-secret"))
    planning_service = TrackingPlanningService(planner)
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=unused_dag_scheduler(),
    )

    with pytest.raises(PlannerProviderError) as error:
        await graph.ainvoke(
            create_internal_graph_input(user_context=trusted_context, messages=[user_message])
        )

    assert str(error.value) == "The planning provider failed"
    assert "provider-secret" not in str(error.value)
    assert analyzer.calls == planner.calls == planning_service.calls == 1
    assert router.calls == 0
    assert sum(node._generator.calls for node in specialists.values()) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "planner_result,expected_error",
    [
        ({"disposition": "unsupported", "planner_message": "private"}, InvalidPlanProposalError),
        (
            PlanProposal(
                disposition="ready",
                tasks=(
                    PlannedTask(
                        task_id="task-1",
                        specialist="triage",
                        objective="Review the support request",
                        expected_outputs=("Summary",),
                        depends_on=("missing-task",),
                    ),
                ),
            ),
            PlanValidationError,
        ),
    ],
)
async def test_invalid_planning_output_never_reaches_supervisor(
    trusted_context, user_message, planner_result, expected_error
) -> None:
    analyzer = Analyzer("deep")
    router = Router("triage")
    specialists = specialist_set()
    planner = FakePlanner(planner_result)
    planning_service = TrackingPlanningService(planner)
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=planning_service,
        conversational_generator=Generator("conversation"),
        specialists=specialists,
        dag_scheduler=unused_dag_scheduler(),
    )

    with pytest.raises(expected_error):
        await graph.ainvoke(
            create_internal_graph_input(user_context=trusted_context, messages=[user_message])
        )

    assert analyzer.calls == planner.calls == planning_service.calls == 1
    assert router.calls == 0
    assert sum(node._generator.calls for node in specialists.values()) == 0


@pytest.mark.asyncio
async def test_async_graph_rejects_plain_input(trusted_context, user_message) -> None:
    graph = build_orchestration_graph(
        Router("triage"),
        analyzer=Analyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=Generator("conversation"),
        specialists=specialist_set(),
        dag_scheduler=unused_dag_scheduler(),
    )

    with pytest.raises(TypeError, match="internal graph input"):
        await graph.ainvoke({})  # type: ignore[arg-type]


def test_specialist_graph_sync_error_is_application_level(trusted_context, user_message) -> None:
    router = Router("triage")
    analyzer = Analyzer()
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=unused_planning_service(),
        conversational_generator=Generator("conversation"),
        specialists=specialist_set(),
        dag_scheduler=unused_dag_scheduler(),
    )

    with pytest.raises(AsyncOnlyGraphError, match="use ainvoke"):
        graph.invoke(
            create_internal_graph_input(user_context=trusted_context, messages=[user_message])
        )
    assert router.calls == 0
    assert analyzer.calls == 0


@pytest.mark.asyncio
async def test_graph_maps_invalid_context_to_safe_error(trusted_context, user_message) -> None:
    analyzer = Analyzer()
    graph = build_orchestration_graph(
        Router("triage"),
        analyzer=analyzer,
        planning_service=unused_planning_service(),
        conversational_generator=Generator("conversation"),
        specialists=specialist_set(),
        dag_scheduler=unused_dag_scheduler(),
    )
    graph_input = create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    object.__setattr__(graph_input, "user_context", None)

    with pytest.raises(InvalidTrustedContextError, match="validated trusted"):
        await graph.ainvoke(graph_input)
    assert analyzer.calls == 0


def test_graph_requires_specialist_nodes() -> None:
    with pytest.raises(TypeError, match="specialists"):
        build_orchestration_graph(
            Router("triage"),
            analyzer=Analyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=Generator("unused"),
            dag_scheduler=unused_dag_scheduler(),
        )  # type: ignore[call-arg]


@pytest.mark.parametrize("mapping", [{}, {"triage": object(), "knowledge": object()}])
def test_graph_rejects_empty_or_incomplete_specialist_mapping(mapping) -> None:
    with pytest.raises(ValueError, match="Specialist mapping"):
        build_orchestration_graph(
            Router("triage"),
            analyzer=Analyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=Generator("unused"),
            specialists=mapping,
            dag_scheduler=unused_dag_scheduler(),
        )


def test_graph_rejects_non_specialist_mapping_value() -> None:
    with pytest.raises(TypeError, match="SpecialistNode"):
        build_orchestration_graph(
            Router("triage"),
            analyzer=Analyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=Generator("unused"),
            specialists={"triage": object(), "knowledge": object(), "billing": object()},
            dag_scheduler=unused_dag_scheduler(),
        )


def test_graph_rejects_specialist_nodes_under_the_wrong_identity() -> None:
    specialists = specialist_set()
    specialists["triage"], specialists["knowledge"] = (
        specialists["knowledge"],
        specialists["triage"],
    )

    with pytest.raises(ValueError, match="match its specialist mapping key"):
        build_orchestration_graph(
            Router("triage"),
            analyzer=Analyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=Generator("unused"),
            specialists=specialists,
            dag_scheduler=unused_dag_scheduler(),
        )


def test_graph_requires_explicit_planning_service() -> None:
    with pytest.raises(TypeError, match="planning_service"):
        build_orchestration_graph(
            Router("triage"),
            analyzer=Analyzer(),
            conversational_generator=Generator("unused"),
            specialists=specialist_set(),
            dag_scheduler=unused_dag_scheduler(),
        )  # type: ignore[call-arg]


def test_graph_requires_explicit_dag_scheduler() -> None:
    with pytest.raises(TypeError, match="dag_scheduler"):
        build_orchestration_graph(
            Router("triage"),
            analyzer=Analyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=Generator("unused"),
            specialists=specialist_set(),
        )  # type: ignore[call-arg]


def test_graph_rejects_non_dag_scheduler() -> None:
    with pytest.raises(TypeError, match="dag_scheduler must be a DagScheduler instance"):
        build_orchestration_graph(
            Router("triage"),
            analyzer=Analyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=Generator("unused"),
            specialists=specialist_set(),
            dag_scheduler=object(),  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_deep_diamond_dag_full_success_end_to_end(trusted_context, user_message) -> None:
    # A -> B, C -> D diamond DAG
    proposal = PlanProposal(
        disposition="ready",
        tasks=(
            PlannedTask(
                task_id="A",
                specialist="knowledge",
                objective="Retrieve base facts",
                expected_outputs=("Base facts",),
            ),
            PlannedTask(
                task_id="B",
                specialist="knowledge",
                objective="Branch 1 policy check",
                expected_outputs=("Policy 1",),
                depends_on=("A",),
            ),
            PlannedTask(
                task_id="C",
                specialist="knowledge",
                objective="Branch 2 policy check",
                expected_outputs=("Policy 2",),
                depends_on=("A",),
            ),
            PlannedTask(
                task_id="D",
                specialist="billing",
                objective="Synthesize policies into refund guidance",
                expected_outputs=("Guidance",),
                depends_on=("B", "C"),
            ),
        ),
    )

    class FastGenerator(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> object:
            return "Task completed with verified result."

    dispatcher = SpecialistTaskDispatcher(
        generators={"knowledge": FastGenerator(), "billing": FastGenerator()}
    )
    scheduler = DagScheduler(dispatcher)

    graph = build_orchestration_graph(
        Router("triage"),
        analyzer=Analyzer("deep"),
        planning_service=TrackingPlanningService(FakePlanner(proposal)),
        conversational_generator=Generator("conversation"),
        specialists=specialist_set(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "ready"
    assert result.dag_execution is not None
    assert result.dag_execution.is_terminal is True
    assert all(status == "succeeded" for status in result.dag_execution.task_statuses.values())

    # Aggregated outcome disposition
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "completed"
    assert len(result.aggregated_outcome.task_outcomes) == 4

    # Exactly 4 public state fields, exactly 1 final response appended
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}
    assert len(result.state["messages"]) == 2
    assert "I have completed your request:" in result.state["messages"][-1].content


@pytest.mark.asyncio
async def test_deep_diamond_dag_total_failure_end_to_end(trusted_context, user_message) -> None:
    # A fails -> B and C blocked -> D blocked
    proposal = PlanProposal(
        disposition="ready",
        tasks=(
            PlannedTask(
                task_id="A",
                specialist="knowledge",
                objective="Retrieve base facts",
                expected_outputs=("Base facts",),
            ),
            PlannedTask(
                task_id="B",
                specialist="knowledge",
                objective="Branch 1",
                expected_outputs=("Policy 1",),
                depends_on=("A",),
            ),
            PlannedTask(
                task_id="C",
                specialist="knowledge",
                objective="Branch 2",
                expected_outputs=("Policy 2",),
                depends_on=("A",),
            ),
            PlannedTask(
                task_id="D",
                specialist="billing",
                objective="Final step",
                expected_outputs=("Guidance",),
                depends_on=("B", "C"),
            ),
        ),
    )

    class FailingRootGenerator(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> object:
            raise RuntimeError("Database outage")

    dispatcher = SpecialistTaskDispatcher(
        generators={"knowledge": FailingRootGenerator(), "billing": FailingRootGenerator()}
    )
    scheduler = DagScheduler(dispatcher)

    graph = build_orchestration_graph(
        Router("triage"),
        analyzer=Analyzer("deep"),
        planning_service=TrackingPlanningService(FakePlanner(proposal)),
        conversational_generator=Generator("conversation"),
        specialists=specialist_set(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "ready"
    assert result.dag_execution is not None
    assert result.dag_execution.task_statuses["A"] == "failed"
    assert result.dag_execution.task_statuses["B"] == "blocked"
    assert result.dag_execution.task_statuses["C"] == "blocked"
    assert result.dag_execution.task_statuses["D"] == "blocked"

    # Aggregated outcome disposition is failed
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "failed"

    # Exactly one AIMessage explaining failure
    assert len(result.state["messages"]) == 2
    assert "unable to complete your request" in result.state["messages"][-1].content
