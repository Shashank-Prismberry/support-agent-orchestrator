import asyncio

import pytest
from langchain_core.messages import AIMessage

from support_agent_orchestrator.application.planning import (
    UNSUPPORTED_PLANNING_MESSAGE,
    PlanningResult,
    PlanningService,
)
from support_agent_orchestrator.application.request_analysis import (
    InvalidRequestAnalysisOutputError,
    RequestAnalyzerProviderError,
)
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import (
    extract_final_assistant_response,
)
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.application.supervisor import (
    InvalidTrustedContextError,
    SupervisorRoutingError,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    DagExecutionState,
    TaskResult,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.input import (
    InternalGraphInput,
    create_internal_graph_input,
)
from support_agent_orchestrator.domain.planning import PlannedTask, PlanProposal, ValidatedPlan
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import (
    AsyncOnlyGraphError,
    _active_agent_route,
    _dag_executor_node,
    _planner_route,
    _WorkflowState,
    build_orchestration_graph,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.execution import (
    SpecialistTaskExecutor,
    SpecialistTaskRequest,
)
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import RoutingInput


class DeterministicRouter:
    def __init__(self, destination: object) -> None:
        self.destination = destination
        self.calls = 0

    async def route(self, routing_input: RoutingInput) -> object:
        self.calls += 1
        return self.destination


class DeterministicAnalyzer:
    def __init__(self, result: object | None = None) -> None:
        self.result = result or RequestAnalysis(
            mode="quick",
            intent="general_support",
            requested_outcomes=("Answer the request",),
        )
        self.calls = 0
        self.received: RequestAnalysisInput | None = None

    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        self.calls += 1
        self.received = request
        return self.result  # type: ignore[return-value]


class UnusedPlanner:
    async def plan(self, request: PlanningInput):
        raise AssertionError("Planner must not run for this workflow test")


class UnusedGenerator:
    async def generate(self, request: GenerationRequest) -> object:
        raise AssertionError("A generation path must not run for this workflow test")


def unused_planning_service() -> PlanningService:
    return PlanningService(UnusedPlanner())


def fake_specialists():
    class TerminalGenerator:
        async def generate(self, request: GenerationRequest) -> object:
            return "terminal response"

    generator = TerminalGenerator()
    return build_specialist_nodes(
        triage=generator,
        knowledge=generator,
        billing=generator,
    )


def unused_conversational_generator() -> UnusedGenerator:
    return UnusedGenerator()


class UnusedExecutor(SpecialistTaskExecutor):
    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        raise AssertionError("DAG scheduler must not execute tasks for this workflow test")


def unused_dag_scheduler() -> DagScheduler:
    return DagScheduler(UnusedExecutor())


@pytest.mark.parametrize("destination", ["triage", "knowledge", "billing"])
@pytest.mark.asyncio
async def test_graph_routes_to_terminal_boundary(
    trusted_context, user_message, destination
) -> None:
    graph = build_orchestration_graph(
        DeterministicRouter(destination),
        analyzer=DeterministicAnalyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    graph_input = create_internal_graph_input(user_context=trusted_context, messages=[user_message])

    result = await graph.ainvoke(graph_input)

    assert result.disposition == "quick"
    assert result.plan is None
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}
    assert result.state["active_agent"] == destination
    assert result.state["approval_status"] == "not_required"
    assert len(result.state["messages"]) == 2
    assert result.state["messages"][0].content == user_message.content
    assert result.state["messages"][0].id != user_message.id
    assert result.state["messages"][-1].content == "terminal response"


@pytest.mark.asyncio
async def test_graph_routes_invalid_provider_output_to_triage(
    trusted_context, user_message
) -> None:
    graph = build_orchestration_graph(
        DeterministicRouter({"route": "billing"}),
        analyzer=DeterministicAnalyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    graph_input = create_internal_graph_input(user_context=trusted_context, messages=[user_message])

    assert (await graph.ainvoke(graph_input)).state["active_agent"] == "triage"


@pytest.mark.asyncio
async def test_graph_requires_internal_graph_input(trusted_context, user_message) -> None:
    graph = build_orchestration_graph(
        DeterministicRouter("billing"),
        analyzer=DeterministicAnalyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    raw_state = {
        "messages": [user_message],
        "user_context": trusted_context,
        "active_agent": None,
        "approval_status": "not_required",
    }

    with pytest.raises(TypeError, match="internal graph input"):
        await graph.ainvoke(raw_state)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_graph_validates_input_before_analyzer_invocation(
    trusted_context, user_message
) -> None:
    analyzer = DeterministicAnalyzer()
    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=analyzer,
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )

    with pytest.raises(TypeError, match="internal graph input"):
        await graph.ainvoke({})  # type: ignore[arg-type]

    assert analyzer.calls == 0


def test_internal_graph_input_cannot_be_directly_constructed(trusted_context, user_message) -> None:
    with pytest.raises(TypeError, match="created by create_internal_graph_input"):
        InternalGraphInput(trusted_context, (user_message,))  # type: ignore[call-arg]


def test_internal_graph_input_rejects_invalid_factory_token(trusted_context, user_message) -> None:
    with pytest.raises(TypeError, match="created by create_internal_graph_input"):
        InternalGraphInput._from_factory(
            object(), user_context=trusted_context, messages=(user_message,)
        )


@pytest.mark.asyncio
async def test_graph_revalidates_context_before_invocation(trusted_context, user_message) -> None:
    analyzer = DeterministicAnalyzer()
    graph = build_orchestration_graph(
        DeterministicRouter("billing"),
        analyzer=analyzer,
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    graph_input = create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    object.__setattr__(graph_input, "user_context", None)

    with pytest.raises(InvalidTrustedContextError, match="validated trusted"):
        await graph.ainvoke(graph_input)
    assert analyzer.calls == 0


@pytest.mark.asyncio
async def test_graph_passes_latest_human_request_and_only_prior_context(
    trusted_context, user_message
) -> None:
    from langchain_core.messages import AIMessage, HumanMessage

    analyzer = DeterministicAnalyzer()
    graph = build_orchestration_graph(
        DeterministicRouter("knowledge"),
        analyzer=analyzer,
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    graph_input = create_internal_graph_input(
        user_context=trusted_context,
        messages=[
            HumanMessage(content="Earlier user message"),
            AIMessage(content="Earlier assistant response"),
            HumanMessage(content="Current request"),
        ],
    )

    await graph.ainvoke(graph_input)

    assert analyzer.received is not None
    assert analyzer.received.current_request == "Current request"
    assert [item.content for item in analyzer.received.conversation_context] == [
        "Earlier user message",
        "Earlier assistant response",
    ]
    assert "org_id" not in repr(analyzer.received)
    assert "permissions" not in repr(analyzer.received)


@pytest.mark.asyncio
async def test_graph_propagates_analyzer_provider_failure_without_routing(
    trusted_context, user_message
) -> None:
    class FailingAnalyzer:
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            raise RuntimeError("credential=private-provider-detail")

    router = DeterministicRouter("triage")
    graph = build_orchestration_graph(
        router,
        analyzer=FailingAnalyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    graph_input = create_internal_graph_input(user_context=trusted_context, messages=[user_message])

    with pytest.raises(RequestAnalyzerProviderError) as error:
        await graph.ainvoke(graph_input)

    assert str(error.value) == "The request analyzer failed"
    assert "private-provider-detail" not in str(error.value)
    assert error.value.__cause__ is None
    assert error.value.__context__ is None
    assert router.calls == 0


@pytest.mark.asyncio
async def test_graph_propagates_malformed_analysis_without_routing(
    trusted_context, user_message
) -> None:
    analyzer = DeterministicAnalyzer(
        {
            "mode": "maybe",
            "intent": "general_support",
            "requested_outcomes": ("Answer",),
        }
    )
    router = DeterministicRouter("triage")
    graph = build_orchestration_graph(
        router,
        analyzer=analyzer,
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )

    with pytest.raises(InvalidRequestAnalysisOutputError):
        await graph.ainvoke(
            create_internal_graph_input(user_context=trusted_context, messages=[user_message])
        )

    assert router.calls == 0


@pytest.mark.asyncio
async def test_graph_preserves_safe_router_failure(trusted_context, user_message) -> None:
    class FailingRouter:
        async def route(self, routing_input: RoutingInput) -> object:
            raise RuntimeError("secret provider detail")

    graph = build_orchestration_graph(
        FailingRouter(),
        analyzer=DeterministicAnalyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    graph_input = create_internal_graph_input(user_context=trusted_context, messages=[user_message])

    with pytest.raises(SupervisorRoutingError, match="routing provider failed") as error:
        await graph.ainvoke(graph_input)

    assert error.value.__cause__ is None
    assert "secret provider detail" not in str(error.value)


def test_specialist_graph_rejects_sync_invoke_before_execution(
    trusted_context, user_message
) -> None:
    router = DeterministicRouter("triage")

    class Generator:
        async def generate(self, request):
            raise AssertionError("generator must not be called")

    graph = build_orchestration_graph(
        router,
        analyzer=DeterministicAnalyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=build_specialist_nodes(
            triage=Generator(), knowledge=Generator(), billing=Generator()
        ),
        dag_scheduler=unused_dag_scheduler(),
    )

    with pytest.raises(AsyncOnlyGraphError, match="use ainvoke"):
        graph.invoke(
            create_internal_graph_input(user_context=trusted_context, messages=[user_message])
        )

    assert router.destination == "triage"

    assert router.destination == "triage"


def test_conditional_route_rejects_missing_active_agent(trusted_context, user_message) -> None:
    state = create_internal_graph_input(
        user_context=trusted_context, messages=[user_message]
    ).to_state()

    with pytest.raises(ValueError, match="did not select"):
        _active_agent_route(state)


class FakeTaskExecutor(SpecialistTaskExecutor):
    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        raise NotImplementedError


class FakeDagScheduler(DagScheduler):
    def __init__(self, result: DagExecutionState | Exception | None = None) -> None:
        super().__init__(executor=FakeTaskExecutor())
        self.result = result
        self.calls = 0
        self.received_plan: ValidatedPlan | None = None
        self.received_context: TrustedUserContext | None = None

    async def execute_dag(
        self,
        plan: ValidatedPlan,
        user_context: TrustedUserContext | None = None,
    ) -> DagExecutionState:
        self.calls += 1
        self.received_plan = plan
        self.received_context = user_context
        if isinstance(self.result, BaseException):
            raise self.result
        if self.result is None:
            raise RuntimeError("Fake scheduler had no result configured")
        return self.result


def _make_sample_plan() -> ValidatedPlan:
    return ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1",
                specialist="triage",
                objective="Review the support request",
                expected_outputs=("Summary",),
            ),
        )
    )


def _make_terminal_execution_state(plan: ValidatedPlan) -> DagExecutionState:
    state = create_initial_execution_state(plan)
    state = transition_task(state, "task-1", "running")
    return transition_task(state, "task-1", "succeeded")


@pytest.mark.asyncio
async def test_dag_executor_node_invokes_scheduler_and_returns_execution_state(
    trusted_context, user_message
) -> None:
    plan = _make_sample_plan()
    terminal_state = _make_terminal_execution_state(plan)
    scheduler = FakeDagScheduler(result=terminal_state)

    state: _WorkflowState = {
        **create_internal_graph_input(
            user_context=trusted_context, messages=[user_message]
        ).to_state(),
        "analyzed_request": None,
        "planning_result": PlanningResult(disposition="ready", plan=plan),
        "dag_execution_state": None,
    }

    node = _dag_executor_node(scheduler)
    result = await node(state)

    assert result == {"dag_execution_state": terminal_state}
    assert scheduler.calls == 1
    assert scheduler.received_plan is plan
    assert scheduler.received_context is state["user_context"]
    assert scheduler.received_context == trusted_context


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_planning_result", [None, "invalid-result", 123])
async def test_dag_executor_node_rejects_missing_or_invalid_planning_result(
    trusted_context, user_message, invalid_planning_result
) -> None:
    scheduler = FakeDagScheduler(result=RuntimeError("unused"))
    state: _WorkflowState = {
        **create_internal_graph_input(
            user_context=trusted_context, messages=[user_message]
        ).to_state(),
        "analyzed_request": None,
        "planning_result": invalid_planning_result,  # type: ignore[typeddict-item]
        "dag_execution_state": None,
    }

    node = _dag_executor_node(scheduler)
    with pytest.raises(ValueError, match="A valid planning result is required for DAG execution"):
        await node(state)

    assert scheduler.calls == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "planning_result",
    [
        PlanningResult(
            disposition="clarification_required", clarification_question="Which ticket?"
        ),
        PlanningResult(disposition="unsupported", message=UNSUPPORTED_PLANNING_MESSAGE),
    ],
)
async def test_dag_executor_node_rejects_non_ready_disposition(
    trusted_context, user_message, planning_result
) -> None:
    scheduler = FakeDagScheduler(result=RuntimeError("unused"))
    state: _WorkflowState = {
        **create_internal_graph_input(
            user_context=trusted_context, messages=[user_message]
        ).to_state(),
        "analyzed_request": None,
        "planning_result": planning_result,
        "dag_execution_state": None,
    }

    node = _dag_executor_node(scheduler)
    with pytest.raises(
        ValueError,
        match="A ready planning result with a validated plan is required for DAG execution",
    ):
        await node(state)

    assert scheduler.calls == 0


@pytest.mark.asyncio
async def test_dag_executor_node_propagates_scheduler_exception(
    trusted_context, user_message
) -> None:
    plan = _make_sample_plan()
    scheduler = FakeDagScheduler(result=RuntimeError("scheduler-internal-failure"))

    state: _WorkflowState = {
        **create_internal_graph_input(
            user_context=trusted_context, messages=[user_message]
        ).to_state(),
        "analyzed_request": None,
        "planning_result": PlanningResult(disposition="ready", plan=plan),
        "dag_execution_state": None,
    }

    node = _dag_executor_node(scheduler)
    with pytest.raises(RuntimeError, match="scheduler-internal-failure"):
        await node(state)

    assert scheduler.calls == 1


@pytest.mark.asyncio
async def test_dag_executor_node_propagates_cancellation(trusted_context, user_message) -> None:
    plan = _make_sample_plan()
    scheduler = FakeDagScheduler(result=asyncio.CancelledError())

    state: _WorkflowState = {
        **create_internal_graph_input(
            user_context=trusted_context, messages=[user_message]
        ).to_state(),
        "analyzed_request": None,
        "planning_result": PlanningResult(disposition="ready", plan=plan),
        "dag_execution_state": None,
    }

    node = _dag_executor_node(scheduler)
    with pytest.raises(asyncio.CancelledError):
        await node(state)

    assert scheduler.calls == 1


def test_dag_executor_node_rejects_invalid_scheduler() -> None:
    with pytest.raises(TypeError, match="_dag_executor_node requires a DagScheduler"):
        _dag_executor_node(object())  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "disposition,expected_destination",
    [
        ("ready", "dag_executor"),
        ("clarification_required", "end"),
        ("unsupported", "end"),
    ],
)
def test_planner_route_returns_correct_destinations(
    trusted_context, user_message, disposition, expected_destination
) -> None:
    if disposition == "ready":
        planning_result = PlanningResult(disposition="ready", plan=_make_sample_plan())
    elif disposition == "clarification_required":
        planning_result = PlanningResult(
            disposition="clarification_required", clarification_question="Which ticket?"
        )
    else:
        planning_result = PlanningResult(
            disposition="unsupported", message=UNSUPPORTED_PLANNING_MESSAGE
        )

    state: _WorkflowState = {
        **create_internal_graph_input(
            user_context=trusted_context, messages=[user_message]
        ).to_state(),
        "analyzed_request": None,
        "planning_result": planning_result,
        "dag_execution_state": None,
    }

    assert _planner_route(state) == expected_destination


@pytest.mark.parametrize("invalid_planning_result", [None, "invalid-result", 42])
def test_planner_route_rejects_missing_or_invalid_planning_result(
    trusted_context, user_message, invalid_planning_result
) -> None:
    state: _WorkflowState = {
        **create_internal_graph_input(
            user_context=trusted_context, messages=[user_message]
        ).to_state(),
        "analyzed_request": None,
        "planning_result": invalid_planning_result,  # type: ignore[typeddict-item]
        "dag_execution_state": None,
    }

    with pytest.raises(ValueError, match="Planning node did not produce a valid planning result"):
        _planner_route(state)


def test_graph_compiles_with_dag_executor_node_and_planner_conditional_edges() -> None:
    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=unused_dag_scheduler(),
    )
    assert "dag_executor" in graph._graph.nodes
    assert "aggregator" in graph._graph.nodes
    assert "planner" in graph._graph.nodes
    assert ("dag_executor", "aggregator") in graph._graph.builder.edges
    assert ("aggregator", "__end__") in graph._graph.builder.edges
    planner_branch = graph._graph.builder.branches.get("planner")
    assert planner_branch is not None
    assert any(
        branch.ends == {"dag_executor": "dag_executor", "end": "__end__"}
        for branch in planner_branch.values()
    )


@pytest.mark.asyncio
async def test_ready_planner_result_routes_to_dag_executor(trusted_context, user_message) -> None:
    plan = _make_sample_plan()
    terminal_state = _make_terminal_execution_state(plan)
    scheduler = FakeDagScheduler(result=terminal_state)

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(
                disposition="ready",
                tasks=plan.tasks,
            )

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    state = graph._prepare_state(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )
    result = await graph._graph.ainvoke(state)

    assert scheduler.calls == 1
    assert scheduler.received_plan is not None
    assert scheduler.received_plan.tasks == plan.tasks
    assert scheduler.received_context is not None
    assert scheduler.received_context.id == trusted_context.id
    assert result["dag_execution_state"] is terminal_state
    assert result["planning_result"].disposition == "ready"


@pytest.mark.asyncio
async def test_clarification_required_bypasses_dag_executor(trusted_context, user_message) -> None:
    scheduler = FakeDagScheduler(result=RuntimeError("scheduler must not run"))

    class ClarificationPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(
                disposition="clarification_required",
                clarification_question="Which ticket number?",
            )

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ClarificationPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert scheduler.calls == 0
    assert result.disposition == "clarification_required"
    assert result.clarification_question == "Which ticket number?"
    assert result.plan is None
    assert result.dag_execution is None
    assert isinstance(result.state["messages"][-1], AIMessage)
    assert extract_final_assistant_response(result) == "Which ticket number?"
    assert set(result.state.keys()) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


@pytest.mark.asyncio
async def test_unsupported_planner_result_bypasses_dag_executor(
    trusted_context, user_message
) -> None:
    scheduler = FakeDagScheduler(result=RuntimeError("scheduler must not run"))

    class UnsupportedPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="unsupported")

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(UnsupportedPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert scheduler.calls == 0
    assert result.disposition == "unsupported"
    assert result.plan is None
    assert result.dag_execution is None
    assert isinstance(result.state["messages"][-1], AIMessage)
    assert extract_final_assistant_response(result) == UNSUPPORTED_PLANNING_MESSAGE
    assert set(result.state.keys()) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


@pytest.mark.parametrize("mode", ["quick", "context", "conversational"])
@pytest.mark.asyncio
async def test_non_deep_requests_never_reach_dag_executor(
    trusted_context, user_message, mode: str
) -> None:
    scheduler = FakeDagScheduler(result=RuntimeError("scheduler must not run"))

    class ConversationalGenerator:
        async def generate(self, request: GenerationRequest) -> object:
            return "conversational response"

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode=mode, intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=unused_planning_service(),
        conversational_generator=ConversationalGenerator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert scheduler.calls == 0
    assert result.disposition == mode
    assert result.dag_execution is None
    assert set(result.state.keys()) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


@pytest.mark.asyncio
async def test_ainvoke_deep_ready_returns_terminal_dag_execution(
    trusted_context, user_message
) -> None:
    plan = _make_sample_plan()
    terminal_state = _make_terminal_execution_state(plan)
    scheduler = FakeDagScheduler(result=terminal_state)

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="ready", tasks=plan.tasks)

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "ready"
    assert result.plan == plan
    assert result.clarification_question is None
    assert isinstance(result.dag_execution, DagExecutionState)
    assert result.dag_execution is terminal_state
    assert result.dag_execution.is_terminal is True
    assert result.dag_execution.plan == result.plan
    assert result.dag_execution.task_statuses["task-1"] == "succeeded"
    assert result.dag_execution.task_results["task-1"].status == "succeeded"
    assert set(result.state.keys()) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


@pytest.mark.asyncio
async def test_ainvoke_deep_ready_preserves_failed_and_blocked_task_results(
    trusted_context, user_message
) -> None:
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task-1",
                specialist="triage",
                objective="Review request",
                expected_outputs=("Summary",),
            ),
            PlannedTask(
                task_id="task-2",
                specialist="knowledge",
                objective="Find knowledge",
                expected_outputs=("Docs",),
                depends_on=("task-1",),
            ),
        )
    )
    state = create_initial_execution_state(plan)
    state = transition_task(state, "task-1", "running")
    state = transition_task(
        state,
        "task-1",
        "failed",
        safe_error_code="PROVIDER_FAILURE",
        summary="Provider crashed",
    )
    terminal_state = transition_task(
        state,
        "task-2",
        "blocked",
        blocked_by=("task-1",),
        summary="Blocked by task-1",
    )
    assert terminal_state.is_terminal is True

    scheduler = FakeDagScheduler(result=terminal_state)

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="ready", tasks=plan.tasks)

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "ready"
    assert result.dag_execution is not None
    assert result.dag_execution.is_terminal is True
    assert result.dag_execution.task_statuses["task-1"] == "failed"
    assert result.dag_execution.task_results["task-1"].status == "failed"
    assert result.dag_execution.task_results["task-1"].safe_error_code == "PROVIDER_FAILURE"
    assert result.dag_execution.task_statuses["task-2"] == "blocked"
    assert result.dag_execution.task_results["task-2"].status == "blocked"
    assert result.dag_execution.task_results["task-2"].blocked_by == ("task-1",)
    assert set(result.state.keys()) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


@pytest.mark.asyncio
async def test_ainvoke_propagates_scheduler_exception(trusted_context, user_message) -> None:
    plan = _make_sample_plan()
    scheduler = FakeDagScheduler(result=RuntimeError("scheduler provider crash"))

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="ready", tasks=plan.tasks)

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    with pytest.raises(RuntimeError, match="scheduler provider crash"):
        await graph.ainvoke(
            create_internal_graph_input(user_context=trusted_context, messages=[user_message])
        )


@pytest.mark.asyncio
async def test_ainvoke_propagates_cancellation(trusted_context, user_message) -> None:
    plan = _make_sample_plan()

    class BlockingScheduler(FakeDagScheduler):
        def __init__(self) -> None:
            super().__init__(result=None)
            self.started = asyncio.Event()

        async def execute_dag(
            self,
            plan: ValidatedPlan,
            user_context: TrustedUserContext | None = None,
        ) -> DagExecutionState:
            self.started.set()
            await asyncio.sleep(100)
            raise RuntimeError("Should have been cancelled")

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="ready", tasks=plan.tasks)

    scheduler = BlockingScheduler()
    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    invoc_task = asyncio.create_task(
        graph.ainvoke(
            create_internal_graph_input(user_context=trusted_context, messages=[user_message])
        )
    )
    await scheduler.started.wait()
    invoc_task.cancel()

    with pytest.raises(asyncio.CancelledError):
        await invoc_task


@pytest.mark.asyncio
async def test_explicitly_injected_scheduler_is_used(trusted_context, user_message) -> None:
    plan = _make_sample_plan()
    scheduler_a = FakeDagScheduler(result=_make_terminal_execution_state(plan))
    scheduler_b = FakeDagScheduler(result=_make_terminal_execution_state(plan))

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="ready", tasks=plan.tasks)

    graph_a = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler_a,
    )
    graph_b = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler_b,
    )

    state_a = graph_a._prepare_state(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )
    await graph_a._graph.ainvoke(state_a)

    assert scheduler_a.calls == 1
    assert scheduler_b.calls == 0

    state_b = graph_b._prepare_state(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )
    await graph_b._graph.ainvoke(state_b)

    assert scheduler_a.calls == 1
    assert scheduler_b.calls == 1


def test_graph_requires_explicit_dag_scheduler() -> None:
    with pytest.raises(TypeError, match="dag_scheduler"):
        build_orchestration_graph(
            DeterministicRouter("triage"),
            analyzer=DeterministicAnalyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=unused_conversational_generator(),
            specialists=fake_specialists(),
        )  # type: ignore[call-arg]


def test_graph_rejects_non_dag_scheduler() -> None:
    with pytest.raises(TypeError, match="dag_scheduler must be a DagScheduler instance"):
        build_orchestration_graph(
            DeterministicRouter("triage"),
            analyzer=DeterministicAnalyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=unused_conversational_generator(),
            specialists=fake_specialists(),
            dag_scheduler="not-a-scheduler",  # type: ignore[arg-type]
        )


def test_graph_rejects_non_result_aggregator() -> None:
    with pytest.raises(TypeError, match="result_aggregator must be a ResultAggregator instance"):
        build_orchestration_graph(
            DeterministicRouter("triage"),
            analyzer=DeterministicAnalyzer(),
            planning_service=unused_planning_service(),
            conversational_generator=unused_conversational_generator(),
            specialists=fake_specialists(),
            dag_scheduler=unused_dag_scheduler(),
            result_aggregator="not-an-aggregator",  # type: ignore[arg-type]
        )


@pytest.mark.asyncio
async def test_deep_workflow_appends_aimessage_and_preserves_public_state(
    trusted_context, user_message
) -> None:
    plan = _make_sample_plan()
    terminal_state = _make_terminal_execution_state(plan)
    scheduler = FakeDagScheduler(result=terminal_state)

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(
                disposition="ready",
                tasks=plan.tasks,
            )

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "ready"
    assert result.plan == plan
    assert result.dag_execution is not None
    assert result.dag_execution.is_terminal is True
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "completed"

    # Exactly 4 public state fields
    assert set(result.state) == {"messages", "user_context", "active_agent", "approval_status"}
    # Exactly one AIMessage appended, original user message preserved
    assert len(result.state["messages"]) == 2
    assert result.state["messages"][0].content == user_message.content
    assert result.state["messages"][1].content.startswith("I have completed your request:")


@pytest.mark.asyncio
async def test_deep_workflow_response_synthesis_generator_fallback(
    trusted_context, user_message
) -> None:
    class FailingGenerator:
        async def generate(self, request: GenerationRequest) -> object:
            raise RuntimeError("Generator backend crashed")

    plan = _make_sample_plan()
    terminal_state = _make_terminal_execution_state(plan)
    scheduler = FakeDagScheduler(result=terminal_state)

    class ReadyPlanner:
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(
                disposition="ready",
                tasks=plan.tasks,
            )

    from support_agent_orchestrator.application.response_synthesis import ResponseSynthesisService

    synthesizer = ResponseSynthesisService(FailingGenerator())  # type: ignore[arg-type]

    graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(mode="deep", intent="general_support", requested_outcomes=("Done",))
        ),
        planning_service=PlanningService(ReadyPlanner()),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
        response_synthesizer=synthesizer,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )

    assert result.disposition == "ready"
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "completed"
    # Even though generator failed, deterministic fallback produced valid response
    assert len(result.state["messages"]) == 2
    assert result.state["messages"][1].content.startswith("I have completed your request:")


@pytest.mark.asyncio
async def test_multi_specialist_quick_analysis_is_promoted_and_routed_to_planner(
    trusted_context: TrustedUserContext,
    user_message,
) -> None:
    """Test K: multi-specialist analysis promoted to deep routes to planner, not supervisor."""
    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="triage",
                objective="Retrieve support tickets",
                expected_outputs=("tickets",),
            ),
            PlannedTask(
                task_id="task_2",
                specialist="billing",
                objective="Prepare $125 refund",
                expected_outputs=("refund",),
            ),
        )
    )
    terminal_state = DagExecutionState(
        plan=plan,
        task_statuses={"task_1": "succeeded", "task_2": "succeeded"},
        task_results={
            "task_1": TaskResult(task_id="task_1", status="succeeded", summary="Found 1 ticket"),
            "task_2": TaskResult(task_id="task_2", status="succeeded", summary="Refund prepared"),
        },
    )
    scheduler = FakeDagScheduler(result=terminal_state)

    class ReadyPlanner:
        def __init__(self) -> None:
            self.called = False

        async def plan(self, request: PlanningInput) -> PlanProposal:
            self.called = True
            return PlanProposal(disposition="ready", tasks=plan.tasks)

    planner = ReadyPlanner()
    router = DeterministicRouter("billing")

    graph = build_orchestration_graph(
        router,
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(
                mode="quick",
                intent="mixed",
                requested_outcomes=("Retrieve tickets", "Prepare $125 refund"),
                required_specialists=("triage", "billing"),
            )
        ),
        planning_service=PlanningService(planner),
        conversational_generator=unused_conversational_generator(),
        specialists=fake_specialists(),
        dag_scheduler=scheduler,
    )

    result = await graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )
    assert planner.called is True
    assert router.calls == 0
    assert result.disposition == "ready"
    assert result.aggregated_outcome is not None
    assert len(result.aggregated_outcome.task_outcomes) == 2


@pytest.mark.asyncio
async def test_single_specialist_quick_and_conversational_routes_unchanged(
    trusted_context: TrustedUserContext,
    user_message,
) -> None:
    """Tests L & M: single-specialist quick -> Supervisor; conversational -> conversational."""
    class _ConversationalGen:
        async def generate(self, request: GenerationRequest) -> str:
            return "A refund returns funds to your payment method."

    router = DeterministicRouter("billing")
    specs = fake_specialists()
    quick_graph = build_orchestration_graph(
        router,
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(
                mode="quick",
                intent="billing",
                requested_outcomes=("Check invoice A", "Check invoice B"),
                required_specialists=("billing",),
            )
        ),
        planning_service=unused_planning_service(),
        conversational_generator=unused_conversational_generator(),
        specialists=specs,
        dag_scheduler=FakeDagScheduler(),
    )
    quick_res = await quick_graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )
    assert router.calls == 1
    assert quick_res.disposition == "quick"

    conv_graph = build_orchestration_graph(
        DeterministicRouter("triage"),
        analyzer=DeterministicAnalyzer(
            RequestAnalysis(
                mode="conversational",
                intent="general_support",
                requested_outcomes=("Explain what a refund means",),
                required_specialists=(),
            )
        ),
        planning_service=unused_planning_service(),
        conversational_generator=_ConversationalGen(),
        specialists=fake_specialists(),
        dag_scheduler=FakeDagScheduler(),
    )
    conv_res = await conv_graph.ainvoke(
        create_internal_graph_input(user_context=trusted_context, messages=[user_message])
    )
    assert conv_res.disposition == "conversational"
    assert "refund returns funds" in conv_res.state["messages"][-1].content
