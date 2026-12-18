"""Central LangGraph construction for AGT-1.1."""

import json
from collections.abc import Callable, Mapping
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot, interrupt

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.conversational import generate_conversational_response
from support_agent_orchestrator.application.planning import PlanningResult, PlanningService
from support_agent_orchestrator.application.request_analysis import (
    AnalyzedRequest,
    RequestAnalysisService,
)
from support_agent_orchestrator.application.response_synthesis import (
    ResponseSynthesisService,
    ResponseSynthesizer,
)
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialists import (
    SpecialistExecutionError,
    SpecialistNode,
)
from support_agent_orchestrator.application.supervisor import (
    InvalidTrustedContextError,
    Supervisor,
)
from support_agent_orchestrator.domain.account_memory import AccountPreference
from support_agent_orchestrator.domain.aggregation import AggregatedExecutionOutcome
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    DagExecutionState,
    PendingApprovalOperation,
    TaskResult,
)
from support_agent_orchestrator.domain.input import (
    InternalGraphInput,
    InvalidInternalGraphInputError,
)
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.domain.state import ActiveAgent, AgentState
from support_agent_orchestrator.ports.agents import AgentResponseGenerator
from support_agent_orchestrator.ports.aggregation import AggregatorInput, ResultAggregator
from support_agent_orchestrator.ports.analysis import RequestAnalyzer
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter


class _WorkflowState(AgentState):
    """Private graph state for prepared analysis, planning, DAG execution, and aggregation."""

    analyzed_request: AnalyzedRequest | None
    planning_result: PlanningResult | None
    dag_execution_state: DagExecutionState | None
    aggregated_outcome: AggregatedExecutionOutcome | None
    last_task_result: TaskResult | None
    account_preferences: tuple[AccountPreference, ...]
    conversation_channel: ConversationChannel
    ticket_id: str | None


class AsyncOnlyGraphError(RuntimeError):
    """Raised when synchronous invocation is attempted on an async-only graph."""


class OrchestrationGraph:
    """Async graph facade that hides private workflow state from callers."""

    def __init__(self, graph: CompiledStateGraph, *, has_checkpointer: bool = False) -> None:
        self._graph = graph
        self._has_checkpointer = has_checkpointer

    @property
    def has_checkpointer(self) -> bool:
        """Return whether durable graph checkpointing is enabled."""
        return self._has_checkpointer

    def invoke(self, graph_input: InternalGraphInput) -> WorkflowResult:
        raise AsyncOnlyGraphError(
            "This graph contains an asynchronous request analyzer; use ainvoke()."
        )

    async def ainvoke(self, graph_input: InternalGraphInput) -> WorkflowResult:
        """Invoke the workflow and wrap its public state and planning disposition."""

        state = self._prepare_state(graph_input)
        if self._has_checkpointer:
            if not graph_input.thread_id or not graph_input.thread_id.strip():
                raise ValueError("A validated thread_id is required when checkpointing is enabled")
            result = await self._graph.ainvoke(
                state,
                config={"configurable": {"thread_id": graph_input.thread_id}},
            )
        else:
            result = await self._graph.ainvoke(state)
        return self._build_workflow_result(result)

    async def aget_state(self, *, thread_id: str) -> StateSnapshot:
        """Load persisted checkpoint state for a validated thread_id."""
        if not self._has_checkpointer:
            raise ValueError("Checkpointing is not enabled on this graph")
        if not thread_id or not thread_id.strip():
            raise ValueError("A validated thread_id is required to load checkpoint state")
        return await self._graph.aget_state({"configurable": {"thread_id": thread_id}})

    async def aresume(
        self,
        *,
        thread_id: str,
        resume_value: object = None,
    ) -> WorkflowResult:
        """Resume a checkpointed execution from its persisted state without restarting START."""
        if not self._has_checkpointer:
            raise ValueError("Checkpointing is not enabled on this graph")
        if not thread_id or not thread_id.strip():
            raise ValueError("A validated thread_id is required to resume checkpointed state")
        config = {"configurable": {"thread_id": thread_id}}
        snapshot = await self._graph.aget_state(config)
        if snapshot is None or not snapshot.values:
            raise ValueError("No checkpoint state found to resume")
        payload = Command(resume=resume_value) if resume_value is not None else None
        result = await self._graph.ainvoke(payload, config=config)
        return self._build_workflow_result(result)

    @staticmethod
    def _build_workflow_result(result: Mapping[str, object]) -> WorkflowResult:
        public_state = {key: result[key] for key in AgentState.__annotations__}
        raw_dag = result.get("dag_execution_state")
        coerced_dag = (
            _coerce_dag_state(raw_dag)
            if isinstance(raw_dag, (DagExecutionState, Mapping))
            else raw_dag
        )
        interrupts = result.get("__interrupt__")
        if isinstance(interrupts, (list, tuple)) and interrupts:
            first = interrupts[0]
            raw_payload = getattr(first, "value", first)
            interrupt_payload = dict(raw_payload) if isinstance(raw_payload, Mapping) else None
            public_state["approval_status"] = "pending"
            return WorkflowResult(
                state=public_state,
                disposition="waiting_for_approval",
                dag_execution=coerced_dag,
                aggregated_outcome=result.get("aggregated_outcome"),
                last_task_result=result.get("last_task_result"),
                interrupt_payload=interrupt_payload,
            )
        planning_result = _coerce_planning_result(result.get("planning_result"))
        if isinstance(planning_result, PlanningResult):
            return WorkflowResult(
                state=public_state,
                disposition=planning_result.disposition,
                plan=planning_result.plan,
                clarification_question=planning_result.clarification_question,
                dag_execution=coerced_dag,
                aggregated_outcome=result.get("aggregated_outcome"),
                last_task_result=result.get("last_task_result"),
            )

        analyzed_request = result.get("analyzed_request")
        if not isinstance(analyzed_request, AnalyzedRequest):
            raise ValueError("Workflow did not produce a validated request analysis")
        if analyzed_request.analysis.mode == "deep":
            raise ValueError("Deep request did not produce a planning result")
        return WorkflowResult(
            state=public_state,
            disposition=analyzed_request.analysis.mode,
            dag_execution=result.get("dag_execution_state"),
            aggregated_outcome=result.get("aggregated_outcome"),
            last_task_result=result.get("last_task_result"),
        )

    @staticmethod
    def _prepare_state(graph_input: InternalGraphInput) -> _WorkflowState:
        if not isinstance(graph_input, InternalGraphInput):
            raise TypeError("Graph invocation requires internal graph input")
        try:
            state = graph_input.to_state()
        except InvalidInternalGraphInputError:
            raise InvalidTrustedContextError(
                "A validated trusted user context is required"
            ) from None
        return {
            **state,
            "analyzed_request": None,
            "planning_result": None,
            "dag_execution_state": None,
            "aggregated_outcome": None,
            "last_task_result": None,
            "account_preferences": graph_input.account_preferences,
            "conversation_channel": graph_input.conversation_channel,
            "ticket_id": graph_input.ticket_id,
        }


def build_orchestration_graph(
    router: SupervisorRouter,
    *,
    analyzer: RequestAnalyzer,
    planning_service: PlanningService,
    conversational_generator: AgentResponseGenerator,
    specialists: Mapping[str, SpecialistNode],
    dag_scheduler: DagScheduler,
    result_aggregator: ResultAggregator | None = None,
    response_synthesizer: ResponseSynthesizer | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> OrchestrationGraph:
    """Build the Analyzer-first graph with all response paths explicitly injected."""

    if not isinstance(dag_scheduler, DagScheduler):
        raise TypeError(
            f"dag_scheduler must be a DagScheduler instance, got {type(dag_scheduler).__name__}"
        )

    if result_aggregator is not None and not isinstance(result_aggregator, ResultAggregator):
        raise TypeError(
            f"result_aggregator must be a ResultAggregator instance, "
            f"got {type(result_aggregator).__name__}"
        )

    aggregator = result_aggregator if result_aggregator is not None else AggregationService()
    synthesizer = (
        response_synthesizer if response_synthesizer is not None else ResponseSynthesisService()
    )

    graph = StateGraph(_WorkflowState)
    analysis_service = RequestAnalysisService(analyzer)
    supervisor = Supervisor(router)
    has_checkpointer = checkpointer is not None
    graph.add_node("request_analyzer", _request_analyzer_node(analysis_service))
    graph.add_node("planner", _planning_node(planning_service))
    graph.add_node(
        "dag_executor",
        _dag_executor_node(dag_scheduler, pause_on_approval=has_checkpointer),
    )
    graph.add_node("dag_hitl_gate", _dag_hitl_gate_node(dag_scheduler))
    graph.add_node("aggregator", _aggregator_node(aggregator, synthesizer))
    graph.add_node(
        "conversational_response",
        _conversational_response_node(conversational_generator),
    )
    graph.add_node("supervisor", _async_supervisor(supervisor))
    required = {"triage", "knowledge", "billing"}
    if set(specialists) != required:
        raise ValueError("Specialist mapping must contain exactly triage, knowledge, and billing")
    if any(not isinstance(node, SpecialistNode) for node in specialists.values()):
        raise TypeError("Specialist mapping values must be SpecialistNode instances")
    if any(node.agent_name != name for name, node in specialists.items()):
        raise ValueError("Each SpecialistNode must match its specialist mapping key")
    graph.add_node("triage", _node_callable(specialists["triage"]))
    graph.add_node("knowledge", _node_callable(specialists["knowledge"]))
    graph.add_node("billing", _node_callable(specialists["billing"]))
    graph.add_edge(START, "request_analyzer")
    graph.add_conditional_edges(
        "request_analyzer",
        _request_analysis_route,
        {
            "conversational": "conversational_response",
            "quick": "supervisor",
            "context": "supervisor",
            "deep": "planner",
        },
    )
    graph.add_conditional_edges(
        "supervisor",
        _active_agent_route_async,
        {"triage": "triage", "knowledge": "knowledge", "billing": "billing"},
    )
    graph.add_conditional_edges(
        "planner",
        _planner_route,
        {
            "dag_executor": "dag_executor",
            "end": END,
        },
    )
    graph.add_edge("triage", END)
    graph.add_edge("knowledge", END)
    graph.add_edge("billing", END)
    if has_checkpointer:
        graph.add_conditional_edges(
            "dag_executor",
            _dag_executor_route,
            {
                "dag_hitl_gate": "dag_hitl_gate",
                "aggregator": "aggregator",
            },
        )
        graph.add_conditional_edges(
            "dag_hitl_gate",
            _dag_executor_route,
            {
                "dag_hitl_gate": "dag_hitl_gate",
                "aggregator": "aggregator",
            },
        )
    else:
        graph.add_edge("dag_executor", "aggregator")
    graph.add_edge("aggregator", END)
    graph.add_edge("conversational_response", END)
    return OrchestrationGraph(
        graph.compile(checkpointer=checkpointer),
        has_checkpointer=has_checkpointer,
    )


def _request_analyzer_node(
    service: RequestAnalysisService,
) -> Callable[[_WorkflowState], object]:
    async def analyze(state: _WorkflowState) -> dict[str, AnalyzedRequest]:
        current_index = next(
            (
                index
                for index in range(len(state["messages"]) - 1, -1, -1)
                if isinstance(state["messages"][index], HumanMessage)
            ),
            None,
        )
        if current_index is None:
            raise ValueError("A current user request is required for analysis")

        current_request = state["messages"][current_index]
        context = state["messages"][:current_index]
        raw_ticket_id = state.get("ticket_id")
        active_ticket_id = (
            raw_ticket_id.strip()
            if isinstance(raw_ticket_id, str) and raw_ticket_id.strip()
            else None
        )
        if active_ticket_id is not None:
            analyzed_request = await service.analyze_with_input(
                current_request.content,
                context,
                active_ticket_id=active_ticket_id,
            )
        else:
            analyzed_request = await service.analyze_with_input(current_request.content, context)
        return {"analyzed_request": analyzed_request}

    return analyze


async def _request_analysis_route(
    state: _WorkflowState,
) -> Literal["conversational", "quick", "context", "deep"]:
    analyzed_request = state.get("analyzed_request")
    if not isinstance(analyzed_request, AnalyzedRequest):
        raise ValueError("Request analysis did not produce a validated result")
    return analyzed_request.analysis.mode


def _conversational_response_node(
    generator: AgentResponseGenerator,
) -> Callable[[_WorkflowState], object]:
    async def respond(state: _WorkflowState) -> dict[str, list[AIMessage]]:
        current_request = next(
            (
                message
                for message in reversed(state["messages"])
                if isinstance(message, HumanMessage)
            ),
            None,
        )
        if current_request is None:
            raise ValueError("A current user request is required for a conversational response")
        response = await generate_conversational_response(
            generator,
            current_request.content,
            account_preferences=state.get("account_preferences", ()),
        )
        return {"messages": [response]}

    return respond


def _planning_node(service: PlanningService) -> Callable[[_WorkflowState], object]:
    async def plan(state: _WorkflowState) -> dict[str, object]:
        analyzed_request = state.get("analyzed_request")
        if not isinstance(analyzed_request, AnalyzedRequest):
            raise ValueError("A prepared request is required for planning")
        planning_input = PlanningInput(
            analysis=analyzed_request.analysis,
            request=analyzed_request.request,
        )
        planning_result = await service.plan(planning_input)
        updates: dict[str, object] = {"planning_result": planning_result}
        if planning_result.disposition == "clarification_required":
            if not planning_result.clarification_question:
                raise ValueError("Clarification planning result has no question")
            updates["messages"] = [AIMessage(content=planning_result.clarification_question)]
        elif planning_result.disposition == "unsupported":
            if planning_result.message is None:
                raise ValueError("Unsupported planning result has no safe message")
            updates["messages"] = [AIMessage(content=planning_result.message)]
        return updates

    return plan


def _dag_executor_node(
    scheduler: DagScheduler,
    *,
    pause_on_approval: bool = True,
) -> Callable[[_WorkflowState], object]:
    if not isinstance(scheduler, DagScheduler):
        raise TypeError(
            f"_dag_executor_node requires a DagScheduler, got {type(scheduler).__name__}"
        )

    async def execute(state: _WorkflowState) -> dict[str, DagExecutionState]:
        planning_result = state.get("planning_result")
        if not isinstance(planning_result, PlanningResult):
            raise ValueError("A valid planning result is required for DAG execution")
        if planning_result.disposition != "ready" or planning_result.plan is None:
            raise ValueError(
                "A ready planning result with a validated plan is required for DAG execution"
            )

        user_context = state.get("user_context")
        raw_ticket_id = state.get("ticket_id")
        active_ticket_id = (
            raw_ticket_id.strip()
            if isinstance(raw_ticket_id, str) and raw_ticket_id.strip()
            else None
        )
        extra_kwargs: dict[str, Any] = {}
        if not pause_on_approval and type(scheduler) is DagScheduler:
            extra_kwargs["pause_on_approval"] = False
        if active_ticket_id is not None or type(scheduler) is DagScheduler:
            extra_kwargs["active_ticket_id"] = active_ticket_id
        dag_execution_state = await scheduler.execute_dag(
            planning_result.plan,
            user_context=user_context,
            **extra_kwargs,
        )
        return {"dag_execution_state": dag_execution_state}

    return execute


def _needs_dag_rehydration(state: DagExecutionState) -> bool:
    if isinstance(state.plan, Mapping) or isinstance(state.pending_approval, Mapping):
        return True
    return any(isinstance(res, Mapping) for res in state.task_results.values())


def _coerce_dag_state(value: object) -> DagExecutionState:
    """Reconstruct DagExecutionState cleanly after checkpoint deserialization."""
    if isinstance(value, DagExecutionState):
        if _needs_dag_rehydration(value):
            raw: dict[str, Any] = {
                "plan": (
                    value.plan
                    if isinstance(value.plan, Mapping)
                    else value.plan.model_dump(mode="json")
                ),
                "task_statuses": dict(value.task_statuses),
                "task_results": {
                    k: (v if isinstance(v, Mapping) else v.model_dump(mode="json"))
                    for k, v in value.task_results.items()
                },
                "pending_approval": (
                    value.pending_approval
                    if value.pending_approval is None or isinstance(value.pending_approval, Mapping)
                    else value.pending_approval.model_dump(mode="json")
                ),
            }
            return DagExecutionState.model_validate_json(json.dumps(raw))
        return value
    if isinstance(value, Mapping):
        return DagExecutionState.model_validate_json(json.dumps(dict(value)))
    raise ValueError("A valid DAG execution state is required")


def _coerce_planning_result(value: object) -> object:
    if isinstance(value, PlanningResult):
        if isinstance(value.plan, Mapping):
            raw = {
                "disposition": value.disposition,
                "plan": dict(value.plan),
                "clarification_question": value.clarification_question,
                "message": value.message,
            }
            return PlanningResult.model_validate_json(json.dumps(raw))
        return value
    if isinstance(value, Mapping):
        return PlanningResult.model_validate_json(json.dumps(dict(value)))
    return value


def _coerce_user_context(value: object) -> TrustedUserContext | None:
    if value is None or isinstance(value, TrustedUserContext):
        return value
    if isinstance(value, Mapping):
        return TrustedUserContext.model_validate_json(json.dumps(dict(value)))
    return None


def _dag_hitl_gate_node(
    scheduler: DagScheduler,
) -> Callable[[_WorkflowState], object]:
    async def gate(state: _WorkflowState) -> dict[str, object]:
        dag_state = _coerce_dag_state(state.get("dag_execution_state"))
        if dag_state.pending_approval is None:
            raise ValueError("A pending-approval DAG execution state is required at HITL gate")

        pending = (
            dag_state.pending_approval
            if isinstance(dag_state.pending_approval, PendingApprovalOperation)
            else PendingApprovalOperation.model_validate(dag_state.pending_approval, strict=False)
        )
        user_ctx = _coerce_user_context(state.get("user_context"))
        decision_payload = interrupt(
            {
                "type": "refund_approval_required",
                "mode": "deep",
                "task_id": pending.task_id,
                "invoice_id": pending.invoice_id,
                "amount": pending.amount,
                "reason": pending.reason,
                "idempotency_key": pending.idempotency_key,
            }
        )

        raw_ticket_id = state.get("ticket_id")
        active_ticket_id = (
            raw_ticket_id.strip()
            if isinstance(raw_ticket_id, str) and raw_ticket_id.strip()
            else None
        )
        resume_kwargs: dict[str, Any] = {"user_context": user_ctx}
        if active_ticket_id is not None or type(scheduler) is DagScheduler:
            resume_kwargs["active_ticket_id"] = active_ticket_id
        if (
            not isinstance(decision_payload, Mapping)
            or decision_payload.get("decision") != "approved"
        ):
            updated_state = await scheduler.resume_pending_approval(
                dag_state,
                decision="rejected",
                **resume_kwargs,
            )
            return {
                "dag_execution_state": updated_state,
                "approval_status": "rejected",
            }

        from support_agent_orchestrator.application.specialist_executor import (
            get_request_approval_token,
        )

        if get_request_approval_token() is None:
            raise SpecialistExecutionError(
                "Approved refund resume requires a valid approval token"
            )

        updated_state = await scheduler.resume_pending_approval(
            dag_state,
            decision="approved",
            **resume_kwargs,
        )
        return {
            "dag_execution_state": updated_state,
            "approval_status": "approved",
        }

    return gate


def _dag_executor_route(state: _WorkflowState) -> Literal["dag_hitl_gate", "aggregator"]:
    dag_execution_state = _coerce_dag_state(state.get("dag_execution_state"))
    if dag_execution_state.pending_approval is not None:
        return "dag_hitl_gate"
    return "aggregator"


def _aggregator_node(
    aggregator: ResultAggregator,
    synthesizer: ResponseSynthesizer,
) -> Callable[[_WorkflowState], object]:
    async def aggregate(state: _WorkflowState) -> dict[str, object]:
        planning_result = _coerce_planning_result(state.get("planning_result"))
        raw_dag = state.get("dag_execution_state")
        dag_execution_state = (
            _coerce_dag_state(raw_dag)
            if isinstance(raw_dag, (DagExecutionState, Mapping))
            else raw_dag
        )

        if not isinstance(planning_result, PlanningResult) or planning_result.plan is None:
            raise ValueError("A valid planning result with a plan is required for aggregation")
        if not isinstance(dag_execution_state, DagExecutionState):
            raise ValueError("A valid DAG execution state is required for aggregation")

        channel: ConversationChannel = (
            "copilot" if state.get("conversation_channel") == "copilot" else "customer"
        )
        agg_input = AggregatorInput(
            plan=planning_result.plan,
            execution_state=dag_execution_state,
            user_context=_coerce_user_context(state.get("user_context")),
            conversation_channel=channel,
        )
        aggregated_outcome = await aggregator.aggregate(agg_input)
        response_text = await synthesizer.synthesize(
            aggregated_outcome,
            account_preferences=state.get("account_preferences", ()),
        )

        return {
            "aggregated_outcome": aggregated_outcome,
            "messages": [AIMessage(content=response_text)],
        }

    return aggregate


def _planner_route(state: _WorkflowState) -> Literal["dag_executor", "end"]:
    planning_result = state.get("planning_result")
    if not isinstance(planning_result, PlanningResult):
        raise ValueError("Planning node did not produce a valid planning result")
    if planning_result.disposition == "ready":
        return "dag_executor"
    if planning_result.disposition in ("clarification_required", "unsupported"):
        return "end"
    raise ValueError(f"Unknown planning disposition: {planning_result.disposition}")


def _active_agent_route(state: AgentState) -> ActiveAgent:
    active_agent = state["active_agent"]
    if active_agent is None:
        raise ValueError("Supervisor did not select an active agent")
    return active_agent


def _node_callable(node: object) -> object:
    if isinstance(node, SpecialistNode):

        async def invoke(state: _WorkflowState) -> dict[str, object]:
            return await node(state)

        return invoke
    return node


def _async_supervisor(supervisor: Supervisor) -> Callable[..., object]:
    async def invoke(state: _WorkflowState) -> dict[str, object]:
        return await supervisor.aroute(state)

    return invoke


async def _active_agent_route_async(state: _WorkflowState) -> ActiveAgent:
    return _active_agent_route(state)
