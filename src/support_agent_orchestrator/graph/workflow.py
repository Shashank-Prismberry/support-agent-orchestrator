"""Central LangGraph construction for AGT-1.1."""

import json
import time
from collections.abc import Callable, Mapping
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command, StateSnapshot, interrupt

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.conversational import generate_conversational_response
from support_agent_orchestrator.application.domain_classifier import (
    HybridDomainClassifier,
    emit_domain_guardrail_telemetry,
    enforce_domain_safe_output,
)
from support_agent_orchestrator.application.planning import (
    PlanningResult,
    PlanningService,
    validate_plan_proposal,
)
from support_agent_orchestrator.application.prompts import (
    reset_request_caller_can_issue_refund,
    set_request_caller_can_issue_refund,
)
from support_agent_orchestrator.application.request_analysis import (
    AnalyzedRequest,
    RequestAnalysisService,
    request_authorized_kb_tiers,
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
from support_agent_orchestrator.domain.domain_guardrail import (
    DEFAULT_AMBIGUOUS_CLARIFICATION,
    DEFAULT_CUSTOMER_REFUSAL_MESSAGE,
    DomainGuardrailDecision,
    resolve_organization_domain_config,
)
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
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter


class _WorkflowState(AgentState):
    """Private graph state for prepared analysis, planning, DAG execution, and aggregation."""

    analyzed_request: AnalyzedRequest | None
    domain_decision: DomainGuardrailDecision | None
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
            structured_result: dict[str, Any] | None = None
            if (
                planning_result.disposition == "ready"
                and isinstance(coerced_dag, DagExecutionState)
                and len(coerced_dag.task_results) == 1
            ):
                only_res = next(iter(coerced_dag.task_results.values()))
                if (
                    getattr(only_res, "status", None) == "succeeded"
                    and isinstance(getattr(only_res, "ui_result", None), Mapping)
                ):
                    structured_result = dict(only_res.ui_result)
            return WorkflowResult(
                state=public_state,
                disposition=planning_result.disposition,
                plan=planning_result.plan,
                clarification_question=planning_result.clarification_question,
                dag_execution=coerced_dag,
                aggregated_outcome=result.get("aggregated_outcome"),
                last_task_result=result.get("last_task_result"),
                structured_result=structured_result,
            )

        domain_decision = _coerce_domain_decision(result.get("domain_decision"))
        if domain_decision is not None and domain_decision.outcome == "refuse":
            return WorkflowResult(
                state=public_state,
                disposition="domain_refused",
                last_task_result=result.get("last_task_result"),
            )
        if domain_decision is not None and domain_decision.outcome == "clarify":
            return WorkflowResult(
                state=public_state,
                disposition="clarification_required",
                clarification_question=domain_decision.clarification_question
                or DEFAULT_AMBIGUOUS_CLARIFICATION,
                last_task_result=result.get("last_task_result"),
            )

        analyzed_request = result.get("analyzed_request")
        if not isinstance(analyzed_request, AnalyzedRequest):
            raise ValueError("Workflow did not produce a validated request analysis")
        if analyzed_request.analysis.mode == "deep":
            raise ValueError("Deep request did not produce a planning result")
        last_task_result = result.get("last_task_result")
        quick_structured_result: dict[str, Any] | None = None
        last_status = (
            last_task_result.get("status")
            if isinstance(last_task_result, Mapping)
            else getattr(last_task_result, "status", None)
        )
        last_ui = (
            last_task_result.get("ui_result")
            if isinstance(last_task_result, Mapping)
            else getattr(last_task_result, "ui_result", None)
        )
        if last_status == "succeeded" and isinstance(last_ui, Mapping):
            quick_structured_result = dict(last_ui)
        return WorkflowResult(
            state=public_state,
            disposition=analyzed_request.analysis.mode,
            dag_execution=result.get("dag_execution_state"),
            aggregated_outcome=result.get("aggregated_outcome"),
            last_task_result=last_task_result,
            structured_result=quick_structured_result,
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
            "domain_decision": None,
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
    graph.add_node("domain_refusal", _domain_refusal_node())
    graph.add_node("domain_clarification", _domain_clarification_node())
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
            "domain_refusal": "domain_refusal",
            "domain_clarification": "domain_clarification",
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
    graph.add_edge("domain_refusal", END)
    graph.add_edge("domain_clarification", END)
    return OrchestrationGraph(
        graph.compile(checkpointer=checkpointer),
        has_checkpointer=has_checkpointer,
    )


def _coerce_domain_decision(value: object) -> DomainGuardrailDecision | None:
    if value is None or isinstance(value, DomainGuardrailDecision):
        return value
    if isinstance(value, Mapping):
        return DomainGuardrailDecision.model_validate_json(json.dumps(dict(value)))
    return None


def _state_with_in_scope_request(state: _WorkflowState) -> _WorkflowState:
    """Replace the final HumanMessage with the sanitized in-scope segment on MIXED_INTENT."""
    decision = _coerce_domain_decision(state.get("domain_decision"))
    if decision is None or decision.outcome != "allow_partial" or not decision.in_scope_request:
        return state
    msgs = list(state["messages"])
    for idx in range(len(msgs) - 1, -1, -1):
        if isinstance(msgs[idx], HumanMessage):
            msgs[idx] = HumanMessage(content=decision.in_scope_request, id=msgs[idx].id)
            break
    copied = dict(state)
    copied["messages"] = msgs
    return copied  # type: ignore[return-value]


def _finalize_node_output(
    output: dict[str, object],
    *,
    state: _WorkflowState,
    rag_called: bool,
    mcp_called: bool,
    answer_generation_called: bool,
) -> dict[str, object]:
    decision = _coerce_domain_decision(state.get("domain_decision"))
    user_context = _coerce_user_context(state.get("user_context"))
    channel: ConversationChannel = (
        "copilot" if state.get("conversation_channel") == "copilot" else "customer"
    )
    if user_context is not None and isinstance(output.get("messages"), list):
        updated_msgs = list(output["messages"])  # type: ignore[arg-type]
        if updated_msgs and isinstance(updated_msgs[-1], AIMessage):
            raw_content = str(updated_msgs[-1].content or "")
            safe_content = enforce_domain_safe_output(
                raw_content,
                decision=decision,
                user_context=user_context,
                channel=channel,
            )
            if safe_content != raw_content:
                updated_msgs[-1] = AIMessage(content=safe_content)
                output = {**output, "messages": updated_msgs}

    if user_context is not None and decision is not None:
        correlation_id = str(state.get("thread_id") or "direct-graph")
        emit_domain_guardrail_telemetry(
            correlation_id=correlation_id,
            org_id=user_context.org_id,
            user_role=user_context.role,
            classification=decision.classification,
            routing_decision=decision.outcome,
            classification_latency_ms=0.0,
            rag_called=rag_called,
            mcp_called=mcp_called,
            answer_generation_called=answer_generation_called,
            refused=(decision.outcome == "refuse"),
        )
    return output


def _request_analyzer_node(
    service: RequestAnalysisService,
) -> Callable[[_WorkflowState], object]:
    classifier = HybridDomainClassifier()

    async def analyze(state: _WorkflowState) -> dict[str, object]:
        t0 = time.perf_counter()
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
        user_context = _coerce_user_context(state.get("user_context"))
        channel: ConversationChannel = (
            "copilot" if state.get("conversation_channel") == "copilot" else "customer"
        )
        correlation_id = str(state.get("thread_id") or "direct-graph")

        pre_decision: DomainGuardrailDecision | None = None
        domain_summary: str | None = None
        if user_context is not None:
            pre_decision = classifier.pre_classify(
                raw_message=current_request.content,
                user_context=user_context,
                channel=channel,
                conversation_context=context,
                active_ticket_id=active_ticket_id,
            )
            if pre_decision.outcome in {"refuse", "clarify"}:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                emit_domain_guardrail_telemetry(
                    correlation_id=correlation_id,
                    org_id=user_context.org_id,
                    user_role=user_context.role,
                    classification=pre_decision.classification,
                    routing_decision=pre_decision.outcome,
                    classification_latency_ms=latency_ms,
                    rag_called=False,
                    mcp_called=False,
                    answer_generation_called=False,
                    refused=(pre_decision.outcome == "refuse"),
                )
                return {"domain_decision": pre_decision}
            domain_summary = resolve_organization_domain_config(
                user_context.org_id,
                user_context.domain_config,
            ).to_prompt_summary()

        effective_request = (
            pre_decision.in_scope_request
            if (
                pre_decision is not None
                and pre_decision.outcome == "allow_partial"
                and pre_decision.in_scope_request
            )
            else current_request.content
        )

        analyze_kwargs: dict[str, Any] = {}
        if active_ticket_id is not None:
            analyze_kwargs["active_ticket_id"] = active_ticket_id
        if domain_summary is not None:
            analyze_kwargs["organization_domain_summary"] = domain_summary
        with request_authorized_kb_tiers(
            user_context.authorized_kb_tiers if user_context is not None else None
        ):
            analyzed_request = await service.analyze_with_input(
                effective_request,
                context,
                **analyze_kwargs,
            )

        final_decision = pre_decision
        if user_context is not None and pre_decision is not None:
            final_decision = classifier.reconcile_post_analysis(
                pre_decision=pre_decision,
                analysis=analyzed_request.analysis,
                user_context=user_context,
                channel=channel,
            )
            if (
                final_decision.outcome == "allow_partial"
                and final_decision.in_scope_request
                and final_decision.in_scope_request != analyzed_request.request.current_request
            ):
                analyzed_request = AnalyzedRequest(
                    analysis=analyzed_request.analysis,
                    request=RequestAnalysisInput(
                        current_request=final_decision.in_scope_request,
                        conversation_context=analyzed_request.request.conversation_context,
                        active_ticket_id=analyzed_request.request.active_ticket_id,
                    ),
                )
            if final_decision.outcome in {"refuse", "clarify"}:
                latency_ms = (time.perf_counter() - t0) * 1000.0
                emit_domain_guardrail_telemetry(
                    correlation_id=correlation_id,
                    org_id=user_context.org_id,
                    user_role=user_context.role,
                    classification=final_decision.classification,
                    routing_decision=final_decision.outcome,
                    classification_latency_ms=latency_ms,
                    rag_called=False,
                    mcp_called=False,
                    answer_generation_called=False,
                    refused=(final_decision.outcome == "refuse"),
                )

        return {"analyzed_request": analyzed_request, "domain_decision": final_decision}

    return analyze


async def _request_analysis_route(
    state: _WorkflowState,
) -> Literal["domain_refusal", "domain_clarification", "conversational", "quick", "context", "deep"]:
    decision = _coerce_domain_decision(state.get("domain_decision"))
    if decision is not None:
        if decision.outcome == "refuse":
            return "domain_refusal"
        if decision.outcome == "clarify":
            return "domain_clarification"
    analyzed_request = state.get("analyzed_request")
    if not isinstance(analyzed_request, AnalyzedRequest):
        raise ValueError("Request analysis did not produce a validated result")
    return analyzed_request.analysis.mode


def _domain_refusal_node() -> Callable[[_WorkflowState], object]:
    async def refuse(state: _WorkflowState) -> dict[str, list[AIMessage]]:
        decision = _coerce_domain_decision(state.get("domain_decision"))
        msg = (
            decision.refusal_message
            if decision is not None and decision.refusal_message
            else DEFAULT_CUSTOMER_REFUSAL_MESSAGE
        )
        return {"messages": [AIMessage(content=msg)]}

    return refuse


def _domain_clarification_node() -> Callable[[_WorkflowState], object]:
    async def clarify(state: _WorkflowState) -> dict[str, list[AIMessage]]:
        decision = _coerce_domain_decision(state.get("domain_decision"))
        msg = (
            decision.clarification_question
            if decision is not None and decision.clarification_question
            else DEFAULT_AMBIGUOUS_CLARIFICATION
        )
        return {"messages": [AIMessage(content=msg)]}

    return clarify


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
        decision = _coerce_domain_decision(state.get("domain_decision"))
        user_context = _coerce_user_context(state.get("user_context"))
        channel: ConversationChannel = (
            "copilot" if state.get("conversation_channel") == "copilot" else "customer"
        )
        response = await generate_conversational_response(
            generator,
            current_request.content,
            account_preferences=state.get("account_preferences", ()),
            user_context=user_context,
            channel=channel,
            domain_decision=decision,
        )
        return {"messages": [response]}

    return respond


def _ensure_active_ticket_billing_dependency(
    planning_result: PlanningResult,
    active_ticket_id: str | None,
) -> PlanningResult:
    """Ensure billing tasks on an active ticket depend on the ticket lookup triage task."""
    if (
        not active_ticket_id
        or planning_result.disposition != "ready"
        or planning_result.plan is None
    ):
        return planning_result

    tasks = planning_result.plan.tasks
    triage_task = next((t for t in tasks if t.specialist == "triage"), None)
    if triage_task is None:
        return planning_result

    updated = False
    new_tasks = []
    for task in tasks:
        if (
            task.specialist == "billing"
            and not task.depends_on
            and task.task_id != triage_task.task_id
            and task.task_id not in triage_task.depends_on
        ):
            new_tasks.append(task.model_copy(update={"depends_on": (triage_task.task_id,)}))
            updated = True
        else:
            new_tasks.append(task)

    if not updated:
        return planning_result

    from support_agent_orchestrator.domain.planning import PlanProposal

    revalidated = validate_plan_proposal(
        PlanProposal(disposition="ready", tasks=tuple(new_tasks))
    )
    return PlanningResult(disposition="ready", plan=revalidated)


def _planning_node(service: PlanningService) -> Callable[[_WorkflowState], object]:
    async def plan(state: _WorkflowState) -> dict[str, object]:
        analyzed_request = state.get("analyzed_request")
        if not isinstance(analyzed_request, AnalyzedRequest):
            raise ValueError("A prepared request is required for planning")
        user_context = _coerce_user_context(state.get("user_context"))
        caller_can_issue_refund: bool | None = None
        if user_context is not None:
            perms = set(user_context.permissions)
            caller_can_issue_refund = "*" in perms or "refund.issue" in perms
        planning_input = PlanningInput(
            analysis=analyzed_request.analysis,
            request=analyzed_request.request,
        )
        token = set_request_caller_can_issue_refund(caller_can_issue_refund)
        try:
            planning_result = await service.plan(planning_input)
        finally:
            reset_request_caller_can_issue_refund(token)
        planning_result = _ensure_active_ticket_billing_dependency(
            planning_result,
            analyzed_request.request.active_ticket_id,
        )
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
        used_rag = any(
            getattr(ev, "source_type", None) == "kb_passage"
            for ev in getattr(aggregated_outcome, "evidence", ())
        )
        used_mcp = any(
            getattr(ev, "source_type", None) != "kb_passage"
            for ev in getattr(aggregated_outcome, "evidence", ())
        )
        return _finalize_node_output(
            {
                "aggregated_outcome": aggregated_outcome,
                "messages": [AIMessage(content=response_text)],
            },
            state=state,
            rag_called=used_rag,
            mcp_called=used_mcp,
            answer_generation_called=True,
        )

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
            effective_state = _state_with_in_scope_request(state)
            result = await node(effective_state)
            if isinstance(result, dict):
                return _finalize_node_output(
                    result,
                    state=state,
                    rag_called=(node.agent_name == "knowledge"),
                    mcp_called=(node.agent_name in {"triage", "billing"}),
                    answer_generation_called=True,
                )
            return result

        return invoke
    return node


def _async_supervisor(supervisor: Supervisor) -> Callable[..., object]:
    async def invoke(state: _WorkflowState) -> dict[str, object]:
        return await supervisor.aroute(_state_with_in_scope_request(state))

    return invoke


async def _active_agent_route_async(state: _WorkflowState) -> ActiveAgent:
    return _active_agent_route(state)
