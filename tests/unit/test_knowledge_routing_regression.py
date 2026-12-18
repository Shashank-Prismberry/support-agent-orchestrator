"""Regression tests ensuring policy questions reach the knowledge specialist and RAG."""

from __future__ import annotations

from uuid import UUID

import pytest
from langchain_core.messages import HumanMessage

from support_agent_orchestrator.application.knowledge import KnowledgeRetrievalService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.domain.execution import TaskResult
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.knowledge import (
    KnowledgeAccessScope,
    KnowledgePassage,
    KnowledgeRetrievalResult,
)
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.supervisor_router import (
    SUPERVISOR_ROUTING_SYSTEM_PROMPT,
    LangChainSupervisorRouter,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.execution import SpecialistTaskExecutor, SpecialistTaskRequest
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import RoutingInput, RoutingMessage


class _RecordingAnalyzer:
    def __init__(self, analysis: RequestAnalysis) -> None:
        self._analysis = analysis

    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        return self._analysis


class _RecordingRouter:
    def __init__(self, destination: str) -> None:
        self.destination = destination
        self.received_inputs: list[RoutingInput] = []

    async def route(self, routing_input: RoutingInput) -> object:
        self.received_inputs.append(routing_input)
        return self.destination


class _UnusedPlanner:
    async def plan(self, request: PlanningInput):
        raise AssertionError("Planner must not run for quick knowledge queries")


class _UnusedExecutor(SpecialistTaskExecutor):
    async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
        raise AssertionError("DAG executor must not run for quick knowledge queries")


class _CapturingGenerator:
    def __init__(self, response: str) -> None:
        self.response = response
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> object:
        self.requests.append(request)
        return self.response


class _UnusedGenerator:
    async def generate(self, request: GenerationRequest) -> object:
        raise AssertionError("This specialist must not run")


class _RecordingKnowledgeRetriever:
    def __init__(self, passages: tuple[KnowledgePassage, ...]) -> None:
        self.passages = passages
        self.calls: list[tuple[str, int | None, KnowledgeAccessScope]] = []

    async def retrieve(
        self,
        query: str,
        *,
        limit: int | None = 5,
        scope: KnowledgeAccessScope,
    ) -> KnowledgeRetrievalResult:
        self.calls.append((query, limit, scope))
        return KnowledgeRetrievalResult(results=self.passages)


class _FakeStructuredRouterModel:
    def __init__(self, specialist: str) -> None:
        self._specialist = specialist
        self.calls: list[object] = []

    async def ainvoke(self, messages: object) -> dict[str, str]:
        self.calls.append(messages)
        return {"specialist": self._specialist, "reason": "Matched policy domain"}


class _FakeRouterChatModel:
    def __init__(self, structured_model: _FakeStructuredRouterModel) -> None:
        self._structured = structured_model

    def with_structured_output(self, _schema: object) -> _FakeStructuredRouterModel:
        return self._structured


@pytest.mark.parametrize(
    ("query", "doc_title", "doc_content"),
    [
        (
            "Who is authorized to approve refunds of 50, 200, and 500 in local currency?",
            "customer_refund_policy",
            "Up to 75.00: Customer Support Agent; 75.01 to 300.00: Customer Support Team Lead; "
            "Above 300.00: Customer Support Manager with Finance Department sign-off.",
        ),
        (
            "What does the inventory management SOP require before marking an SKU out of stock?",
            "inventory_management_sop",
            "Cycle counts must be reconciled by warehouse ops before marking an SKU out of stock.",
        ),
    ],
)
@pytest.mark.asyncio
async def test_policy_questions_preserve_knowledge_route_and_pass_rag_evidence_to_llm(
    trusted_context,
    query: str,
    doc_title: str,
    doc_content: str,
) -> None:
    """Analyzer's required_specialists=('knowledge',) overrides router bias toward billing."""
    passage = KnowledgePassage(
        document_id=UUID("b06db366-7c50-48de-abdc-a1dd73a26941"),
        chunk_index=11,
        title=doc_title,
        content=doc_content,
        access_level="public",
        similarity_score=0.55,
    )
    retriever = _RecordingKnowledgeRetriever((passage,))
    knowledge_gen = _CapturingGenerator(f"Grounded answer from {doc_title}")
    router = _RecordingRouter("billing")

    graph = build_orchestration_graph(
        router,
        analyzer=_RecordingAnalyzer(
            RequestAnalysis(
                mode="quick",
                intent="knowledge",
                requested_outcomes=(f"Answer policy question from {doc_title}",),
                required_specialists=("knowledge",),
            )
        ),
        planning_service=PlanningService(_UnusedPlanner()),
        conversational_generator=_UnusedGenerator(),
        specialists=build_specialist_nodes(
            triage=_UnusedGenerator(),
            knowledge=knowledge_gen,
            billing=_UnusedGenerator(),
            knowledge_service=KnowledgeRetrievalService(retriever),
        ),
        dag_scheduler=DagScheduler(_UnusedExecutor()),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(
            user_context=trusted_context,
            messages=[HumanMessage(content=query)],
        )
    )

    assert result.state["active_agent"] == "knowledge"
    assert len(router.received_inputs) == 1
    assert router.received_inputs[0].intent == "knowledge"
    assert router.received_inputs[0].required_specialists == ("knowledge",)

    assert len(retriever.calls) == 1
    called_query, _, scope = retriever.calls[0]
    assert called_query == query
    assert scope.org_id == trusted_context.org_id
    assert scope.authorized_kb_tiers == trusted_context.authorized_kb_tiers

    assert len(knowledge_gen.requests) == 1
    llm_messages = [m.content for m in knowledge_gen.requests[0].messages]
    assert any("BEGIN RETRIEVED KNOWLEDGE PASSAGES" in m and doc_content in m for m in llm_messages)
    assert result.last_task_result is not None
    assert len(result.last_task_result.evidence) == 1
    assert result.last_task_result.evidence[0].source_type == "kb_passage"


@pytest.mark.asyncio
async def test_actual_billing_operation_still_routes_to_billing(trusted_context) -> None:
    """Invoice/refund requests with required_specialists=('billing',) still hit billing."""
    billing_gen = _CapturingGenerator("Please provide the invoice ID or allow me to list invoices.")
    retriever = _RecordingKnowledgeRetriever(())
    router = _RecordingRouter("billing")

    graph = build_orchestration_graph(
        router,
        analyzer=_RecordingAnalyzer(
            RequestAnalysis(
                mode="quick",
                intent="billing",
                requested_outcomes=("Process customer refund for invoice INV-500",),
                required_specialists=("billing",),
            )
        ),
        planning_service=PlanningService(_UnusedPlanner()),
        conversational_generator=_UnusedGenerator(),
        specialists=build_specialist_nodes(
            triage=_UnusedGenerator(),
            knowledge=_UnusedGenerator(),
            billing=billing_gen,
            knowledge_service=KnowledgeRetrievalService(retriever),
        ),
        dag_scheduler=DagScheduler(_UnusedExecutor()),
    )

    result = await graph.ainvoke(
        create_internal_graph_input(
            user_context=trusted_context,
            messages=[HumanMessage(content="I need a refund for invoice INV-500")],
        )
    )

    assert result.state["active_agent"] == "billing"
    assert len(billing_gen.requests) == 1
    assert retriever.calls == []


@pytest.mark.asyncio
async def test_supervisor_router_formats_analysis_hints_and_distinguishes_policy_prompts() -> None:
    structured = _FakeStructuredRouterModel("knowledge")
    router = LangChainSupervisorRouter(chat_model=_FakeRouterChatModel(structured))  # type: ignore[arg-type]

    selected = await router.route(
        RoutingInput(
            messages=(
                RoutingMessage(
                    role="human",
                    content=(
                        "Who is authorized to approve refunds of 50, 200, and 500 "
                        "in local currency?"
                    ),
                ),
            ),
            intent="knowledge",
            required_specialists=("knowledge",),
        )
    )

    assert selected == "knowledge"
    assert "policy/SOP lookups" in SUPERVISOR_ROUTING_SYSTEM_PROMPT
    assert "NOT general policy or approval-limit lookups" in SUPERVISOR_ROUTING_SYSTEM_PROMPT
    human_prompt = structured.calls[0][1].content
    assert "Request analysis intent: knowledge" in human_prompt
    assert "Request analysis required_specialists: knowledge" in human_prompt
