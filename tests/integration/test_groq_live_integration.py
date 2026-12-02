"""Controlled live Groq integration verification for production LLM adapters and graph.

Run explicitly with:
    .venv/bin/python3 -m pytest tests/integration/test_groq_live_integration.py -m live -s
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.specialist_executor import (
    request_auth_token,
)
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.aggregation import (
    AggregatedEvidence,
    AggregatedExecutionOutcome,
    TaskOutcomeSummary,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import EvidenceRef
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.production import build_production_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.conversational_generator import (
    LangChainConversationalGenerator,
)
from support_agent_orchestrator.infrastructure.adapters.execution_planner import (
    LangChainExecutionPlanner,
)
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.infrastructure.adapters.request_analyzer import (
    LangChainRequestAnalyzer,
)
from support_agent_orchestrator.infrastructure.adapters.response_synthesizer import (
    LangChainResponseSynthesizer,
)
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    LangChainSpecialistGenerator,
)
from support_agent_orchestrator.infrastructure.adapters.supervisor_router import (
    LangChainSupervisorRouter,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput
from support_agent_orchestrator.ports.mcp import MCPToolClient
from support_agent_orchestrator.ports.planning import PlanningInput
from support_agent_orchestrator.ports.routing import RoutingInput, RoutingMessage

pytestmark = pytest.mark.live


def _get_live_settings() -> Settings:
    settings = Settings()  # type: ignore[call-arg]
    if (
        settings.groq_api_key is None
        or not settings.groq_api_key.get_secret_value().strip()
        or not (settings.groq_model or "").strip()
    ):
        pytest.skip("GROQ_API_KEY and GROQ_MODEL must be configured for live Groq tests.")
    return settings


def _make_user_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=UUID("bbbbbbb1-1111-1111-1111-111111111111"),
        email="bob@orga.com",
        full_name="Bob Agent",
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org", "ticket.write:org", "refund.issue"),
        authorized_kb_tiers=("public", "internal_staff"),
    )


class _FakeMCPClient(MCPToolClient):
    """Deterministic fake MCP client that never touches a real MCP server or Backend."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[dict[str, Any]]:
        return [
            {"name": "get_ticket_details", "description": "Get ticket details by ID"},
            {"name": "search_tickets", "description": "Search tickets"},
        ]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        auth_token: str,
    ) -> object:
        assert auth_token
        args = dict(arguments or {})
        self.calls.append((name, args))
        if name == "get_ticket_details":
            return SimpleNamespace(
                success=True,
                is_error=False,
                error=None,
                data={
                    "ticket_id": args.get("ticket_id", "TKT-101"),
                    "status": "open",
                    "priority": "high",
                    "subject": "Cannot access billing portal",
                },
            )
        if name == "search_tickets":
            return SimpleNamespace(
                success=True,
                is_error=False,
                error=None,
                data={
                    "tickets": [
                        {"ticket_id": "TKT-101", "status": "open", "subject": "Billing portal"},
                    ]
                },
            )
        raise AssertionError(f"Unexpected or protected tool call in live Groq test: {name}")


@pytest.fixture(scope="module")
def shared_live_model():
    settings = _get_live_settings()
    return ChatModelFactory(settings).create_chat_model()


async def test_live_request_analyzer(shared_live_model) -> None:
    analyzer = LangChainRequestAnalyzer(chat_model=shared_live_model)
    cases = [
        ("Hello, thanks for your help!", "conversational"),
        ("What is the status of ticket TKT-101?", "quick"),
        (
            "Please check ticket TKT-101, search for any related billing tickets, "
            "and summarize what happened.",
            "deep",
        ),
    ]
    for text, expected in cases:
        t0 = time.perf_counter()
        result = await analyzer.analyze(
            RequestAnalysisInput(current_request=text, conversation_context=())
        )
        elapsed = time.perf_counter() - t0
        print(f"[RequestAnalyzer] '{text[:30]}...' -> {result.mode} ({elapsed:.2f}s)")
        assert isinstance(result, RequestAnalysis)
        if expected == "conversational":
            assert result.mode == "conversational"


async def test_live_supervisor_router(shared_live_model) -> None:
    router = LangChainSupervisorRouter(chat_model=shared_live_model)
    cases = [
        ("Check status of ticket TKT-101", "triage"),
        ("How do I reset my API key in the portal?", "knowledge"),
        ("I need a refund for invoice INV-500", "billing"),
    ]
    for text, expected in cases:
        t0 = time.perf_counter()
        decision = await router.route(
            RoutingInput(
                messages=(RoutingMessage(role="human", content=text),),
            )
        )
        elapsed = time.perf_counter() - t0
        print(f"[SupervisorRouter] '{text[:30]}...' -> {decision} ({elapsed:.2f}s)")
        assert decision in {"triage", "knowledge", "billing"}
        assert decision == expected


async def test_live_execution_planner(shared_live_model) -> None:
    planner = LangChainExecutionPlanner(chat_model=shared_live_model)
    service = PlanningService(planner)

    t0 = time.perf_counter()
    outcome = await service.plan(
        PlanningInput(
            analysis=RequestAnalysis(
                mode="deep",
                intent="mixed",
                requested_outcomes=(
                    "Check ticket TKT-101 details",
                    "Search for related billing tickets",
                ),
            ),
            request=RequestAnalysisInput(
                current_request=(
                    "Check ticket TKT-101 details and also search for any related billing tickets."
                ),
                conversation_context=(),
            ),
        )
    )
    elapsed = time.perf_counter() - t0
    print(f"[ExecutionPlanner] ready -> {outcome.disposition} ({elapsed:.2f}s)")
    assert outcome.disposition == "ready"
    assert outcome.plan is not None
    assert len(outcome.plan.tasks) >= 1

    t1 = time.perf_counter()
    clarify = await service.plan(
        PlanningInput(
            analysis=RequestAnalysis(
                mode="deep",
                intent="general_support",
                requested_outcomes=("Resolve unspecified issue",),
            ),
            request=RequestAnalysisInput(
                current_request="Fix it please.",
                conversation_context=(),
            ),
        )
    )
    elapsed1 = time.perf_counter() - t1
    print(f"[ExecutionPlanner] ambiguous -> {clarify.disposition} ({elapsed1:.2f}s)")
    assert clarify.disposition in {"clarification_required", "ready", "unsupported"}


async def test_live_specialist_generator(shared_live_model) -> None:
    for specialist, prompt in [
        ("triage", "Check ticket TKT-101 details."),
        ("knowledge", "Explain how SSO works."),
        ("billing", "Issue a refund of $150 for invoice INV-999 because of duplicate charge."),
    ]:
        gen = LangChainSpecialistGenerator(specialist=specialist, chat_model=shared_live_model)
        t0 = time.perf_counter()
        decision = await gen.generate(
            GenerationRequest(
                system_instruction=f"You are the {specialist} specialist.",
                messages=(RoutingMessage(role="human", content=prompt),),
            )
        )
        elapsed = time.perf_counter() - t0
        print(f"[SpecialistGenerator:{specialist}] type={type(decision).__name__} ({elapsed:.2f}s)")
        assert isinstance(decision, (dict, str))
        assert decision


async def test_live_conversational_generator(shared_live_model) -> None:
    gen = LangChainConversationalGenerator(chat_model=shared_live_model)
    t0 = time.perf_counter()
    resp = await gen.generate(
        GenerationRequest(
            system_instruction="You are a helpful customer support assistant.",
            messages=(
                RoutingMessage(role="human", content="Hi there"),
                RoutingMessage(role="ai", content="Hello! How can I help you today?"),
                RoutingMessage(role="human", content="Thanks! That's all I needed."),
            ),
        )
    )
    elapsed = time.perf_counter() - t0
    print(f"[ConversationalGenerator] ({elapsed:.2f}s) -> {str(resp)[:60]}")
    assert str(resp).strip()


async def test_live_response_synthesizer(shared_live_model) -> None:
    synth = LangChainResponseSynthesizer(chat_model=shared_live_model)
    outcome = AggregatedExecutionOutcome(
        disposition="completed",
        task_outcomes=(
            TaskOutcomeSummary(
                task_id="task_1",
                specialist="triage",
                status="succeeded",
                summary="Ticket TKT-101 is open (billing portal access issue).",
            ),
        ),
        evidence=(
            AggregatedEvidence(
                task_id="task_1",
                evidence=EvidenceRef(
                    source_type="ticket",
                    identifier="TKT-101",
                    summary="Ticket TKT-101 status=open, priority=high",
                ),
            ),
        ),
    )
    t0 = time.perf_counter()
    result = await synth.synthesize(outcome)
    elapsed = time.perf_counter() - t0
    print(f"[ResponseSynthesizer] ({elapsed:.2f}s) -> {result[:60]}")
    assert result.strip()


async def test_live_graph_conversational(shared_live_model) -> None:
    fake_mcp = _FakeMCPClient()
    graph = build_production_orchestration_graph(
        chat_model=shared_live_model,
        mcp_client=fake_mcp,
    )
    user_ctx = _make_user_context()
    with request_auth_token("synthetic-jwt-for-fake-mcp"):
        t0 = time.perf_counter()
        conv_res = await graph.ainvoke(
            create_internal_graph_input(
                messages=[HumanMessage(content="Hello, how are you?")],
                user_context=user_ctx,
            )
        )
        print(f"[Graph:Conversational] ({time.perf_counter() - t0:.2f}s)")
        assert conv_res.state["messages"][-1].content
        assert len(fake_mcp.calls) == 0


async def test_live_graph_quick(shared_live_model) -> None:
    fake_mcp = _FakeMCPClient()
    graph = build_production_orchestration_graph(
        chat_model=shared_live_model,
        mcp_client=fake_mcp,
    )
    user_ctx = _make_user_context()
    with request_auth_token("synthetic-jwt-for-fake-mcp"):
        t1 = time.perf_counter()
        quick_res = await graph.ainvoke(
            create_internal_graph_input(
                messages=[HumanMessage(content="Get details for ticket TKT-101")],
                user_context=user_ctx,
            )
        )
        print(f"[Graph:Quick] ({time.perf_counter() - t1:.2f}s) calls={fake_mcp.calls}")
        assert quick_res.state["messages"][-1].content


async def test_live_graph_context(shared_live_model) -> None:
    fake_mcp = _FakeMCPClient()
    graph = build_production_orchestration_graph(
        chat_model=shared_live_model,
        mcp_client=fake_mcp,
    )
    user_ctx = _make_user_context()
    with request_auth_token("synthetic-jwt-for-fake-mcp"):
        t2 = time.perf_counter()
        ctx_res = await graph.ainvoke(
            create_internal_graph_input(
                messages=[
                    HumanMessage(content="I am looking at ticket TKT-101."),
                    AIMessage(content="Sure, what would you like to know about TKT-101?"),
                    HumanMessage(content="What is its current status?"),
                ],
                user_context=user_ctx,
            )
        )
        print(f"[Graph:Context] ({time.perf_counter() - t2:.2f}s) calls={fake_mcp.calls}")
        assert ctx_res.state["messages"][-1].content


async def test_live_graph_deep(shared_live_model) -> None:
    fake_mcp = _FakeMCPClient()
    graph = build_production_orchestration_graph(
        chat_model=shared_live_model,
        mcp_client=fake_mcp,
    )
    user_ctx = _make_user_context()
    with request_auth_token("synthetic-jwt-for-fake-mcp"):
        t3 = time.perf_counter()
        deep_res = await graph.ainvoke(
            create_internal_graph_input(
                messages=[
                    HumanMessage(
                        content=(
                            "Check ticket TKT-101 details, search for any related billing "
                            "tickets, and also explain our refund policy."
                        )
                    )
                ],
                user_context=user_ctx,
            )
        )
        disp = deep_res.aggregated_outcome and deep_res.aggregated_outcome.disposition
        print(
            f"[Graph:Deep] ({time.perf_counter() - t3:.2f}s) "
            f"disposition={disp} calls={fake_mcp.calls}"
        )
        if deep_res.plan:
            for t in deep_res.plan.tasks:
                print(f"  [Plan] {t.task_id} ({t.specialist}): {t.objective}")
        if deep_res.dag_execution:
            for tid, tr in deep_res.dag_execution.task_results.items():
                print(f"  [TaskResult] {tid}: status={tr.status} err={tr.safe_error_code}")
                print(f"    summary={tr.summary}")
        assert deep_res.state["messages"][-1].content
