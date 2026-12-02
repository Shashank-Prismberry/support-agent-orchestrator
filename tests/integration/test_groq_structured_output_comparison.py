"""Controlled live Groq structured-output comparison: json_schema vs default.

Run explicitly with:
    .venv/bin/python3 -m pytest \
        tests/integration/test_groq_structured_output_comparison.py -m live -s
"""

from __future__ import annotations

import asyncio
import time
from types import SimpleNamespace
from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    request_auth_token,
)
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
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
    _SpecialistDecisionWire,
    _to_langchain_messages,
)
from support_agent_orchestrator.infrastructure.adapters.supervisor_router import (
    LangChainSupervisorRouter,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.mcp import MCPToolClient
from support_agent_orchestrator.ports.routing import RoutingMessage

pytestmark = pytest.mark.live


def _get_live_settings() -> Settings:
    settings = Settings()  # type: ignore[call-arg]
    if (
        settings.groq_api_key is None
        or not settings.groq_api_key.get_secret_value().strip()
        or not (settings.groq_model or "").strip()
    ):
        pytest.skip("GROQ_API_KEY and GROQ_MODEL must be configured.")
    return settings


class _FakeMCPClient(MCPToolClient):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def list_tools(self) -> list[dict[str, Any]]:
        return [{"name": "get_ticket_details", "description": "Get ticket details"}]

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
                },
            )
        raise AssertionError(f"Blocked tool call: {name}")


@pytest.fixture(scope="module")
def shared_live_model():
    return ChatModelFactory(_get_live_settings()).create_chat_model()


async def test_compare_specialist_structured_output_variants(shared_live_model) -> None:
    cases = [
        (
            "single_turn_triage",
            "triage",
            (RoutingMessage(role="human", content="Get details for ticket TKT-101."),),
        ),
        (
            "multi_turn_triage",
            "triage",
            (
                RoutingMessage(role="human", content="I am looking at ticket TKT-101."),
                RoutingMessage(role="ai", content="Sure, what would you like to know?"),
                RoutingMessage(role="human", content="What is its current status?"),
            ),
        ),
        (
            "multi_turn_knowledge",
            "knowledge",
            (
                RoutingMessage(role="human", content="We use SSO."),
                AIMessage_content := RoutingMessage(
                    role="ai", content="I can help with SSO questions."
                ),
                RoutingMessage(role="human", content="How do I rotate our SAML certificate?"),
            ),
        ),
        (
            "multi_turn_billing",
            "billing",
            (
                RoutingMessage(role="human", content="I was charged twice on INV-999."),
                RoutingMessage(role="ai", content="I can check that invoice for you."),
                RoutingMessage(
                    role="human", content="Please issue a $150 refund for the duplicate charge."
                ),
            ),
        ),
    ]
    del AIMessage_content

    trials = 5
    for case_name, specialist, msgs in cases:
        req = GenerationRequest(
            system_instruction=f"You are the {specialist} specialist.",
            messages=msgs,
        )
        lc_msgs = _to_langchain_messages(req, specialist=specialist)
        for variant_name, model in [
            (
                "A_json_schema",
                shared_live_model.with_structured_output(
                    _SpecialistDecisionWire, method="json_schema", include_raw=False
                ),
            ),
            (
                "B_default",
                shared_live_model.with_structured_output(_SpecialistDecisionWire),
            ),
        ]:
            ok = bad_req = rate_lim = val_err = 0
            latencies: list[float] = []
            for _ in range(trials):
                t0 = time.perf_counter()
                try:
                    raw = await model.ainvoke(lc_msgs)
                    _ = (
                        raw
                        if isinstance(raw, _SpecialistDecisionWire)
                        else _SpecialistDecisionWire.model_validate(raw)
                    )
                    ok += 1
                except Exception as exc:
                    name = type(exc).__name__
                    if "BadRequestError" in name:
                        bad_req += 1
                    elif "RateLimitError" in name:
                        rate_lim += 1
                    else:
                        val_err += 1
                latencies.append(time.perf_counter() - t0)
                await asyncio.sleep(0.4)
            avg_lat = sum(latencies) / len(latencies)
            print(
                f"[Compare:{case_name}][{variant_name}] "
                f"ok={ok}/{trials} bad_req={bad_req} rate_lim={rate_lim} "
                f"other={val_err} avg={avg_lat:.2f}s"
            )


async def test_compare_context_graph_variants(shared_live_model) -> None:
    user_ctx = TrustedUserContext(
        id=UUID("bbbbbbb1-1111-1111-1111-111111111111"),
        email="bob@orga.com",
        full_name="Bob Agent",
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org", "ticket.write:org", "refund.issue"),
        authorized_kb_tiers=("public", "internal_staff"),
    )
    trials = 3
    for variant_name, use_default in [("A_json_schema", False), ("B_default", True)]:
        fake_mcp = _FakeMCPClient()
        triage_gen = LangChainSpecialistGenerator(specialist="triage", chat_model=shared_live_model)
        knowledge_gen = LangChainSpecialistGenerator(
            specialist="knowledge", chat_model=shared_live_model
        )
        billing_gen = LangChainSpecialistGenerator(
            specialist="billing", chat_model=shared_live_model
        )
        if use_default:
            default_model = shared_live_model.with_structured_output(_SpecialistDecisionWire)
            triage_gen._structured_model = default_model
            knowledge_gen._structured_model = default_model
            billing_gen._structured_model = default_model

        dispatcher = SpecialistTaskDispatcher(
            triage=triage_gen,
            knowledge=knowledge_gen,
            billing=billing_gen,
            mcp_client=fake_mcp,
        )
        graph = build_orchestration_graph(
            router=LangChainSupervisorRouter(chat_model=shared_live_model),
            analyzer=LangChainRequestAnalyzer(chat_model=shared_live_model),
            planning_service=PlanningService(
                LangChainExecutionPlanner(chat_model=shared_live_model)
            ),
            conversational_generator=LangChainConversationalGenerator(chat_model=shared_live_model),
            specialists=build_specialist_nodes(
                triage=triage_gen,
                knowledge=knowledge_gen,
                billing=billing_gen,
                task_executor=dispatcher,
            ),
            dag_scheduler=DagScheduler(dispatcher),
            result_aggregator=AggregationService(),
            response_synthesizer=LangChainResponseSynthesizer(chat_model=shared_live_model),
        )

        ok = fail = 0
        latencies: list[float] = []
        with request_auth_token("synthetic-jwt-for-fake-mcp"):
            for _ in range(trials):
                t0 = time.perf_counter()
                try:
                    res = await graph.ainvoke(
                        create_internal_graph_input(
                            messages=[
                                HumanMessage(content="I am looking at ticket TKT-101."),
                                AIMessage(
                                    content="Sure, what would you like to know about TKT-101?"
                                ),
                                HumanMessage(content="What is its current status?"),
                            ],
                            user_context=user_ctx,
                        )
                    )
                    assert res.state["messages"][-1].content
                    ok += 1
                except Exception as exc:
                    fail += 1
                    print(f"[ContextGraph:{variant_name}] failed: {type(exc).__name__}")
                latencies.append(time.perf_counter() - t0)
                await asyncio.sleep(0.5)
        avg_lat = sum(latencies) / len(latencies)
        print(
            f"[ContextGraph:{variant_name}] ok={ok}/{trials} fail={fail} "
            f"mcp_calls={len(fake_mcp.calls)} avg={avg_lat:.2f}s"
        )
