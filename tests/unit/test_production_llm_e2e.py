"""Deterministic end-to-end tests for the production LLM composition.

Every test builds the real production composition root and the real orchestration graph,
replacing only the chat model and the MCP transport with deterministic doubles. No live
Groq, MCP, Backend, Redis, or PostgreSQL calls are made.
"""

from __future__ import annotations

import asyncio
import json
import re
from collections.abc import Mapping
from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from support_agent_orchestrator.application.planning import (
    PlannerProviderError,
    PlanValidationError,
)
from support_agent_orchestrator.application.request_analysis import RequestAnalyzerProviderError
from support_agent_orchestrator.application.supervisor import SupervisorRoutingError
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import InternalGraphInput, create_internal_graph_input
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.graph import production as production_module
from support_agent_orchestrator.graph.production import (
    MCPConfigurationError,
    build_mcp_client_config,
    build_production_orchestration_graph,
    production_orchestration_lifespan,
)
from support_agent_orchestrator.graph.workflow import OrchestrationGraph
from support_agent_orchestrator.infrastructure.adapters.llm import (
    ChatModelFactory,
    LLMConfigurationError,
)
from support_agent_orchestrator.infrastructure.adapters.mcp_client import (
    MCPClientConfig,
    MCPConnectionError,
    ProductionMCPClient,
)
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import MockMCPClient

DATABASE_URL = "postgresql+asyncpg://orchestrator_user:test@localhost:5433/orchestrator_db"


# --------------------------------------------------------------------------------------
# Deterministic chat model double
# --------------------------------------------------------------------------------------


class _Raw:
    """Scripted payload returned without wire-model validation (malformed model output)."""

    def __init__(self, payload: Any) -> None:
        self.payload = payload


class _Hang:
    """Scripted payload that never resolves so a test can cancel the request mid-call."""


_ASSIGNED_SPECIALIST = re.compile(r"Assigned Specialist:\s*(\S+)")
_TASK_ID = re.compile(r"Task ID:\s*(\S+)")


def _schema_component(schema: Any) -> str:
    """Identify which production component bound a given structured-output schema."""
    fields = frozenset(getattr(schema, "model_fields", {}))
    if {"mode", "intent", "requested_outcomes"} <= fields:
        return "analyzer"
    if {"specialist", "reason"} <= fields:
        return "supervisor"
    if {"disposition", "tasks"} <= fields:
        return "planner"
    if {"decision", "tool_name"} <= fields:
        return "specialist"
    if fields == {"response_text"}:
        return "responder"
    raise AssertionError(f"Unexpected structured-output schema: {sorted(fields)}")


def _component_route(component: str, system: str, human: str) -> str:
    """Resolve the script route for one model call from its identity and prompt."""
    if component == "responder":
        if "lightweight conversational assistant" in system:
            return "conversational"
        return "synthesizer"
    if component == "specialist":
        assigned = _ASSIGNED_SPECIALIST.search(system)
        specialist = assigned.group(1) if assigned else "unknown"
        task = _TASK_ID.search(human)
        return f"specialist:{specialist}:{task.group(1) if task else 'quick'}"
    return component


def _split_prompt(messages: list[AnyMessage]) -> tuple[str, str]:
    system = ""
    human = ""
    for message in messages:
        kind = getattr(message, "type", "")
        if kind == "system" and not system:
            system = str(message.content)
        elif kind == "human":
            human = str(message.content)
    return system, human


class _ScriptedStructuredModel:
    """Async-only structured-output runnable bound to one wire schema."""

    def __init__(self, owner: ProductionFakeChatModel, component: str, schema: Any) -> None:
        self._owner = owner
        self._component = component
        self._schema = schema

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        payload = await self._owner.respond(self._component, list(messages))
        if isinstance(payload, _Raw):
            return payload.payload
        return self._schema.model_validate(payload)

    def invoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        self._owner.sync_invoke_attempts += 1
        raise AssertionError("synchronous invoke() must never be used on the async graph path")


class ProductionFakeChatModel:
    """One shared deterministic chat model exposing async structured bindings only."""

    def __init__(self, script: Mapping[str, Any]) -> None:
        self._script = dict(script)
        self.bindings: list[frozenset[str]] = []
        self.routes: list[str] = []
        self.prompts: list[str] = []
        self.message_kinds: list[tuple[str, ...]] = []
        self.sync_invoke_attempts = 0

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _ScriptedStructuredModel:
        self.bindings.append(frozenset(getattr(schema, "model_fields", {})))
        return _ScriptedStructuredModel(self, _schema_component(schema), schema)

    async def ainvoke(self, *args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the production graph must only use structured-output bindings")

    def invoke(self, *args: Any, **kwargs: Any) -> Any:
        self.sync_invoke_attempts += 1
        raise AssertionError("synchronous invoke() must never be used on the async graph path")

    async def respond(self, component: str, messages: list[AnyMessage]) -> Any:
        system, human = _split_prompt(messages)
        route = _component_route(component, system, human)
        self.routes.append(route)
        self.prompts.append("\n".join(str(message.content) for message in messages))
        self.message_kinds.append(tuple(getattr(message, "type", "") for message in messages))

        scripted = self._script.get(route, self._script.get("*"))
        if scripted is None:
            raise AssertionError(f"no scripted response for route '{route}'")
        if isinstance(scripted, BaseException):
            raise scripted

        payload = scripted(human) if callable(scripted) else scripted
        if asyncio.iscoroutine(payload):
            payload = await payload
        if isinstance(payload, BaseException):
            raise payload
        if isinstance(payload, _Hang):
            await asyncio.Event().wait()
        return payload


# --------------------------------------------------------------------------------------
# Scripted structured payloads
# --------------------------------------------------------------------------------------


def analysis(
    mode: str = "quick",
    intent: str = "general_support",
    outcomes: tuple[str, ...] = ("Resolve my support request",),
) -> dict[str, Any]:
    return {"mode": mode, "intent": intent, "requested_outcomes": list(outcomes)}


def selected(specialist: str = "triage") -> dict[str, Any]:
    return {"specialist": specialist, "reason": "Matched specialist domain"}


def respond(text: str) -> dict[str, Any]:
    return {"decision": "respond", "response_text": text}


def call_tool(tool_name: str, **arguments: Any) -> dict[str, Any]:
    return {
        "decision": "call_tool",
        "tool_name": tool_name,
        "arguments_json": json.dumps(arguments),
    }


def task(
    task_id: str,
    specialist: str,
    *,
    depends_on: tuple[str, ...] = (),
    objective: str | None = None,
) -> dict[str, Any]:
    return {
        "task_id": task_id,
        "specialist": specialist,
        "objective": objective or f"Complete {task_id}",
        "expected_outputs": ["Verified outcome"],
        "depends_on": list(depends_on),
    }


def plan(*tasks: dict[str, Any]) -> dict[str, Any]:
    return {"disposition": "ready", "tasks": list(tasks), "clarification_question": None}


def synthesis(text: str) -> dict[str, Any]:
    return {"response_text": text}


# --------------------------------------------------------------------------------------
# MCP transport doubles
# --------------------------------------------------------------------------------------


class RecordingMockMCPClient(MockMCPClient):
    """MockMCPClient that records every authenticated tool invocation."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append({"name": name, "arguments": arguments, "meta": meta})
        return await super().call_tool(
            name,
            arguments,
            raise_on_error=raise_on_error,
            meta=meta,
        )


class ExplodingMCPClient(MockMCPClient):
    """Deterministic MCP transport failure that never returns a payload."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> Any:
        raise MCPConnectionError("MCP transport is unavailable")


class LifecycleMCPClient:
    """Minimal client exposing the lifecycle surface used by the production lifespan."""

    def __init__(self) -> None:
        self.entered = 0
        self.exited = 0
        self.discovered = 0

    async def __aenter__(self) -> LifecycleMCPClient:
        self.entered += 1
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.exited += 1

    async def discover_tools(self) -> list[Any]:
        self.discovered += 1
        return []


# --------------------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------------------


_DEFAULT_UID = UUID("aaaaaaa1-1111-1111-1111-111111111111")


def _context(
    user_id: UUID = _DEFAULT_UID,
    permissions: tuple[str, ...] = ("ticket.read:org", "refund.issue"),
) -> TrustedUserContext:
    return TrustedUserContext(
        id=user_id,
        email="agent@orga.com",
        full_name="Support Agent",
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        customer_id=None,
        role="Support_Agent",
        permissions=permissions,
        authorized_kb_tiers=("public",),
    )


def _graph_input(
    *messages: AnyMessage,
    user_context: TrustedUserContext | None = None,
) -> InternalGraphInput:
    return create_internal_graph_input(
        user_context=user_context or _context(),
        messages=list(messages),
    )


def _build(
    script: Mapping[str, Any],
    *,
    mcp_client: Any = None,
    settings: Settings | None = None,
) -> tuple[OrchestrationGraph, ProductionFakeChatModel]:
    model = ProductionFakeChatModel(script)
    graph = build_production_orchestration_graph(
        chat_model=model,
        mcp_client=mcp_client,
        settings=settings,
    )
    assert isinstance(graph, OrchestrationGraph)
    return graph, model


def _final_text(result: Any) -> str:
    return str(result.state["messages"][-1].content)


# --------------------------------------------------------------------------------------
# Production composition
# --------------------------------------------------------------------------------------


async def test_composition_binds_one_shared_model_for_every_llm_component(monkeypatch):
    """One injected model serves all eight structured bindings and no factory is used."""
    model = ProductionFakeChatModel({})

    def _forbidden(self: Any) -> Any:
        raise AssertionError("no model may be constructed when one is injected")

    monkeypatch.setattr(ChatModelFactory, "create_chat_model", _forbidden)

    graph = build_production_orchestration_graph(chat_model=model)

    assert isinstance(graph, OrchestrationGraph)
    assert len(model.bindings) == 8
    assert set(model.bindings) == {
        frozenset({"mode", "intent", "requested_outcomes", "required_specialists"}),
        frozenset({"specialist", "reason"}),
        frozenset({"disposition", "tasks", "clarification_question"}),
        frozenset({"decision", "response_text", "tool_name", "arguments_json", "rationale"}),
        frozenset({"response_text"}),
    }


def test_composition_fails_clearly_when_groq_configuration_is_missing(monkeypatch):
    """Missing mandatory Groq configuration raises a clear, secret-free error."""
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_MODEL", raising=False)
    settings = Settings(_env_file=None, database_url=DATABASE_URL)

    with pytest.raises(LLMConfigurationError, match="GROQ_API_KEY") as exc_info:
        build_production_orchestration_graph(settings=settings)

    assert "GROQ_API_KEY" in str(exc_info.value)


def test_scheduler_uses_configured_settings(monkeypatch):
    """Configured concurrency, task timeout, and deadline reach the production scheduler."""
    captured: dict[str, Any] = {}
    real_init = production_module.DagScheduler.__init__

    def _capture(self: Any, *args: Any, **kwargs: Any) -> None:
        real_init(self, *args, **kwargs)
        captured["scheduler"] = self

    monkeypatch.setattr(production_module.DagScheduler, "__init__", _capture)
    settings = Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        max_concurrency=1,
        task_timeout_seconds=7.0,
        workflow_deadline_seconds=11.0,
    )

    _build({}, settings=settings)

    scheduler = captured["scheduler"]
    assert scheduler.max_concurrency == 1
    assert scheduler.task_timeout_seconds == 7.0
    assert scheduler.workflow_deadline_seconds == 11.0


def test_public_agent_state_remains_four_fields():
    assert set(AgentState.__annotations__) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


# --------------------------------------------------------------------------------------
# Conversational path
# --------------------------------------------------------------------------------------


async def test_conversational_request_stops_before_supervisor_and_mcp():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("conversational", outcomes=("Greeting",)),
        "conversational": synthesis("Hello! How can I help you today?"),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, model = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Hi there")))

    assert result.disposition == "conversational"
    assert _final_text(result) == "Hello! How can I help you today?"
    assert result.state["active_agent"] is None
    assert model.routes == ["analyzer", "conversational"]
    assert mcp.calls == []


# --------------------------------------------------------------------------------------
# Quick path
# --------------------------------------------------------------------------------------


async def test_quick_request_without_tool_decision_uses_exactly_one_specialist():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("quick"),
        "supervisor": selected("triage"),
        "specialist:triage:quick": respond("You can reset your password from account settings."),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, model = _build(script, mcp_client=client)
        result = await graph.ainvoke(
            _graph_input(HumanMessage(content="How do I reset my password?"))
        )

    assert result.disposition == "quick"
    assert result.state["active_agent"] == "triage"
    assert _final_text(result) == "You can reset your password from account settings."
    assert model.routes == ["analyzer", "supervisor", "specialist:triage:quick"]
    # Architecture decision: Quick responses are formatted from the specialist TaskResult;
    # Deep-only aggregation and response synthesis are intentionally bypassed.
    assert "synthesizer" not in model.routes
    assert "planner" not in model.routes
    assert mcp.calls == []


async def test_quick_request_executes_tool_decision_through_real_dispatcher():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("quick"),
        "supervisor": selected("triage"),
        "specialist:triage:quick": call_tool("get_ticket_details", ticket_id="TCK-2001"),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Show me ticket TCK-2001")))

    final = _final_text(result)
    assert "TCK-2001" in final
    assert "open" in final
    assert "[ticket:TCK-2001]" in final

    # Raw MCP payload fields are never exposed to the customer.
    assert "User reported 403 error" not in final
    assert "cust-8821-ab" not in final
    assert "Verified customer subscription active" not in final

    assert len(mcp.calls) == 1
    assert mcp.calls[0]["name"] == "get_ticket_details"
    assert mcp.calls[0]["arguments"] == {"ticket_id": "TCK-2001"}
    assert mcp.calls[0]["meta"]["context"] == _context().to_mcp_context_payload()
    assert "authorization" not in mcp.calls[0]["meta"]


async def test_quick_tool_decision_without_mcp_client_fails_closed():
    script = {
        "analyzer": analysis("quick"),
        "supervisor": selected("triage"),
        "specialist:triage:quick": call_tool("get_ticket_details", ticket_id="TCK-1"),
    }
    graph, _ = _build(script)

    result = await graph.ainvoke(_graph_input(HumanMessage(content="Show ticket TCK-1")))

    final = _final_text(result)
    assert "could not be completed" in final
    assert "TCK-1" not in final


async def test_quick_tool_decision_without_required_permission_fails_closed():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("quick"),
        "supervisor": selected("triage"),
        "specialist:triage:quick": call_tool("get_ticket_details", ticket_id="TCK-1"),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(
            _graph_input(
                HumanMessage(content="Show ticket TCK-1"),
                user_context=_context(permissions=()),
            )
        )

    assert "permission" in _final_text(result).lower()


async def test_high_value_refund_is_blocked_before_mcp_invocation():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("quick", "billing"),
        "supervisor": selected("billing"),
        "specialist:billing:quick": call_tool(
            "issue_refund",
            invoice_id="3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
            amount="250.00",
            reason="Service outage",
            idempotency_key="idem-12345678",
        ),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Refund $250")))

    assert result.disposition == "waiting_for_approval"
    assert result.interrupt_payload is not None
    assert result.interrupt_payload["type"] == "refund_approval_required"
    assert mcp.calls == []


# --------------------------------------------------------------------------------------
# Context path
# --------------------------------------------------------------------------------------


async def test_context_request_passes_bounded_history_to_one_specialist():
    script = {
        "analyzer": analysis("context", "knowledge"),
        "supervisor": selected("knowledge"),
        "specialist:knowledge:quick": respond("Refunds are reviewed within five business days."),
    }
    graph, model = _build(script)

    result = await graph.ainvoke(
        _graph_input(
            HumanMessage(content="Earlier question about invoices"),
            AIMessage(content="Earlier answer about invoice downloads"),
            HumanMessage(content="What about the refund policy?"),
        )
    )

    assert result.disposition == "context"
    assert result.state["active_agent"] == "knowledge"

    index = model.routes.index("specialist:knowledge:quick")
    # Context responses also come from the specialist TaskResult, not the Deep aggregator.
    assert "synthesizer" not in model.routes
    assert "planner" not in model.routes

    specialist_prompt = model.prompts[index]
    assert "Earlier question about invoices" in specialist_prompt
    assert "Earlier answer about invoice downloads" in specialist_prompt
    assert specialist_prompt.index("Earlier question") < specialist_prompt.index("refund policy")
    # The earlier assistant turn must arrive as an assistant message, not as user text.
    assert model.message_kinds[index] == ("system", "human", "ai", "human")


# --------------------------------------------------------------------------------------
# Deep path
# --------------------------------------------------------------------------------------


async def test_deep_request_runs_dependent_tasks_and_synthesizes_from_evidence():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep", "mixed"),
        "planner": plan(
            task("task_lookup", "triage", objective="Retrieve ticket TCK-3001"),
            task("task_advice", "knowledge", depends_on=("task_lookup",)),
        ),
        "specialist:triage:task_lookup": call_tool(
            "get_ticket_details",
            ticket_id="TCK-3001",
        ),
        "specialist:knowledge:task_advice": respond("Recommend a follow-up with the customer."),
        "synthesizer": synthesis("Ticket TCK-3001 is open; a follow-up is recommended."),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, model = _build(script, mcp_client=client)
        result = await graph.ainvoke(
            _graph_input(HumanMessage(content="Check TCK-3001 and advise"))
        )

    assert result.disposition == "ready"
    assert result.plan is not None
    assert len(result.plan.tasks) == 2
    assert result.dag_execution is not None
    assert dict(result.dag_execution.task_statuses) == {
        "task_lookup": "succeeded",
        "task_advice": "succeeded",
    }
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "completed"
    assert [item.identifier for item in result.aggregated_outcome.evidence] == ["TCK-3001"]
    assert _final_text(result).startswith("Ticket TCK-3001 is open")

    # The implemented topology routes Deep requests from the analyzer straight to the planner.
    assert "supervisor" not in model.routes
    assert model.routes[-1] == "synthesizer"


async def test_deep_independent_tasks_execute_concurrently():
    """Two dependency-free tasks must be in flight at the same time to both succeed."""
    mcp = RecordingMockMCPClient()
    second_started = asyncio.Event()

    def _lookup(ticket: str, *, waits_for_peer: bool):
        async def _run(_human: str) -> dict[str, Any]:
            if waits_for_peer:
                # Only resolves if the peer task starts while this task is still running.
                await asyncio.wait_for(second_started.wait(), timeout=5.0)
            else:
                second_started.set()
            return call_tool("get_ticket_details", ticket_id=ticket)

        return _run

    script = {
        "analyzer": analysis("deep"),
        "planner": plan(
            task("task_a", "triage", objective="Retrieve ticket TCK-4001"),
            task("task_b", "triage", objective="Retrieve ticket TCK-4002"),
        ),
        "specialist:triage:task_a": _lookup("TCK-4001", waits_for_peer=True),
        "specialist:triage:task_b": _lookup("TCK-4002", waits_for_peer=False),
        "synthesizer": synthesis("Both tickets were retrieved."),
    }
    settings = Settings(_env_file=None, database_url=DATABASE_URL, max_concurrency=2)

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client, settings=settings)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Check both tickets")))

    assert result.dag_execution is not None
    assert dict(result.dag_execution.task_statuses) == {
        "task_a": "succeeded",
        "task_b": "succeeded",
    }
    assert result.aggregated_outcome is not None
    assert len(result.aggregated_outcome.evidence) == 2
    assert len(mcp.calls) == 2
    assert {call["arguments"]["ticket_id"] for call in mcp.calls} == {"TCK-4001", "TCK-4002"}


async def test_partial_task_failure_is_reported_honestly():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(
            task("task_ok", "triage", objective="Retrieve ticket TCK-5001"),
            task("task_missing", "triage", objective="Retrieve an unknown ticket"),
        ),
        "specialist:triage:task_ok": call_tool("get_ticket_details", ticket_id="TCK-5001"),
        "specialist:triage:task_missing": call_tool("get_ticket_details", ticket_id="NOT_FOUND"),
        "synthesizer": synthesis("Ticket TCK-5001 was retrieved; the second lookup failed."),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Check both tickets")))

    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "partial_failure"
    assert result.dag_execution is not None
    assert result.dag_execution.task_statuses["task_missing"] == "failed"
    assert result.dag_execution.task_results["task_missing"].safe_error_code == "NOT_FOUND"
    assert "TCK-5001" in _final_text(result)


async def test_synthesis_rejects_fabricated_citation_and_falls_back():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(task("task_lookup", "triage", objective="Retrieve ticket TCK-6001")),
        "specialist:triage:task_lookup": call_tool("get_ticket_details", ticket_id="TCK-6001"),
        "synthesizer": synthesis("Your ticket is [ticket:TCK-9999] and it is resolved."),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Check TCK-6001")))

    final = _final_text(result)
    assert "TCK-9999" not in final
    assert "I have completed your request" in final
    assert "[ticket:TCK-6001]" in final


# --------------------------------------------------------------------------------------
# Invalid structured output
# --------------------------------------------------------------------------------------


async def test_invalid_analyzer_output_fails_closed_without_routing():
    script = {
        "analyzer": _Raw(
            {
                "mode": "urgent",
                "intent": "general_support",
                "requested_outcomes": ["Resolve"],
            }
        )
    }
    graph, model = _build(script)

    with pytest.raises(RequestAnalyzerProviderError):
        await graph.ainvoke(_graph_input(HumanMessage(content="Something urgent")))

    assert model.routes == ["analyzer"]


async def test_invalid_supervisor_output_is_rejected_before_specialist_execution():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("quick"),
        "supervisor": _Raw({"specialist": "invented_agent", "reason": "oops"}),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, model = _build(script, mcp_client=client)
        with pytest.raises(SupervisorRoutingError):
            await graph.ainvoke(_graph_input(HumanMessage(content="Route me somewhere")))

    assert not any(route.startswith("specialist:") for route in model.routes)
    assert mcp.calls == []


async def test_planner_dependency_cycle_is_rejected_before_execution():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(
            task("task_a", "triage", depends_on=("task_b",)),
            task("task_b", "triage", depends_on=("task_a",)),
        ),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, model = _build(script, mcp_client=client)
        with pytest.raises(PlanValidationError, match="cycle"):
            await graph.ainvoke(_graph_input(HumanMessage(content="Plan a cycle")))

    assert model.routes == ["analyzer", "planner"]
    assert mcp.calls == []


async def test_planner_unknown_dependency_is_rejected_before_execution():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(task("task_a", "triage", depends_on=("missing_task",))),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        with pytest.raises(PlanValidationError, match="unknown dependency"):
            await graph.ainvoke(_graph_input(HumanMessage(content="Plan a bad dependency")))

    assert mcp.calls == []


async def test_planner_unknown_specialist_is_rejected_by_the_wire_schema():
    script = {
        "analyzer": analysis("deep"),
        "planner": _Raw(
            {
                "disposition": "ready",
                "tasks": [
                    {
                        "task_id": "task_a",
                        "specialist": "finance",
                        "objective": "Escalate to finance",
                        "expected_outputs": ["Outcome"],
                        "depends_on": [],
                    }
                ],
                "clarification_question": None,
            }
        ),
    }
    graph, _ = _build(script)

    with pytest.raises(PlannerProviderError):
        await graph.ainvoke(_graph_input(HumanMessage(content="Route to finance")))


@pytest.mark.parametrize(
    ("specialist_output", "expected_code"),
    [
        (
            {
                "decision": "call_tool",
                "tool_name": "get_ticket_details",
                "arguments_json": "{not-valid-json",
            },
            "PROVIDER_FAILURE",
        ),
        (call_tool("delete_everything"), "FORBIDDEN"),
        (
            call_tool("get_ticket_details", ticket_id="TCK-1", user_id="attacker"),
            "VALIDATION_ERROR",
        ),
        (
            call_tool("get_ticket_details", ticket_id="TCK-1", auth_token="stolen"),
            "VALIDATION_ERROR",
        ),
    ],
)
async def test_invalid_specialist_tool_decisions_fail_closed(
    specialist_output: dict[str, Any],
    expected_code: str,
):
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(task("task_only", "triage")),
        "specialist:triage:task_only": specialist_output,
        "synthesizer": synthesis("The request could not be completed as asked."),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Do something odd")))

    assert result.dag_execution is not None
    task_result = result.dag_execution.task_results["task_only"]
    assert task_result.status == "failed"
    assert task_result.safe_error_code == expected_code
    assert task_result.evidence == ()
    assert mcp.calls == []


# --------------------------------------------------------------------------------------
# Provider and transport failures
# --------------------------------------------------------------------------------------


async def test_analyzer_provider_failure_is_not_converted_into_a_classification():
    script = {"analyzer": RuntimeError("groq upstream 500 zdump-secret")}
    graph, model = _build(script)

    with pytest.raises(RequestAnalyzerProviderError) as exc_info:
        await graph.ainvoke(_graph_input(HumanMessage(content="Classify me")))

    assert "zdump-secret" not in str(exc_info.value)
    assert model.routes == ["analyzer"]


async def test_specialist_provider_failure_becomes_a_failed_task():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(task("task_only", "triage")),
        "specialist:triage:task_only": RuntimeError("specialist provider zdump-secret"),
        "synthesizer": synthesis("I was unable to complete that lookup."),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Look something up")))

    assert result.dag_execution is not None
    task_result = result.dag_execution.task_results["task_only"]
    assert task_result.status == "failed"
    assert task_result.safe_error_code == "PROVIDER_FAILURE"
    assert "zdump-secret" not in task_result.summary
    assert "zdump-secret" not in _final_text(result)
    assert mcp.calls == []


async def test_mcp_transport_failure_becomes_a_failed_task_without_fabrication():
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(task("task_only", "triage")),
        "specialist:triage:task_only": call_tool("get_ticket_details", ticket_id="TCK-1"),
        "synthesizer": synthesis("I could not retrieve that ticket right now."),
    }

    async with ProductionMCPClient(client=ExplodingMCPClient()) as client:
        graph, _ = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Show ticket TCK-1")))

    assert result.dag_execution is not None
    task_result = result.dag_execution.task_results["task_only"]
    assert task_result.status == "failed"
    assert task_result.safe_error_code == "MCP_UNAVAILABLE"
    assert result.aggregated_outcome is not None
    assert result.aggregated_outcome.disposition == "failed"


# --------------------------------------------------------------------------------------
# Async discipline and cancellation
# --------------------------------------------------------------------------------------


async def test_async_graph_path_never_calls_synchronous_model_invoke():
    script = {
        "analyzer": analysis("quick"),
        "supervisor": selected("triage"),
        "specialist:triage:quick": respond("All set."),
    }
    graph, model = _build(script)

    await graph.ainvoke(_graph_input(HumanMessage(content="Hello")))

    assert model.sync_invoke_attempts == 0


async def test_cancellation_during_analysis_propagates():
    script = {"analyzer": _Hang()}
    graph, model = _build(script)

    invocation = asyncio.create_task(graph.ainvoke(_graph_input(HumanMessage(content="Hang here"))))
    for _ in range(100):
        if model.routes:
            break
        await asyncio.sleep(0)
    assert model.routes == ["analyzer"]

    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await invocation


async def test_cancellation_during_dag_execution_propagates_without_mcp_calls():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(task("task_hang", "triage")),
        "specialist:triage:task_hang": _Hang(),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, model = _build(script, mcp_client=client)
        invocation = asyncio.create_task(
            graph.ainvoke(_graph_input(HumanMessage(content="Hang during execution")))
        )
        for _ in range(200):
            if "specialist:triage:task_hang" in model.routes:
                break
            await asyncio.sleep(0)
        assert "specialist:triage:task_hang" in model.routes

        invocation.cancel()
        with pytest.raises(asyncio.CancelledError):
            await invocation

    assert mcp.calls == []


# --------------------------------------------------------------------------------------
# Concurrency and credential isolation
# --------------------------------------------------------------------------------------


async def test_concurrent_requests_keep_tokens_and_results_isolated():
    mcp = RecordingMockMCPClient()
    alice_id = UUID("aaaaaaa1-1111-1111-1111-111111111111")
    bob_id = UUID("bbbbbbb1-1111-1111-1111-111111111111")
    charlie_id = UUID("ccccccc1-1111-1111-1111-111111111111")

    def _lookup(human: str) -> dict[str, Any]:
        match = re.search(r"TCK-\d+", human)
        assert match is not None
        return call_tool("get_ticket_details", ticket_id=match.group(0))

    script = {
        "analyzer": analysis("quick"),
        "supervisor": selected("triage"),
        "specialist:triage:quick": _lookup,
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, _ = _build(script, mcp_client=client)

        async def run(ticket: str, uid: UUID) -> Any:
            return await graph.ainvoke(
                _graph_input(
                    HumanMessage(content=f"Show {ticket}"),
                    user_context=_context(user_id=uid),
                )
            )

        results = await asyncio.gather(
            run("TCK-7001", alice_id),
            run("TCK-7002", bob_id),
            run("TCK-7003", charlie_id),
        )

    tickets = ("TCK-7001", "TCK-7002", "TCK-7003")
    for ticket, result in zip(tickets, results, strict=True):
        final = _final_text(result)
        assert ticket in final
        for other in tickets:
            if other != ticket:
                assert other not in final

    assert {
        call["arguments"]["ticket_id"]: call["meta"]["context"]["user_id"] for call in mcp.calls
    } == {
        "TCK-7001": str(alice_id),
        "TCK-7002": str(bob_id),
        "TCK-7003": str(charlie_id),
    }


async def test_request_token_never_reaches_prompts_state_or_results():
    mcp = RecordingMockMCPClient()
    script = {
        "analyzer": analysis("deep"),
        "planner": plan(task("task_lookup", "triage", objective="Retrieve ticket TCK-8001")),
        "specialist:triage:task_lookup": call_tool("get_ticket_details", ticket_id="TCK-8001"),
        "synthesizer": synthesis("Ticket TCK-8001 is open."),
    }

    async with ProductionMCPClient(client=mcp) as client:
        graph, model = _build(script, mcp_client=client)
        result = await graph.ainvoke(_graph_input(HumanMessage(content="Show TCK-8001")))

    assert all("internal_service_key" not in prompt for prompt in model.prompts)
    assert "auth_token" not in str(result)
    assert "internal_service_key" not in json.dumps([c["arguments"] for c in mcp.calls])


# --------------------------------------------------------------------------------------
# Lifespan and MCP configuration
# --------------------------------------------------------------------------------------


def test_mcp_configuration_requires_streamable_http_or_explicit_stdio_settings():
    settings_missing_url = Settings(_env_file=None, database_url=DATABASE_URL)
    with pytest.raises(MCPConfigurationError, match="MCP_BASE_URL"):
        build_mcp_client_config(settings_missing_url)

    settings_missing_key = Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        mcp_base_url="http://localhost:8002/mcp",
    )
    with pytest.raises(MCPConfigurationError, match="MCP_INTERNAL_SERVICE_KEY"):
        build_mcp_client_config(settings_missing_key)

    settings_stdio_missing_cmd = Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        mcp_transport="stdio",
    )
    with pytest.raises(MCPConfigurationError, match="MCP_SERVER_COMMAND"):
        build_mcp_client_config(settings_stdio_missing_cmd)


def test_mcp_configuration_is_built_from_settings():
    http_settings = Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        mcp_base_url="http://localhost:8002",
        mcp_internal_service_key="svc-secret-key",
        mcp_timeout_seconds=25,
    )
    http_config = build_mcp_client_config(http_settings)
    assert http_config == MCPClientConfig(
        transport="streamable_http",
        base_url="http://localhost:8002/mcp",
        internal_service_key="svc-secret-key",
        timeout_seconds=25.0,
    )

    stdio_settings = Settings(
        _env_file=None,
        database_url=DATABASE_URL,
        mcp_transport="stdio",
        mcp_server_command="python",
        mcp_server_args="server.py --transport stdio",
        mcp_server_cwd="../mcp-server",
        mcp_timeout_seconds=30,
    )
    stdio_config = build_mcp_client_config(stdio_settings)
    assert stdio_config == MCPClientConfig(
        transport="stdio",
        command="python",
        args=("server.py", "--transport", "stdio"),
        cwd="../mcp-server",
        timeout_seconds=30.0,
    )


async def test_lifespan_discovers_tools_then_closes_the_client():
    lifecycle = LifecycleMCPClient()
    model = ProductionFakeChatModel({})

    async with production_orchestration_lifespan(
        chat_model=model,
        mcp_client=lifecycle,  # type: ignore[arg-type]
    ) as graph:
        assert isinstance(graph, OrchestrationGraph)
        assert lifecycle.entered == 1
        assert lifecycle.discovered == 1
        assert lifecycle.exited == 0

    assert lifecycle.exited == 1


async def test_lifespan_without_configuration_fails_clearly(monkeypatch):
    monkeypatch.setenv("MCP_BASE_URL", "")
    monkeypatch.setenv("MCP_INTERNAL_SERVICE_KEY", "")
    model = ProductionFakeChatModel({})

    with pytest.raises(MCPConfigurationError, match="MCP_BASE_URL"):
        async with production_orchestration_lifespan(chat_model=model):
            pass
