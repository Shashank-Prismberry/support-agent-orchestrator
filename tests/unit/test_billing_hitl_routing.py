"""Regression tests for billing specialist refund routing and deterministic HITL enforcement."""

from __future__ import annotations

import json
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.hitl_decisions import (
    HITL_JOB_CTX_PREFIX,
    HitlDecisionCoordinator,
    HitlDecisionPayload,
    build_hitl_job_context_record,
)
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import (
    RefundApprovalAuthorizationError,
    SessionOrchestrationService,
    SessionTurnResult,
)
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    _check_refund_gate,
    request_approval_token,
)
from support_agent_orchestrator.application.specialists import (
    SpecialistExecutionError,
    build_specialist_nodes,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.specialist_generator import (
    SPECIALIST_REASONING_SYSTEM_PROMPT,
    LangChainSpecialistGenerator,
    _SpecialistDecisionWire,
    _to_langchain_messages,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.mcp import MCPToolClient
from support_agent_orchestrator.ports.routing import RoutingMessage


class _StubChatModel:
    def __init__(self, wire: _SpecialistDecisionWire) -> None:
        self._wire = wire
        self.seen_messages: list[list[Any]] = []

    def with_structured_output(self, *args: Any, **kwargs: Any) -> _StubChatModel:
        return self

    async def ainvoke(self, messages: list[Any]) -> _SpecialistDecisionWire:
        self.seen_messages.append(messages)
        return self._wire


class _RecordingMCPClient(MCPToolClient):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []

    async def list_tools(self) -> list[dict[str, Any]]:
        return [{"name": "issue_refund", "description": "Issue refund"}]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        args = dict(arguments or {})
        self.calls.append((name, args, args.get("approval_token")))
        return {
            "success": True,
            "data": {"status": "refunded", "amount": args.get("amount")},
            "error": None,
        }


class _StaticAnalyzer:
    async def analyze(self, request: Any) -> RequestAnalysis:
        return RequestAnalysis(
            mode="context",
            intent="billing",
            requested_outcomes=("Process billing refund",),
        )


class _StaticRouter:
    async def route(self, request: Any) -> str:
        return "billing"


class _UnusedPlanner:
    async def propose_plan(self, request: Any) -> Any:
        raise AssertionError("Deep planner should not run for quick billing test")


class _UnusedSynthesizer:
    async def synthesize(self, request: Any) -> str:
        raise AssertionError("Deep synthesizer should not run for quick billing test")


class _StaticResponder:
    async def generate(self, request: GenerationRequest) -> str:
        return "General response."


def _user_context(*permissions: str) -> TrustedUserContext:
    return TrustedUserContext(
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        id=UUID("bbbbbbb1-1111-1111-1111-111111111111"),
        role="support_agent",
        permissions=permissions or ("refund.issue", "ticket.read:org"),
        authorized_kb_tiers=("public", "internal_staff"),
    )


def _gen_request(prompt: str) -> GenerationRequest:
    return GenerationRequest(
        system_instruction="Handle billing request.",
        messages=(RoutingMessage(role="user", content=prompt),),
    )


def test_billing_prompt_instructs_call_tool_above_100_without_refusal() -> None:
    assert "BOTH amounts <= $100.00 AND amounts > $100.00" in SPECIALIST_REASONING_SYSTEM_PROMPT
    assert 'Do NOT refuse or return `decision = "respond"` merely because' in (
        SPECIALIST_REASONING_SYSTEM_PROMPT
    )
    msgs = _to_langchain_messages(_gen_request("Refund $120"), specialist="billing")
    assert "deterministic HITL gate" in msgs[0].content


async def test_billing_specialist_decisions_120_80_policy_and_clarification() -> None:
    inv_id = "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f"

    # 1. $120 refund -> call_tool(issue_refund)
    gen_120 = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_StubChatModel(  # type: ignore[arg-type]
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="issue_refund",
                arguments_json=json.dumps(
                    {"invoice_id": inv_id, "amount": 120.0, "reason": "duplicate"}
                ),
            )
        ),
    )
    out_120 = await gen_120.generate(_gen_request(f"Refund $120 on {inv_id}"))
    assert out_120 == {
        "tool_name": "issue_refund",
        "arguments": {"invoice_id": inv_id, "amount": 120.0, "reason": "duplicate"},
    }

    # 2. $80 refund -> call_tool(issue_refund)
    gen_80 = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_StubChatModel(  # type: ignore[arg-type]
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="issue_refund",
                arguments_json=json.dumps(
                    {"invoice_id": inv_id, "amount": 80.0, "reason": "credit"}
                ),
            )
        ),
    )
    out_80 = await gen_80.generate(_gen_request(f"Refund $80 on {inv_id}"))
    assert isinstance(out_80, dict) and out_80["tool_name"] == "issue_refund"

    # 3. Refund policy question -> respond
    gen_policy = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_StubChatModel(  # type: ignore[arg-type]
            _SpecialistDecisionWire(
                decision="respond",
                response_text="Refunds over $100 require administrator approval.",
            )
        ),
    )
    assert isinstance(await gen_policy.generate(_gen_request("What is the refund policy?")), str)

    # 4 & 5. Missing invoice_id or missing amount -> clarification response
    gen_missing_inv = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_StubChatModel(  # type: ignore[arg-type]
            _SpecialistDecisionWire(
                decision="respond",
                response_text="Please provide the invoice ID for the refund.",
            )
        ),
    )
    assert "invoice ID" in str(await gen_missing_inv.generate(_gen_request("Refund $120")))

    gen_missing_amt = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_StubChatModel(  # type: ignore[arg-type]
            _SpecialistDecisionWire(
                decision="respond",
                response_text="Please provide the refund amount.",
            )
        ),
    )
    assert "amount" in str(await gen_missing_amt.generate(_gen_request(f"Refund {inv_id}")))


def _build_billing_graph(mcp: MCPToolClient, amount: float) -> Any:
    inv_id = "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f"
    billing_gen = LangChainSpecialistGenerator(
        specialist="billing",
        chat_model=_StubChatModel(  # type: ignore[arg-type]
            _SpecialistDecisionWire(
                decision="call_tool",
                tool_name="issue_refund",
                arguments_json=json.dumps(
                    {
                        "invoice_id": inv_id,
                        "amount": amount,
                        "reason": "duplicate charge",
                        "idempotency_key": f"test-refund-{amount}",
                    }
                ),
            )
        ),
    )
    dispatcher = SpecialistTaskDispatcher(
        mcp_client=mcp,
        triage=_StaticResponder(),
        knowledge=_StaticResponder(),
        billing=billing_gen,
    )
    return build_orchestration_graph(
        router=_StaticRouter(),  # type: ignore[arg-type]
        analyzer=_StaticAnalyzer(),  # type: ignore[arg-type]
        planning_service=PlanningService(_UnusedPlanner()),  # type: ignore[arg-type]
        conversational_generator=_StaticResponder(),
        specialists=build_specialist_nodes(
            triage=_StaticResponder(),
            knowledge=_StaticResponder(),
            billing=billing_gen,
            task_executor=dispatcher,
        ),
        dag_scheduler=DagScheduler(dispatcher),
        result_aggregator=AggregationService(),
        response_synthesizer=_UnusedSynthesizer(),  # type: ignore[arg-type]
        checkpointer=InMemorySaver(),
    )


async def test_deterministic_hitl_120_interrupt_80_executes_reject_and_approve() -> None:
    # 7 & 9. $120 refund -> interrupts before MCP call; rejection executes zero mutations
    mcp_rej = _RecordingMCPClient()
    graph_rej = _build_billing_graph(mcp_rej, 120.0)
    thread_rej = str(uuid4())
    res_wait = await graph_rej.ainvoke(
        create_internal_graph_input(
            user_context=_user_context("refund.issue"),
            messages=[HumanMessage(content="Refund $120")],
            thread_id=thread_rej,
            conversation_channel="copilot",
        )
    )
    assert res_wait.disposition == "waiting_for_approval", (
        f"messages={res_wait.state.get('messages')}"
    )
    assert mcp_rej.calls == []

    res_rejected = await graph_rej.aresume(
        thread_id=thread_rej,
        resume_value={"decision": "rejected", "reason": "Denied"},
    )
    assert res_rejected.disposition == "context"
    assert mcp_rej.calls == []

    # 8. $80 refund -> authorized execution path without HITL interrupt
    mcp_80 = _RecordingMCPClient()
    graph_80 = _build_billing_graph(mcp_80, 80.0)
    res_80 = await graph_80.ainvoke(
        create_internal_graph_input(
            user_context=_user_context("refund.issue"),
            messages=[HumanMessage(content="Refund $80")],
            thread_id=str(uuid4()),
            conversation_channel="copilot",
        )
    )
    assert res_80.disposition == "context"
    assert len(mcp_80.calls) == 1 and mcp_80.calls[0][0] == "issue_refund"

    # 10. $120 approval -> resumes with approval_token and forwards it to MCP
    mcp_app = _RecordingMCPClient()
    graph_app = _build_billing_graph(mcp_app, 120.0)
    thread_app = str(uuid4())
    wait_app = await graph_app.ainvoke(
        create_internal_graph_input(
            user_context=_user_context("refund.issue"),
            messages=[HumanMessage(content="Refund $120")],
            thread_id=thread_app,
            conversation_channel="copilot",
        )
    )
    assert wait_app.disposition == "waiting_for_approval"
    with request_approval_token("signed-approval-token"):
        res_app = await graph_app.aresume(
            thread_id=thread_app,
            resume_value={"decision": "approved"},
        )
    assert res_app.disposition == "context"
    assert len(mcp_app.calls) == 1
    assert mcp_app.calls[0][2] == "signed-approval-token"

    # 12a. Missing approval_token on approved resume fails closed
    mcp_missing_tok = _RecordingMCPClient()
    graph_missing_tok = _build_billing_graph(mcp_missing_tok, 120.0)
    thread_mt = str(uuid4())
    await graph_missing_tok.ainvoke(
        create_internal_graph_input(
            user_context=_user_context("refund.issue"),
            messages=[HumanMessage(content="Refund $120")],
            thread_id=thread_mt,
            conversation_channel="copilot",
        )
    )
    with pytest.raises(SpecialistExecutionError, match="approval token"):
        await graph_missing_tok.aresume(
            thread_id=thread_mt,
            resume_value={"decision": "approved"},
        )
    assert mcp_missing_tok.calls == []
    assert _check_refund_gate({"amount": 120.0}, approval_token=None) is not None


class _LocalFakeRedisTransport:
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}

    async def has_terminal_result(self, job_id: str) -> bool:
        return False

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        if key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def renew_key_lock(self, key: str, owner_token: str, ttl_seconds: int) -> bool:
        return True

    async def get_key(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set_key(self, key: str, value: str, *, ttl_seconds: int) -> None:
        self.kv[key] = value

    async def delete_key(self, key: str) -> None:
        self.kv.pop(key, None)


async def test_duplicate_approval_delivery_and_missing_authorization() -> None:
    # 11. Duplicate approval delivery via HitlDecisionCoordinator
    transport = _LocalFakeRedisTransport()
    job_id = uuid4()
    exec_id = uuid4()
    thread_id = uuid4()
    org_id = UUID("11111111-1111-1111-1111-111111111111")
    inv_id = UUID("3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f")
    await transport.set_key(
        f"{HITL_JOB_CTX_PREFIX}{job_id}",
        build_hitl_job_context_record(
            job_id=str(job_id),
            execution_id=str(exec_id),
            thread_id=str(thread_id),
            org_id=str(org_id),
            mode="copilot",
            invoice_id=str(inv_id),
            amount="120.00",
        ),
        ttl_seconds=3600,
    )

    class _StubJobProc:
        def __init__(self) -> None:
            self.resumed = 0

        async def resume_hitl_decision(self, **kwargs: Any) -> SessionTurnResult:
            self.resumed += 1
            return SessionTurnResult(outcome="executed", execution_id=exec_id, response_text="Done")

    class _StubSessionOrch:
        async def get_turn_status(self, **kwargs: Any) -> Any:
            return type("S", (), {"status": "waiting_for_approval"})()

    job_proc = _StubJobProc()
    coord = HitlDecisionCoordinator(
        transport=transport,
        session_orchestrator=_StubSessionOrch(),  # type: ignore[arg-type]
        job_processor=job_proc,  # type: ignore[arg-type]
    )
    decision_payload = HitlDecisionPayload(
        decision_id=uuid4(),
        decision="approved",
        invoice_id=inv_id,
        amount="120.00",
        org_id=org_id,
        approver_id=UUID("aaaaaaa1-1111-1111-1111-111111111111"),
        approval_token="tok-123",
        job_id=job_id,
        execution_id=exec_id,
        thread_id=thread_id,
        mode="copilot",
    )
    out1 = await coord.process_decision(decision_payload)
    out2 = await coord.process_decision(decision_payload)
    assert out1.status == "resumed"
    assert out2.status == "duplicate"
    assert job_proc.resumed == 1

    # 12b. Unauthorized approver lacks refund.issue in submit_refund_decision
    svc = SessionOrchestrationService(
        acceptance_service=None,  # type: ignore[arg-type]
        memory_repository=None,  # type: ignore[arg-type]
        context_assembler=None,  # type: ignore[arg-type]
        graph=None,  # type: ignore[arg-type]
    )
    with pytest.raises(RefundApprovalAuthorizationError):
        await svc.submit_refund_decision(
            user_context=_user_context("ticket.read:own"),
            conversation_id=str(thread_id),
            execution_id=exec_id,
            decision="approved",
            approval_token="tok-123",
        )


def test_agent_state_type_imported() -> None:
    assert AgentState is not None
