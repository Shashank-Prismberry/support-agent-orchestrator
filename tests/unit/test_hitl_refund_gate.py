"""Unit tests for AGT-3.1 HITL Refund Gate."""

from __future__ import annotations

import json
from decimal import Decimal
from uuid import UUID, uuid4

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.ingress import AuthenticatedRequestService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import SessionOrchestrationService
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    get_request_approval_token,
    request_approval_token,
    request_auth_token,
)
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.approval import PendingRefundApproval
from support_agent_orchestrator.domain.checkpointing import derive_thread_id
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.planning import PlanProposal
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.mcp import MCPToolClient
from support_agent_orchestrator.ports.memory import SessionMemoryRepository
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
INVOICE_ID = UUID("769a2504-7c6c-5950-88f9-6382cfeafd12")


def _alice() -> TrustedUserContext:
    return TrustedUserContext(
        id=ALICE_ID,
        email="alice@orga.com",
        full_name="Alice Admin",
        org_id=ORG_A,
        customer_id=None,
        role="Org_Admin",
        permissions=("*",),
        authorized_kb_tiers=("public",),
    )


class _FakeMCP(MCPToolClient):
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, object], object]] = []

    async def discover_tools(self):
        return ()

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, object],
        *,
        user_context,
        idempotency_key: str | None = None,
    ):
        self.calls.append((name, dict(arguments), user_context))

        class _Res:
            success = True
            is_error = False
            error = None
            data = {
                "invoice_id": str(INVOICE_ID),
                "amount": str(arguments.get("amount")),
                "status": "refunded",
            }

        return _Res()


def test_pending_refund_approval_threshold_validation() -> None:
    p = PendingRefundApproval(
        invoice_id=INVOICE_ID,
        amount=Decimal("100.01"),
        reason="Overcharged",
        idempotency_key="idem-key-1234",
    )
    assert p.amount == Decimal("100.01")

    with pytest.raises(ValueError):
        PendingRefundApproval(
            invoice_id=INVOICE_ID,
            amount=Decimal("100.00"),
            reason="Exact threshold",
            idempotency_key="idem-key-1234",
        )


def test_request_approval_token_contextvar_resets_cleanly() -> None:
    assert get_request_approval_token() is None
    with request_approval_token("  123.uid.sig  "):
        assert get_request_approval_token() == "123.uid.sig"
    assert get_request_approval_token() is None


async def test_dispatcher_blocks_llm_supplied_approval_token_and_enforces_threshold() -> None:
    mcp = _FakeMCP()

    class _NoopGen(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> str:
            return "ok"

    gen = _NoopGen()
    dispatcher = SpecialistTaskDispatcher(triage=gen, knowledge=gen, billing=gen, mcp_client=mcp)
    req = SpecialistTaskRequest(
        task_id="t1",
        specialist="billing",
        objective="Refund",
        expected_outputs=("receipt",),
        user_context=_alice(),
    )

    with request_auth_token("jwt-1"):
        # Model trying to supply approval_token is rejected by FORBIDDEN_LLM_TOOL_ARGUMENTS
        bad = await dispatcher.execute_tool_decision(
            req,
            tool_name="issue_refund",
            arguments={
                "invoice_id": str(INVOICE_ID),
                "amount": "250.00",
                "reason": "Broken",
                "idempotency_key": "idem-12345678",
                "approval_token": "forged",
            },
        )
        assert bad.status == "failed"
        assert bad.safe_error_code == "VALIDATION_ERROR"
        assert mcp.calls == []

        # Exact $100.00 bypasses HITL gate and executes
        ok_100 = await dispatcher.execute_tool_decision(
            req,
            tool_name="issue_refund",
            arguments={
                "invoice_id": str(INVOICE_ID),
                "amount": "100.00",
                "reason": "Partial",
                "idempotency_key": "idem-100-0001",
            },
        )
        assert ok_100.status == "succeeded"
        assert len(mcp.calls) == 1
        assert "approval_token" not in mcp.calls[0][1]

        # > $100.00 without ContextVar token is blocked
        blocked = await dispatcher.execute_tool_decision(
            req,
            tool_name="issue_refund",
            arguments={
                "invoice_id": str(INVOICE_ID),
                "amount": "150.00",
                "reason": "Large refund",
                "idempotency_key": "idem-150-0001",
            },
        )
        assert blocked.status == "failed"
        assert blocked.safe_error_code == "REQUIRES_APPROVAL"
        assert len(mcp.calls) == 1


async def test_hitl_refund_interrupt_approve_and_reject_end_to_end() -> None:
    mcp = _FakeMCP()
    saver = InMemorySaver()

    class _Analyzer(RequestAnalyzer):
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="quick", intent="billing", requested_outcomes=("issue refund",)
            )

    class _Router(SupervisorRouter):
        async def route(self, messages) -> str:
            return "billing"

    class _Planner(Planner):
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="clarification_required", clarification_question="?")

    class _BillingGen(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> object:
            return {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": str(INVOICE_ID),
                    "amount": "250.00",
                    "reason": "Damaged unit",
                    "idempotency_key": "idem-250-0001",
                },
            }

    gen = _BillingGen()
    dispatcher = SpecialistTaskDispatcher(triage=gen, knowledge=gen, billing=gen, mcp_client=mcp)
    graph = build_orchestration_graph(
        router=_Router(),
        analyzer=_Analyzer(),
        planning_service=PlanningService(_Planner()),
        conversational_generator=gen,
        specialists=build_specialist_nodes(
            triage=gen, knowledge=gen, billing=gen, task_executor=dispatcher
        ),
        dag_scheduler=DagScheduler(dispatcher),
        result_aggregator=AggregationService(),
        checkpointer=saver,
    )

    class _MemRepo(SessionMemoryRepository):
        def __init__(self) -> None:
            self.statuses: list[str] = []
            self.completed_content: str | None = None

        async def load_recent_messages(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def load_messages_with_metadata(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def search_conversation_messages(
            self, scope, *, terms, limit=20, before_message_order=None
        ):
            return ()

        async def complete_turn(self, *, execution_id, scope, content, lease_owner=None):
            self.statuses.append("completed")
            self.completed_content = content

        async def mark_running(
            self, *, execution_id, scope, lease_owner=None, lease_ttl_seconds=150.0
        ):
            self.statuses.append("running")
            return "exec:owner-1"

        async def mark_failed(self, *, execution_id, scope, lease_owner=None):
            self.statuses.append("failed")

        async def mark_cancelled(self, *, execution_id, scope, lease_owner=None):
            self.statuses.append("cancelled")

        async def renew_lease(self, *, execution_id, scope, lease_owner, lease_ttl_seconds=150.0):
            return None

        async def recover_abandoned_execution(
            self, *, execution_id, scope, has_checkpoint, lease_ttl_seconds=150.0
        ):
            raise AssertionError("not used")

        async def mark_waiting_for_approval(self, *, execution_id, scope, lease_owner=None):
            self.statuses.append("waiting_for_approval")

        async def claim_waiting_for_approval(self, *, execution_id, scope, lease_ttl_seconds=150.0):
            self.statuses.append("claimed_for_approval")
            return "approval:owner-2"

        async def resolve_waiting_execution_scope(self, *, execution_id, org_id, conversation_id):
            if self.statuses and self.statuses[-1] == "waiting_for_approval":
                return TrustedRequestScope(
                    org_id=org_id,
                    user_id=ALICE_ID,
                    conversation_id=conversation_id,
                )
            return None

        async def get_assistant_response(self, *, execution_id, scope):
            return None

        async def get_execution_status(self, *, execution_id, scope):
            return self.statuses[-1] if self.statuses else None

    exec_id = uuid4()

    class _Acceptor:
        async def accept(self, candidate: AcceptanceCandidate) -> AtomicAcceptanceRecord:
            return AtomicAcceptanceRecord(
                outcome="accepted",
                execution_id=exec_id,
                message_id=uuid4(),
            )

    class _Identity:
        async def resolve(self, token: str) -> TrustedUserContext:
            return _alice()

    repo = _MemRepo()
    session_orch = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_Acceptor()),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph,
    )
    ingress = AuthenticatedRequestService(
        identity_resolver=_Identity(),
        graph=graph,
        session_orchestrator=session_orch,
    )

    # Step 1: High-value refund interrupts and transitions to waiting_for_approval
    turn_res = await ingress.handle_session_turn(
        authorization="Bearer jwt-alice",
        conversation_id="conv-hitl-1",
        request_id="req-hitl-1",
        message_text="Refund $250 on my invoice",
    )
    assert turn_res.outcome == "waiting_for_approval"  # type: ignore[attr-defined]
    assert repo.statuses == ["running", "waiting_for_approval"]
    assert mcp.calls == []
    assert set(turn_res.workflow_result.state.keys()) == set(AgentState.__annotations__.keys())  # type: ignore[attr-defined]

    # Missing approval_token on approved decision is rejected before claiming
    with pytest.raises(ValueError, match="approval_token"):
        await ingress.submit_refund_decision(
            authorization="Bearer jwt-alice",
            conversation_id="conv-hitl-1",
            execution_id=exec_id,
            decision="approved",
            approval_token=None,
        )

    # Step 2: Approve with Backend-issued token -> executes issue_refund once, no token in ckpt
    secret_approval_token = "1893456000.aaaaaaa1.hmacsig12345"
    approved_res = await ingress.submit_refund_decision(
        authorization="Bearer jwt-alice",
        conversation_id="conv-hitl-1",
        execution_id=exec_id,
        decision="approved",
        approval_token=secret_approval_token,
    )
    assert approved_res.outcome == "executed"  # type: ignore[attr-defined]
    assert repo.statuses == ["running", "waiting_for_approval", "claimed_for_approval", "completed"]
    assert len(mcp.calls) == 1
    assert mcp.calls[0][0] == "issue_refund"
    assert mcp.calls[0][1]["approval_token"] == secret_approval_token
    assert mcp.calls[0][2] == _alice()

    tid = derive_thread_id(
        TrustedRequestScope(org_id=ORG_A, user_id=ALICE_ID, conversation_id="conv-hitl-1")
    )
    ckpt = await saver.aget_tuple({"configurable": {"thread_id": tid}})
    assert ckpt is not None
    serialized = json.dumps(ckpt.checkpoint, default=str) + json.dumps(ckpt.metadata, default=str)
    assert secret_approval_token not in serialized
    assert "hmacsig12345" not in serialized
    assert "jwt-alice" not in serialized

    # Step 3: Rejection path never calls issue_refund
    mcp.calls.clear()
    repo2 = _MemRepo()
    session_orch2 = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_Acceptor()),
        memory_repository=repo2,
        context_assembler=ContextAssemblyService(memory_repository=repo2),
        graph=graph,
    )
    await session_orch2.handle_turn(
        user_context=_alice(),
        auth_token="jwt-alice",
        conversation_id="conv-hitl-reject",
        request_id="req-hitl-2",
        message_text="Refund $250",
    )
    rej = await session_orch2.submit_refund_decision(
        user_context=_alice(),
        conversation_id="conv-hitl-reject",
        execution_id=exec_id,
        decision="rejected",
        auth_token="jwt-alice",
    )
    assert rej.outcome == "executed"
    assert "rejected" in (rej.response_text or "").lower()
    assert mcp.calls == []
