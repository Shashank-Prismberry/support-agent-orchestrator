"""Phase 3.1 Deep DAG HITL Production Integration and Recovery Verification Tests."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from decimal import Decimal
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from support_agent_orchestrator.application.hitl_decisions import (
    HitlDecisionCoordinator,
    HitlDecisionPayload,
)
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import (
    SessionOrchestrationService,
)
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    execution_idempotency_scope,
)
from support_agent_orchestrator.application.specialists import SpecialistNode
from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.checkpointing import derive_thread_id
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    DagExecutionState,
    PendingApprovalOperation,
    TaskResult,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import PlannedTask, PlanProposal, ValidatedPlan
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.memory import (
    ExecutionRecoveryResult,
    ExecutionTransitionError,
)
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter

_TEST_HMAC_SECRET = b"isolated-test-hmac-secret-never-used-in-prod"


# ---------------------------------------------------------------------------
# Contract-faithful Backend Billing & Approval Simulator
# (Mirrors support_ai-backend/app/services/billing_service.py)
# ---------------------------------------------------------------------------


class ContractFaithfulBackendBilling:
    """Faithful in-memory implementation of Backend billing_service.py contracts."""

    def __init__(self, *, org_id: UUID, invoice_id: UUID, amount: Decimal) -> None:
        self.org_id = org_id
        self.invoice_id = invoice_id
        self.invoice_amount = amount
        self.refunded_amount = Decimal("0.00")
        self.status = "paid"
        self.audit_logs: list[dict[str, Any]] = []
        self.idempotency_store: dict[tuple[UUID, str], dict[str, Any]] = {}
        self.consumed_signatures: set[str] = set()
        self.recorded_decisions: dict[str, str] = {}
        self.refund_executions = 0

    @staticmethod
    def _sign_hitl_payload(
        *,
        invoice_id: UUID,
        amount: Decimal,
        org_id: UUID,
        approver_id: UUID,
        expires_at: int,
    ) -> str:
        msg = f"{invoice_id}:{amount:.2f}:{org_id}:{approver_id}:{expires_at}".encode()
        return hmac.new(_TEST_HMAC_SECRET, msg, hashlib.sha256).hexdigest()

    def issue_approval_token(
        self,
        *,
        invoice_id: UUID,
        amount: Decimal,
        org_id: UUID,
        approver_id: UUID,
        ttl_seconds: int = 300,
    ) -> str:
        expires_at = int(time.time()) + ttl_seconds
        sig = self._sign_hitl_payload(
            invoice_id=invoice_id,
            amount=amount,
            org_id=org_id,
            approver_id=approver_id,
            expires_at=expires_at,
        )
        return f"{expires_at}.{approver_id}.{sig}"

    def execute_refund(
        self,
        *,
        org_id: UUID,
        actor_id: UUID,
        invoice_id: UUID,
        amount: Decimal,
        reason: str,
        idempotency_key: str,
        approval_token: str | None,
        actor_is_super_admin: bool = False,
    ) -> tuple[bool, dict[str, Any], str | None]:
        if org_id != self.org_id or invoice_id != self.invoice_id:
            return False, {}, "NOT_FOUND"

        req_hash = hashlib.sha256(
            f"{org_id}:{invoice_id}:{amount:.2f}:{actor_id}".encode()
        ).hexdigest()

        existing = self.idempotency_store.get((org_id, idempotency_key))
        if existing is not None:
            if not hmac.compare_digest(existing["request_hash"], req_hash):
                return False, {}, "CONFLICT"
            return True, existing["response"], None

        remaining = self.invoice_amount - self.refunded_amount
        if amount <= Decimal("0.00") or amount > remaining:
            return False, {}, "BAD_REQUEST"

        if amount > Decimal("100.00"):
            if not approval_token:
                return False, {}, "REQUIRES_APPROVAL"
            parts = approval_token.split(".")
            if len(parts) != 3:
                return False, {}, "FORBIDDEN"
            try:
                exp = int(parts[0])
                approver_uuid = UUID(parts[1])
                sig = parts[2]
            except ValueError:
                return False, {}, "FORBIDDEN"
            if int(time.time()) > exp:
                return False, {}, "FORBIDDEN"
            expected_sig = self._sign_hitl_payload(
                invoice_id=invoice_id,
                amount=amount,
                org_id=org_id,
                approver_id=approver_uuid,
                expires_at=exp,
            )
            if not hmac.compare_digest(sig, expected_sig):
                return False, {}, "FORBIDDEN"
            if approver_uuid == actor_id and not actor_is_super_admin:
                return False, {}, "FORBIDDEN"
            if sig in self.consumed_signatures:
                return False, {}, "FORBIDDEN"
            self.consumed_signatures.add(sig)

        self.refund_executions += 1
        self.refunded_amount += amount
        self.status = (
            "refunded" if self.refunded_amount >= self.invoice_amount else "partially_refunded"
        )
        response = {
            "invoice_id": str(invoice_id),
            "amount": f"{amount:.2f}",
            "status": self.status,
            "refunded_amount": f"{self.refunded_amount:.2f}",
            "remaining_balance": f"{self.invoice_amount - self.refunded_amount:.2f}",
            "idempotency_key": idempotency_key,
        }
        self.idempotency_store[(org_id, idempotency_key)] = {
            "request_hash": req_hash,
            "response": response,
        }
        self.audit_logs.append(
            {
                "action": "refund.issue",
                "org_id": str(org_id),
                "actor_id": str(actor_id),
                "invoice_id": str(invoice_id),
                "idempotency_key": idempotency_key,
            }
        )
        return True, response, None


@dataclass
class _FakeMcpResult:
    success: bool = True
    is_error: bool = False
    data: Any = None
    error: dict[str, Any] | None = None


class _ContractMcpBridge:
    def __init__(self, backend: ContractFaithfulBackendBilling) -> None:
        self._backend = backend
        self.calls: list[tuple[str, dict[str, Any], str | None]] = []
        self.simulate_refund_timeout_once = False

    async def call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any],
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> _FakeMcpResult:
        self.calls.append((tool_name, dict(arguments), idempotency_key))
        if tool_name == "list_invoices":
            return _FakeMcpResult(
                data=[
                    {
                        "id": str(self._backend.invoice_id),
                        "status": self._backend.status,
                        "amount": f"{self._backend.invoice_amount:.2f}",
                    }
                ]
            )
        if tool_name == "get_invoice_details":
            remaining = self._backend.invoice_amount - self._backend.refunded_amount
            return _FakeMcpResult(
                data={
                    "id": str(self._backend.invoice_id),
                    "status": self._backend.status,
                    "amount": f"{self._backend.invoice_amount:.2f}",
                    "remaining_balance": f"{remaining:.2f}",
                    "refund_eligible": True,
                }
            )
        if tool_name == "issue_refund":
            ok, data, err_code = self._backend.execute_refund(
                org_id=user_context.org_id,
                actor_id=user_context.id,
                invoice_id=UUID(str(arguments["invoice_id"])),
                amount=Decimal(str(arguments["amount"])),
                reason=str(arguments["reason"]),
                idempotency_key=idempotency_key or str(arguments["idempotency_key"]),
                approval_token=arguments.get("approval_token"),
            )
            if self.simulate_refund_timeout_once:
                self.simulate_refund_timeout_once = False
                raise TimeoutError("Simulated timeout after Backend commit")
            if not ok:
                return _FakeMcpResult(success=False, is_error=True, error={"code": err_code})
            return _FakeMcpResult(data=data)
        return _FakeMcpResult(data={"status": "ok"})


class _FakeRedisTransport:
    def __init__(self) -> None:
        self._kv: dict[str, str] = {}

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        if key in self._kv:
            return False
        self._kv[key] = value
        return True

    async def set_key(self, key: str, value: str, *, ttl_seconds: int) -> None:
        self._kv[key] = value

    async def get_key(self, key: str) -> str | None:
        return self._kv.get(key)

    async def delete_key_if_value_matches(self, key: str, value: str) -> bool:
        if self._kv.get(key) == value:
            del self._kv[key]
            return True
        return False

    async def renew_key_if_value_matches(
        self, key: str, value: str, *, ttl_seconds: int
    ) -> bool:
        return self._kv.get(key) == value


class _FakeSessionMemoryRepo:
    def __init__(self) -> None:
        self.executions: dict[UUID, dict[str, Any]] = {}

    async def accept_and_mark_running(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        message_text: str,
        lease_owner: str,
    ) -> None:
        self.executions[execution_id] = {
            "scope": scope,
            "status": "running",
            "lease_owner": lease_owner,
            "lease_expired": False,
            "assistant_response": None,
        }

    async def mark_waiting_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None:
        rec = self.executions[execution_id]
        rec["status"] = "waiting_for_approval"
        rec["lease_owner"] = None

    async def resolve_waiting_execution_scope(
        self,
        *,
        execution_id: UUID,
        org_id: UUID,
        conversation_id: str,
    ) -> TrustedRequestScope | None:
        rec = self.executions.get(execution_id)
        if rec and rec["status"] == "waiting_for_approval":
            scope: TrustedRequestScope = rec["scope"]
            if scope.org_id == org_id and scope.conversation_id == conversation_id:
                return scope
        return None

    async def inspect_execution_for_decision(
        self,
        *,
        execution_id: UUID,
        org_id: UUID,
        conversation_id: str,
    ) -> Any:
        rec = self.executions.get(execution_id)
        if not rec:
            return None
        scope: TrustedRequestScope = rec["scope"]
        if scope.org_id != org_id or scope.conversation_id != conversation_id:
            return None
        return SimpleNamespace(
            execution_id=execution_id,
            scope=scope,
            status=rec["status"],
            lease_expired=rec["lease_expired"],
            assistant_response=rec["assistant_response"],
        )

    async def claim_waiting_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> str:
        rec = self.executions.get(execution_id)
        if not rec or rec["status"] != "waiting_for_approval":
            raise ExecutionTransitionError("Not waiting for approval")
        owner = f"claim:{uuid4()}"
        rec["status"] = "running"
        rec["lease_owner"] = owner
        return owner

    async def reclaim_expired_execution_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> str:
        rec = self.executions.get(execution_id)
        if not rec or rec["status"] != "running" or not rec["lease_expired"]:
            raise ExecutionTransitionError("Not reclaimable")
        owner = f"reclaim:{uuid4()}"
        rec["lease_expired"] = False
        rec["lease_owner"] = owner
        return owner

    async def complete_turn(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        content: str,
        lease_owner: str | None = None,
    ) -> None:
        rec = self.executions[execution_id]
        rec["status"] = "completed"
        rec["assistant_response"] = content

    async def mark_failed(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None:
        self.executions[execution_id]["status"] = "failed"

    async def mark_cancelled(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None:
        self.executions[execution_id]["status"] = "cancelled"

    async def recover_abandoned_execution(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        has_checkpoint: bool,
        lease_ttl_seconds: float = 60.0,
    ) -> ExecutionRecoveryResult:
        rec = self.executions.get(execution_id)
        if not rec or rec["status"] != "running":
            return ExecutionRecoveryResult(outcome="not_recoverable", execution_id=execution_id)
        if not rec["lease_expired"]:
            return ExecutionRecoveryResult(outcome="still_active", execution_id=execution_id)
        owner = f"recovery:{uuid4()}"
        rec["lease_owner"] = owner
        return ExecutionRecoveryResult(
            outcome="claimed",
            execution_id=execution_id,
            lease_owner=owner,
        )


class _DeepAnalyzer(RequestAnalyzer):
    async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
        return RequestAnalysis(
            mode="deep",
            intent="billing",
            requested_outcomes=("check invoices", "issue refund"),
        )


class _FixedPlanner(Planner):
    def __init__(self, proposal: PlanProposal) -> None:
        self._proposal = proposal

    async def plan(self, request: PlanningInput) -> PlanProposal:
        return self._proposal


class _UnusedRouter(SupervisorRouter):
    async def route(self, routing_input: Any) -> object:
        return {"active_agent": "billing"}


class _ScriptedGenerator(AgentResponseGenerator):
    def __init__(self, responses: dict[str, str]) -> None:
        self._responses = responses
        self.invocations: list[str] = []

    async def generate(self, request: GenerationRequest) -> object:
        prompt = request.messages[-1].content
        for task_id, output in self._responses.items():
            if f"Task ID: {task_id}\n" in prompt:
                self.invocations.append(task_id)
                return output
        return "Completed."


# ---------------------------------------------------------------------------
# 1. JsonPlusSerializer (AsyncPostgresSaver serde) & Legacy Compatibility
# ---------------------------------------------------------------------------


class TestPostgresSerializerAndCompatibility:
    def test_jsonplus_roundtrip_and_no_secrets_in_checkpoint(self) -> None:
        serde = JsonPlusSerializer()
        inv_id = str(uuid4())
        t1 = PlannedTask(
            task_id="list_inv",
            specialist="billing",
            objective="List invoices",
            expected_outputs=("invoices",),
        )
        t2 = PlannedTask(
            task_id="refund_inv",
            specialist="billing",
            objective="Issue refund",
            expected_outputs=("refund",),
            depends_on=("list_inv",),
        )
        plan = ValidatedPlan(tasks=(t1, t2))
        state = create_initial_execution_state(plan)
        state = transition_task(state, "list_inv", "running")
        state = transition_task(
            state,
            "list_inv",
            "succeeded",
            result=TaskResult(
                task_id="list_inv",
                status="succeeded",
                summary="Found invoice",
                structured_outputs=({"id": inv_id, "amount": "150.00"},),
            ),
        )
        state = transition_task(state, "refund_inv", "ready")
        state = transition_task(state, "refund_inv", "running")
        pending = PendingApprovalOperation(
            task_id="refund_inv",
            specialist="billing",
            tool_name="issue_refund",
            arguments={
                "invoice_id": inv_id,
                "amount": "150.00",
                "reason": "Double charge",
                "idempotency_key": "exec1:refund_inv:issue_refund",
            },
            invoice_id=inv_id,
            amount="150.00",
            reason="Double charge",
            idempotency_key="exec1:refund_inv:issue_refund",
        )
        state = transition_task(
            state,
            "refund_inv",
            "waiting_for_approval",
            pending_approval=pending,
        )

        kind, raw_bytes = serde.dumps_typed(state)
        assert b"approval_token" not in raw_bytes
        assert b"Bearer" not in raw_bytes
        loaded = serde.loads_typed((kind, raw_bytes))
        plan_dump = (
            loaded.plan if isinstance(loaded.plan, dict) else loaded.plan.model_dump(mode="json")
        )
        rehydrated = DagExecutionState.model_validate_json(
            json.dumps(
                {
                    "plan": plan_dump,
                    "task_statuses": dict(loaded.task_statuses),
                    "task_results": {
                        k: v if isinstance(v, dict) else v.model_dump(mode="json")
                        for k, v in loaded.task_results.items()
                    },
                    "pending_approval": (
                        loaded.pending_approval
                        if isinstance(loaded.pending_approval, dict)
                        else loaded.pending_approval.model_dump(mode="json")
                    ),
                }
            )
        )
        assert rehydrated.pending_approval == pending
        assert rehydrated.get_result("list_inv").structured_outputs == (
            {"id": inv_id, "amount": "150.00"},
        )

    def test_legacy_phase0_dag_checkpoint_deserializes_safely(self) -> None:
        legacy_json = json.dumps(
            {
                "plan": {
                    "tasks": [
                        {
                            "task_id": "t1",
                            "specialist": "triage",
                            "objective": "Lookup ticket",
                            "expected_outputs": ["ticket"],
                            "depends_on": [],
                        }
                    ]
                },
                "task_statuses": {"t1": "succeeded"},
                "task_results": {
                    "t1": {
                        "task_id": "t1",
                        "status": "succeeded",
                        "summary": "Ticket TCK-1 is open",
                        "evidence": [],
                    }
                },
            }
        )
        restored = DagExecutionState.model_validate_json(legacy_json)
        assert restored.is_terminal
        assert restored.pending_approval is None
        assert restored.plan.tasks[0].condition is None
        assert restored.get_result("t1").structured_outputs == ()
        assert restored.get_result("t1").is_empty_result is False


# ---------------------------------------------------------------------------
# 2. Full End-to-End, Approval Matrix, Idempotency, & Restart Recovery
# ---------------------------------------------------------------------------


class TestPhase31IntegrationMatrix:
    @pytest.mark.asyncio
    async def test_e2e_pause_restart_approve_idempotency_and_audit(self) -> None:
        org_id = uuid4()
        bob_id = uuid4()
        alice_id = uuid4()
        inv_id = uuid4()

        backend = ContractFaithfulBackendBilling(
            org_id=org_id, invoice_id=inv_id, amount=Decimal("150.00")
        )
        mcp = _ContractMcpBridge(backend)
        proposal = PlanProposal(
            disposition="ready",
            tasks=(
                PlannedTask(
                    task_id="list_inv",
                    specialist="billing",
                    objective="List invoices",
                    expected_outputs=("invoices",),
                ),
                PlannedTask(
                    task_id="get_inv",
                    specialist="billing",
                    objective="Get invoice details",
                    expected_outputs=("details",),
                    depends_on=("list_inv",),
                ),
                PlannedTask(
                    task_id="refund_inv",
                    specialist="billing",
                    objective="Issue refund for $150.00",
                    expected_outputs=("refund",),
                    depends_on=("get_inv",),
                ),
            ),
        )
        gen = _ScriptedGenerator(
            {
                "list_inv": json.dumps({"tool_name": "list_invoices", "arguments": {}}),
                "get_inv": json.dumps(
                    {"tool_name": "get_invoice_details", "arguments": {"invoice_id": str(inv_id)}}
                ),
                "refund_inv": json.dumps(
                    {
                        "tool_name": "issue_refund",
                        "arguments": {
                            "invoice_id": str(inv_id),
                            "amount": 150,
                            "reason": "Double charge",
                        },
                    }
                ),
            }
        )
        saver = MemorySaver()

        def make_graph() -> Any:
            dispatcher = SpecialistTaskDispatcher(
                billing=gen, triage=gen, knowledge=gen, mcp_client=mcp
            )
            specialists = {
                "triage": SpecialistNode("triage", gen, task_executor=dispatcher),
                "knowledge": SpecialistNode("knowledge", gen, task_executor=dispatcher),
                "billing": SpecialistNode("billing", gen, task_executor=dispatcher),
            }
            return build_orchestration_graph(
                _UnusedRouter(),
                analyzer=_DeepAnalyzer(),
                planning_service=PlanningService(_FixedPlanner(proposal)),
                conversational_generator=gen,
                specialists=specialists,
                dag_scheduler=DagScheduler(dispatcher),
                checkpointer=saver,
            )

        bob_ctx = TrustedUserContext(
            id=bob_id,
            org_id=org_id,
            role="Agent",
            permissions=("billing:read", "refund.issue"),
            authorized_kb_tiers=("public",),
        )
        conv_uuid = uuid4()
        conv_id = str(conv_uuid)
        exec_id = uuid4()
        scope = TrustedRequestScope(org_id=org_id, user_id=bob_id, conversation_id=conv_id)
        thread_id = derive_thread_id(scope, channel="customer")

        memory_repo = _FakeSessionMemoryRepo()
        await memory_repo.accept_and_mark_running(
            execution_id=exec_id,
            scope=scope,
            message_text="Refund my double charge",
            lease_owner="worker-1",
        )

        graph_1 = make_graph()
        with execution_idempotency_scope(str(exec_id)):
            paused = await graph_1.ainvoke(
                create_internal_graph_input(
                    messages=[HumanMessage(content="Refund my double charge")],
                    user_context=bob_ctx,
                    thread_id=thread_id,
                )
            )
        assert paused.disposition == "waiting_for_approval"
        await memory_repo.mark_waiting_for_approval(
            execution_id=exec_id, scope=scope, lease_owner="worker-1"
        )
        # Worker 1 stops; recovery check during waiting_for_approval preserves waiting state
        rec_wait = await memory_repo.recover_abandoned_execution(
            execution_id=exec_id, scope=scope, has_checkpoint=True
        )
        assert rec_wait.outcome == "not_recoverable"

        # Worker 2 restarts with fresh graph and HitlDecisionCoordinator
        graph_2 = make_graph()
        orch_2 = SessionOrchestrationService(
            acceptance_service=SimpleNamespace(),  # type: ignore[arg-type]
            memory_repository=memory_repo,  # type: ignore[arg-type]
            context_assembler=SimpleNamespace(),  # type: ignore[arg-type]
            graph=graph_2,
        )
        redis_transport = _FakeRedisTransport()
        coord = HitlDecisionCoordinator(
            transport=redis_transport,  # type: ignore[arg-type]
            session_orchestrator=orch_2,
        )

        # Scenario: Alice (different user) issues valid Backend HMAC approval token
        valid_token = backend.issue_approval_token(
            invoice_id=inv_id,
            amount=Decimal("150.00"),
            org_id=org_id,
            approver_id=alice_id,
        )
        decision_id = uuid4()
        payload = HitlDecisionPayload(
            decision_id=decision_id,
            decision="approved",
            invoice_id=inv_id,
            amount=Decimal("150.00"),
            org_id=org_id,
            approver_id=alice_id,
            approval_token=valid_token,
            reason="Verified double charge",
            idempotency_key=str(paused.interrupt_payload["idempotency_key"]),
            execution_id=exec_id,
            thread_id=conv_uuid,
            mode="customer",
        )
        outcome_1 = await coord.process_decision(payload)
        assert outcome_1.status == "resumed"
        assert backend.refund_executions == 1
        assert backend.status == "refunded"
        assert len(backend.audit_logs) == 1

        # Duplicate decision delivery -> deduplicated without second refund
        outcome_2 = await coord.process_decision(payload)
        assert outcome_2.status == "duplicate"
        assert backend.refund_executions == 1

        # Upstream tasks executed only once; MCP issue_refund executed once
        assert gen.invocations == ["list_inv", "get_inv", "refund_inv"]
        assert [c[0] for c in mcp.calls] == [
            "list_invoices",
            "get_invoice_details",
            "issue_refund",
        ]

    @pytest.mark.asyncio
    async def test_approval_decision_matrix_rejects_expired_tampered_wrong_scope_and_self_approve(
        self,
    ) -> None:
        org_id = uuid4()
        wrong_org = uuid4()
        bob_id = uuid4()
        alice_id = uuid4()
        inv_id = uuid4()
        other_inv_id = uuid4()

        backend = ContractFaithfulBackendBilling(
            org_id=org_id, invoice_id=inv_id, amount=Decimal("150.00")
        )
        mcp = _ContractMcpBridge(backend)
        bob_ctx = TrustedUserContext(
            id=bob_id,
            org_id=org_id,
            role="Agent",
            permissions=("billing:read", "refund.issue"),
            authorized_kb_tiers=("public",),
        )
        req = {
            "invoice_id": str(inv_id),
            "amount": "150.00",
            "reason": "Double charge",
            "idempotency_key": "idem-matrix-1",
        }

        # 1. Expired token
        expired_tok = backend.issue_approval_token(
            invoice_id=inv_id,
            amount=Decimal("150.00"),
            org_id=org_id,
            approver_id=alice_id,
            ttl_seconds=-10,
        )
        res = await mcp.call_tool(
            "issue_refund", {**req, "approval_token": expired_tok}, user_context=bob_ctx
        )
        assert res.is_error and res.error == {"code": "FORBIDDEN"}

        # 2. Tampered / invalid token
        res = await mcp.call_tool(
            "issue_refund", {**req, "approval_token": "123.bad.sig"}, user_context=bob_ctx
        )
        assert res.is_error and res.error == {"code": "FORBIDDEN"}

        # 3. Wrong invoice bound in token
        wrong_inv_tok = backend.issue_approval_token(
            invoice_id=other_inv_id,
            amount=Decimal("150.00"),
            org_id=org_id,
            approver_id=alice_id,
        )
        res = await mcp.call_tool(
            "issue_refund", {**req, "approval_token": wrong_inv_tok}, user_context=bob_ctx
        )
        assert res.is_error and res.error == {"code": "FORBIDDEN"}

        # 4. Wrong amount bound in token
        wrong_amt_tok = backend.issue_approval_token(
            invoice_id=inv_id,
            amount=Decimal("120.00"),
            org_id=org_id,
            approver_id=alice_id,
        )
        res = await mcp.call_tool(
            "issue_refund", {**req, "approval_token": wrong_amt_tok}, user_context=bob_ctx
        )
        assert res.is_error and res.error == {"code": "FORBIDDEN"}

        # 5. Wrong org bound in token
        wrong_org_tok = backend.issue_approval_token(
            invoice_id=inv_id,
            amount=Decimal("150.00"),
            org_id=wrong_org,
            approver_id=alice_id,
        )
        res = await mcp.call_tool(
            "issue_refund", {**req, "approval_token": wrong_org_tok}, user_context=bob_ctx
        )
        assert res.is_error and res.error == {"code": "FORBIDDEN"}

        # 6. Separation of duties (self-approval by actor Bob)
        self_tok = backend.issue_approval_token(
            invoice_id=inv_id,
            amount=Decimal("150.00"),
            org_id=org_id,
            approver_id=bob_id,
        )
        res = await mcp.call_tool(
            "issue_refund", {**req, "approval_token": self_tok}, user_context=bob_ctx
        )
        assert res.is_error and res.error == {"code": "FORBIDDEN"}
        assert backend.refund_executions == 0

    @pytest.mark.asyncio
    async def test_crash_after_commit_timeout_and_different_idempotency_key_protection(
        self,
    ) -> None:
        org_id = uuid4()
        bob_id = uuid4()
        alice_id = uuid4()
        inv_id = uuid4()

        backend = ContractFaithfulBackendBilling(
            org_id=org_id, invoice_id=inv_id, amount=Decimal("150.00")
        )
        mcp = _ContractMcpBridge(backend)
        bob_ctx = TrustedUserContext(
            id=bob_id,
            org_id=org_id,
            role="Agent",
            permissions=("billing:read", "refund.issue"),
            authorized_kb_tiers=("public",),
        )
        tok = backend.issue_approval_token(
            invoice_id=inv_id,
            amount=Decimal("150.00"),
            org_id=org_id,
            approver_id=alice_id,
        )

        # Simulate timeout AFTER Backend commits the refund
        mcp.simulate_refund_timeout_once = True
        with pytest.raises(TimeoutError):
            await mcp.call_tool(
                "issue_refund",
                {
                    "invoice_id": str(inv_id),
                    "amount": "150.00",
                    "reason": "Double charge",
                    "idempotency_key": "idem-crash-1",
                    "approval_token": tok,
                },
                user_context=bob_ctx,
                idempotency_key="idem-crash-1",
            )
        assert backend.refund_executions == 1

        # Recovery / replay with SAME idempotency_key returns original result (no 2nd refund)
        replay = await mcp.call_tool(
            "issue_refund",
            {
                "invoice_id": str(inv_id),
                "amount": "150.00",
                "reason": "Double charge",
                "idempotency_key": "idem-crash-1",
                "approval_token": tok,
            },
            user_context=bob_ctx,
            idempotency_key="idem-crash-1",
        )
        assert replay.success and replay.data["status"] == "refunded"
        assert backend.refund_executions == 1

        # Different idempotency_key for same invoice is rejected (remaining balance = 0)
        tok2 = backend.issue_approval_token(
            invoice_id=inv_id,
            amount=Decimal("150.00"),
            org_id=org_id,
            approver_id=alice_id,
        )
        dup_diff_key = await mcp.call_tool(
            "issue_refund",
            {
                "invoice_id": str(inv_id),
                "amount": "150.00",
                "reason": "Second attempt",
                "idempotency_key": "idem-crash-2",
                "approval_token": tok2,
            },
            user_context=bob_ctx,
            idempotency_key="idem-crash-2",
        )
        assert dup_diff_key.is_error and dup_diff_key.error == {"code": "BAD_REQUEST"}
        assert backend.refund_executions == 1
