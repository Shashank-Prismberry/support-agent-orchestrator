"""Comprehensive tests for v4.1 Backend-to-Orchestrator HITL integration and MCP alignment."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from support_agent_orchestrator.api.app import create_app
from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.hitl_decisions import (
    HITL_DECISION_DONE_PREFIX,
    HITL_EXEC_DONE_PREFIX,
    HITL_JOB_CTX_PREFIX,
    HitlCorrelationError,
    HitlDecisionCoordinator,
    HitlDecisionInProgressError,
    HitlDecisionPayload,
)
from support_agent_orchestrator.application.ingress import AuthenticatedRequestService
from support_agent_orchestrator.application.internal_auth import (
    InternalServiceAuthError,
    InternalServiceUnavailableError,
    InternalServiceVerifier,
    build_internal_signature,
)
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import SessionOrchestrationService
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.application.worker import (
    HitlDecisionStreamProcessor,
    RedisChatJobProcessor,
    RedisChatWorker,
    build_process_consumer_id,
)
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.planning import PlanProposal
from support_agent_orchestrator.domain.redis_jobs import RedisChatEvent
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.domain.tool_contract import CANONICAL_TOOL_DEFINITIONS
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.mcp_client import ProductionMCPClient
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import MockMCPClient
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.memory import (
    ExecutionInProgressError,
    ExecutionStateSnapshot,
    ExecutionTransitionError,
)
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.redis import RedisStreamTransport
from support_agent_orchestrator.ports.routing import SupervisorRouter

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
STAFF_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")
ADMIN_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
CUST_USER_ID = UUID("ccccccc1-1111-1111-1111-111111111111")
CUST_RECORD_ID = UUID("ccccccc2-2222-2222-2222-222222222222")
INVOICE_ID = UUID("769a2504-7c6c-5950-88f9-6382cfeafd12")
SHARED_SECRET = "test-internal-service-key-min-32-chars"


def _customer_ctx() -> TrustedUserContext:
    return TrustedUserContext(
        id=CUST_USER_ID,
        email="charlie@customer.com",
        full_name="Charlie Customer",
        org_id=ORG_A,
        customer_id=CUST_RECORD_ID,
        role="End_Customer",
        permissions=("ticket.read:own", "ticket.write:own"),
        authorized_kb_tiers=("public",),
    )


def _staff_ctx() -> TrustedUserContext:
    return TrustedUserContext(
        id=STAFF_ID,
        email="bob@orga.com",
        full_name="Bob Agent",
        org_id=ORG_A,
        customer_id=None,
        role="Support_Agent",
        permissions=(
            "ticket.read:org",
            "ticket.write:org",
            "ticket.status:update",
            "refund.issue",
        ),
        authorized_kb_tiers=("public", "internal_staff"),
    )


class _RedisFake(RedisStreamTransport):
    def __init__(self) -> None:
        self.kv: dict[str, str] = {}
        self.locks: dict[str, str] = {}
        self.histories: dict[str, list[str]] = {}
        self.results: dict[str, str] = {}
        self.acked: list[str] = []
        self.dlq_entries: list[tuple[str, dict[str, str]]] = []
        self.groups_created: list[tuple[str, str]] = []
        self.read_queues: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self.autoclaim_queues: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        self.delivery_counts: dict[str, int] = {}
        self.fail_set_nx = False
        self.fail_on_resume_calls = 0
        self.fail_renew_key = False
        self.renewed_keys: list[str] = []
        self.renewed_job_locks: list[str] = []
        self.fail_emit_done_once = False

    async def ensure_consumer_group(self, stream_key: str, group_name: str) -> None:
        self.groups_created.append((stream_key, group_name))

    async def read_group(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        count: int,
        block_ms: int,
    ) -> list[tuple[str, dict[str, Any]]]:
        q = self.read_queues.get(stream_key, [])
        items = q[:count]
        self.read_queues[stream_key] = q[count:]
        return items

    async def autoclaim(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        min_idle_ms: int,
        start_id: str,
        count: int,
    ) -> list[tuple[str, dict[str, Any]]]:
        q = self.autoclaim_queues.get(stream_key, [])
        items = q[:count]
        self.autoclaim_queues[stream_key] = q[count:]
        return items

    async def get_delivery_count(self, stream_key: str, group_name: str, entry_id: str) -> int:
        return self.delivery_counts.get(entry_id, 1)

    async def ack_message(self, stream_key: str, group_name: str, entry_id: str) -> None:
        self.acked.append(entry_id)

    async def add_to_dlq(self, dlq_stream_key: str, fields: dict[str, str]) -> str:
        self.dlq_entries.append((dlq_stream_key, dict(fields)))
        return f"dlq-{len(self.dlq_entries)}"

    async def has_terminal_result(self, job_id: str) -> bool:
        return job_id in self.results

    async def get_history_length(self, job_id: str) -> int:
        return len(self.histories.get(job_id, []))

    async def acquire_job_lock(self, job_id: str, worker_id: str, ttl_seconds: int) -> bool:
        if job_id in self.locks:
            return False
        self.locks[job_id] = worker_id
        return True

    async def renew_job_lock(self, job_id: str, worker_id: str, ttl_seconds: int) -> bool:
        if self.locks.get(job_id) == worker_id:
            self.renewed_job_locks.append(job_id)
            return True
        return False

    async def release_job_lock(self, job_id: str, worker_id: str) -> bool:
        if self.locks.get(job_id) == worker_id:
            del self.locks[job_id]
            return True
        return False

    async def emit_atomic_event(
        self,
        job_id: str,
        event: RedisChatEvent,
        *,
        ttl_seconds: int,
    ) -> None:
        if self.fail_emit_done_once and event.type == "done":
            self.fail_emit_done_once = False
            raise ConnectionError("Simulated crash before done event")
        serialized = event.to_json()
        self.histories.setdefault(job_id, []).append(serialized)
        if event.is_terminal:
            self.results[job_id] = serialized

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        if self.fail_set_nx:
            raise ConnectionError("Redis unavailable")
        if key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def renew_key_lock(self, key: str, owner_token: str, *, ttl_seconds: int) -> bool:
        if self.fail_renew_key:
            return False
        if self.kv.get(key) == owner_token:
            self.renewed_keys.append(key)
            return True
        return False

    async def get_key(self, key: str) -> str | None:
        return self.kv.get(key)

    async def set_key(self, key: str, value: str, *, ttl_seconds: int) -> None:
        self.kv[key] = value

    async def delete_key(self, key: str, *, expected_value: str | None = None) -> bool:
        if key not in self.kv:
            return False
        if expected_value is not None and self.kv[key] != expected_value:
            return False
        del self.kv[key]
        return True


def _build_hitl_harness(transport: _RedisFake):
    mcp_calls: list[tuple[str, dict[str, Any]]] = []
    resume_count = {"count": 0}

    class _MCP:
        async def discover_tools(self):
            return ()

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ) -> Any:
            mcp_calls.append((name, dict(arguments)))

            class _Res:
                success = True
                is_error = False
                error = None
                data = {
                    "invoice_id": str(INVOICE_ID),
                    "amount": "250.00",
                    "status": "refunded",
                }

            return _Res()

    class _Analyzer(RequestAnalyzer):
        async def analyze(self, _inp: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="quick",
                intent="billing",
                requested_outcomes=("issue refund",),
            )

    class _Router(SupervisorRouter):
        async def route(self, _inp) -> str:
            return "billing"

    class _Planner(Planner):
        async def plan(self, _inp: PlanningInput) -> PlanProposal:
            raise AssertionError("not used")

    class _Gen(AgentResponseGenerator):
        async def generate(self, _req: GenerationRequest) -> object:
            return {
                "tool_name": "issue_refund",
                "arguments": {
                    "invoice_id": str(INVOICE_ID),
                    "amount": "250.00",
                    "reason": "Damaged product",
                    "idempotency_key": "hitl-idemp-1",
                },
            }

    gen = _Gen()
    dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=_MCP())
    graph = build_orchestration_graph(
        router=_Router(),
        analyzer=_Analyzer(),
        planning_service=PlanningService(_Planner()),
        conversational_generator=gen,
        specialists=build_specialist_nodes(
            triage=gen,
            knowledge=gen,
            billing=gen,
            task_executor=dispatcher,
        ),
        dag_scheduler=DagScheduler(dispatcher),
        result_aggregator=AggregationService(),
        checkpointer=InMemorySaver(),
    )

    class _MemRepo:
        def __init__(self) -> None:
            self.execs: dict[UUID, tuple[TrustedRequestScope, str]] = {}
            self.responses: dict[UUID, str] = {}
            self.lease_expired: dict[UUID, bool] = {}

        async def load_recent_messages(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def load_messages_with_metadata(self, scope, *, limit=20, exclude_message_id=None):
            return ()

        async def search_conversation_messages(
            self, scope, *, terms, limit=20, before_message_order=None
        ):
            return ()

        async def mark_running(
            self, *, execution_id, scope, lease_owner=None, lease_ttl_seconds=150.0
        ):
            self.execs[execution_id] = (scope, "running")
            return "lease-1"

        async def complete_turn(self, *, execution_id, scope, content, lease_owner=None):
            self.execs[execution_id] = (scope, "completed")
            self.responses[execution_id] = content

        async def mark_failed(self, *, execution_id, scope, lease_owner=None):
            self.execs[execution_id] = (scope, "failed")

        async def mark_cancelled(self, *, execution_id, scope, lease_owner=None):
            self.execs[execution_id] = (scope, "cancelled")

        async def renew_lease(self, *, execution_id, scope, lease_owner, lease_ttl_seconds=150.0):
            return None

        async def recover_abandoned_execution(
            self, *, execution_id, scope, has_checkpoint, lease_ttl_seconds=150.0
        ):
            raise AssertionError("not used")

        async def mark_waiting_for_approval(self, *, execution_id, scope, lease_owner=None):
            self.execs[execution_id] = (scope, "waiting_for_approval")

        async def claim_waiting_for_approval(self, *, execution_id, scope, lease_ttl_seconds=150.0):
            assert self.execs[execution_id] == (scope, "waiting_for_approval")
            self.execs[execution_id] = (scope, "running")
            return "claim-2"

        async def resolve_waiting_execution_scope(self, *, execution_id, org_id, conversation_id):
            rec = self.execs.get(execution_id)
            if (
                rec
                and rec[1] == "waiting_for_approval"
                and rec[0].org_id == org_id
                and rec[0].conversation_id == conversation_id
            ):
                return rec[0]
            return None

        async def get_assistant_response(self, *, execution_id, scope):
            return self.responses.get(execution_id)

        async def get_execution_status(self, *, execution_id, scope):
            rec = self.execs.get(execution_id)
            if rec and rec[0] == scope:
                return rec[1]
            return None

        async def inspect_execution_for_decision(self, *, execution_id, org_id, conversation_id):
            rec = self.execs.get(execution_id)
            if rec is None or rec[0].org_id != org_id or rec[0].conversation_id != conversation_id:
                return None
            return ExecutionStateSnapshot(
                status=rec[1],
                scope=rec[0],
                lease_expired=self.lease_expired.get(execution_id, True),
                assistant_response=self.responses.get(execution_id),
            )

        async def reclaim_expired_execution_for_approval(
            self, *, execution_id, scope, lease_ttl_seconds=150.0
        ):
            rec = self.execs.get(execution_id)
            if rec is None or rec[0] != scope or rec[1] != "running":
                raise ExecutionTransitionError("Not recoverable")
            if not self.lease_expired.get(execution_id, True):
                raise ExecutionInProgressError("Still active")
            self.lease_expired[execution_id] = False
            return "reclaimed-owner-3"

    class _Acceptor:
        def __init__(self) -> None:
            self._seen: dict[str, tuple[UUID, str]] = {}

        async def accept(self, candidate: AcceptanceCandidate) -> AtomicAcceptanceRecord:
            req_id = candidate.request.request_id
            if req_id in self._seen:
                eid, _ = self._seen[req_id]
                return AtomicAcceptanceRecord(
                    outcome="duplicate",
                    execution_id=eid,
                    message_id=uuid4(),
                    stored_fingerprint_version=1,
                )
            eid = uuid4()
            self._seen[req_id] = (eid, candidate.fingerprints_by_version[1])
            return AtomicAcceptanceRecord(
                outcome="accepted",
                execution_id=eid,
                message_id=uuid4(),
            )

    repo = _MemRepo()
    session_orch = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_Acceptor()),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph,
    )

    orig_submit = session_orch.submit_refund_decision

    async def _tracked_submit(**kwargs):
        if transport.fail_on_resume_calls > 0:
            transport.fail_on_resume_calls -= 1
            raise ConnectionError("Transient resume outage")
        await asyncio.sleep(0.01)
        resume_count["count"] += 1
        return await orig_submit(**kwargs)

    session_orch.submit_refund_decision = _tracked_submit  # type: ignore[method-assign]

    job_processor = RedisChatJobProcessor(
        transport=transport,
        session_orchestrator=session_orch,
    )
    job_processor._repo_ref = repo  # type: ignore[attr-defined]
    coordinator = HitlDecisionCoordinator(
        transport=transport,
        session_orchestrator=session_orch,
        job_processor=job_processor,
    )
    return job_processor, coordinator, session_orch, mcp_calls, resume_count


def _job_fields(
    *,
    job_id: UUID,
    thread_id: UUID,
    ctx: TrustedUserContext,
    mode: str,
) -> dict[str, str]:
    return {
        "payload": json.dumps(
            {
                "job_id": str(job_id),
                "thread_id": str(thread_id),
                "ticket_id": None,
                "mode": mode,
                "message": "Please refund $250.00",
                "created_at": datetime.now(UTC).isoformat(),
                "context": {
                    "id": str(ctx.id),
                    "org_id": str(ctx.org_id),
                    "customer_id": str(ctx.customer_id) if ctx.customer_id else None,
                    "role": ctx.role,
                    "permissions": list(ctx.permissions),
                    "authorized_kb_tiers": list(ctx.authorized_kb_tiers),
                    "email": ctx.email,
                    "full_name": ctx.full_name,
                },
            }
        )
    }


def _signed_headers(
    *,
    raw_body: bytes,
    ts: int,
    service_id: str = "agentic-backend",
    method: str = "POST",
    path: str = "/internal/hitl/decision",
    secret: str = SHARED_SECRET,
) -> dict[str, str]:
    sig = build_internal_signature(
        service_id=service_id,
        timestamp=ts,
        method=method,
        path=path,
        raw_body=raw_body,
        secret=secret,
    )
    return {
        "Content-Type": "application/json",
        "X-Service-Id": service_id,
        "X-Timestamp": str(ts),
        "X-Service-Signature": sig,
    }


# ---------------------------------------------------------------------------
# 1. HMAC Verification Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_hmac_verifier_enforces_headers_skew_canonical_and_fail_closed_replay() -> None:
    transport = _RedisFake()
    now = 1_760_000_000
    verifier = InternalServiceVerifier(
        internal_service_key=SHARED_SECRET,
        replay_transport=transport,
        clock=lambda: float(now),
    )
    body = b'{"decision":"approved"}'
    valid_sig = build_internal_signature(
        service_id="agentic-backend",
        timestamp=now,
        method="POST",
        path="/internal/hitl/decision",
        raw_body=body,
        secret=SHARED_SECRET,
    )

    assert (
        await verifier.verify_request(
            service_id="agentic-backend",
            timestamp=str(now),
            signature=valid_sig,
            method="POST",
            path="/internal/hitl/decision",
            raw_body=body,
        )
        == "agentic-backend"
    )

    # Replayed signature rejected
    with pytest.raises(InternalServiceAuthError, match="Replayed"):
        await verifier.verify_request(
            service_id="agentic-backend",
            timestamp=str(now),
            signature=valid_sig,
            method="POST",
            path="/internal/hitl/decision",
            raw_body=body,
        )

    # Missing headers rejected
    with pytest.raises(InternalServiceAuthError, match="Missing"):
        await verifier.verify_request(
            service_id=None,
            timestamp=str(now),
            signature=valid_sig,
            method="POST",
            path="/internal/hitl/decision",
            raw_body=body,
        )

    # Unknown service ID rejected
    bad_svc_sig = build_internal_signature(
        service_id="rogue-service",
        timestamp=now,
        method="POST",
        path="/internal/hitl/decision",
        raw_body=body,
        secret=SHARED_SECRET,
    )
    with pytest.raises(InternalServiceAuthError, match="Unknown"):
        await verifier.verify_request(
            service_id="rogue-service",
            timestamp=str(now),
            signature=bad_svc_sig,
            method="POST",
            path="/internal/hitl/decision",
            raw_body=body,
        )

    # Modified body, method, path, or wrong secret rejected
    for kwargs in (
        {"raw_body": b'{"decision":"rejected"}'},
        {"method": "PUT"},
        {"path": "/internal/hitl/other"},
        {"signature": "0" * 64},
    ):
        params: dict[str, Any] = {
            "service_id": "agentic-backend",
            "timestamp": str(now),
            "signature": valid_sig,
            "method": "POST",
            "path": "/internal/hitl/decision",
            "raw_body": body,
            **kwargs,
        }
        with pytest.raises(InternalServiceAuthError, match="Invalid"):
            await verifier.verify_request(**params)

    # Expired (-61s) and future (+61s) timestamps rejected
    for skew in (-61, 61):
        ts_bad = now + skew
        sig_skew = build_internal_signature(
            service_id="agentic-backend",
            timestamp=ts_bad,
            method="POST",
            path="/internal/hitl/decision",
            raw_body=body,
            secret=SHARED_SECRET,
        )
        with pytest.raises(InternalServiceAuthError, match="expired|skew"):
            await verifier.verify_request(
                service_id="agentic-backend",
                timestamp=str(ts_bad),
                signature=sig_skew,
                method="POST",
                path="/internal/hitl/decision",
                raw_body=body,
            )

    # Redis replay guard failure must FAIL CLOSED (503)
    transport.fail_set_nx = True
    ts_fresh = now + 5
    sig_fresh = build_internal_signature(
        service_id="agentic-backend",
        timestamp=ts_fresh,
        method="POST",
        path="/internal/hitl/decision",
        raw_body=body,
        secret=SHARED_SECRET,
    )
    with pytest.raises(InternalServiceUnavailableError):
        await verifier.verify_request(
            service_id="agentic-backend",
            timestamp=str(ts_fresh),
            signature=sig_fresh,
            method="POST",
            path="/internal/hitl/decision",
            raw_body=body,
        )


# ---------------------------------------------------------------------------
# 2. HTTP Webhook + Dual Delivery + Concurrency + Correlation Tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["customer", "copilot"])
async def test_hitl_required_emits_mode_and_http_webhook_validates_hmac_and_correlation(
    mode: str,
) -> None:
    transport = _RedisFake()
    job_proc, coordinator, session_orch, mcp_calls, resume_count = _build_hitl_harness(transport)
    ctx = _customer_ctx() if mode == "customer" else _staff_ctx()
    job_id = uuid4()
    thread_id = uuid4()
    assert (
        await job_proc.process_entry(
            "1-0", _job_fields(job_id=job_id, thread_id=thread_id, ctx=ctx, mode=mode)
        )
        == "waiting_for_approval"
    )

    events = [json.loads(e) for e in transport.histories[str(job_id)]]
    hitl_ev = events[-1]
    assert hitl_ev["type"] == "hitl_required"
    assert hitl_ev["data"]["mode"] == mode
    exec_id = UUID(hitl_ev["data"]["execution_id"])

    now = int(datetime.now(UTC).timestamp())
    verifier = InternalServiceVerifier(
        internal_service_key=SHARED_SECRET,
        replay_transport=transport,
        clock=lambda: float(now),
    )

    class _StubReqSvc(AuthenticatedRequestService):
        pass

    req_svc = _StubReqSvc(
        identity_resolver=object(),  # type: ignore[arg-type]
        graph=object(),  # type: ignore[arg-type]
        session_orchestrator=session_orch,
    )
    app = create_app(
        request_service=req_svc,
        internal_verifier=verifier,
        hitl_coordinator=coordinator,
    )

    base_payload = {
        "decision_id": str(uuid4()),
        "decision": "approved",
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "approver_id": str(ADMIN_ID),
        "approval_token": "adm-tok-123",
        "reason": "Verified",
        "idempotency_key": "hitl-idemp-1",
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
        "mode": mode,
    }

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # Invalid HMAC rejected before JSON parsing
            bad_res = await client.post(
                "/internal/hitl/decision",
                content=b"{not-json",
                headers=_signed_headers(raw_body=b"{not-json", ts=now, secret="wrong"),
            )
            assert bad_res.status_code == 401

            # Invalid payload rejected with 422
            inv_body = json.dumps({**base_payload, "decision": "maybe"}).encode()
            inv_res = await client.post(
                "/internal/hitl/decision",
                content=inv_body,
                headers=_signed_headers(raw_body=inv_body, ts=now),
            )
            assert inv_res.status_code == 422

            # Correlation mismatches (job_id, execution_id, thread_id, mode) -> 409, no resume
            for override in (
                {"job_id": str(uuid4())},
                {"execution_id": str(uuid4())},
                {"thread_id": str(uuid4())},
                {"mode": "copilot" if mode == "customer" else "customer"},
            ):
                bad_corr = json.dumps(
                    {**base_payload, "decision_id": str(uuid4()), **override}
                ).encode()
                c_res = await client.post(
                    "/internal/hitl/decision",
                    content=bad_corr,
                    headers=_signed_headers(raw_body=bad_corr, ts=now),
                )
                assert c_res.status_code == 409
            assert resume_count["count"] == 0

            # Valid decision resumes once
            ok_body = json.dumps(base_payload).encode()
            ok_res = await client.post(
                "/internal/hitl/decision",
                content=ok_body,
                headers=_signed_headers(raw_body=ok_body, ts=now),
            )
            assert ok_res.status_code == 200
            assert ok_res.json()["status"] == "resumed"
            assert resume_count["count"] == 1
            assert len(mcp_calls) == 1

            # Duplicate delivery with fresh timestamp/signature returns status="duplicate"
            dup_res = await client.post(
                "/internal/hitl/decision",
                content=ok_body,
                headers=_signed_headers(raw_body=ok_body, ts=now + 1),
            )
            assert dup_res.status_code == 200
            assert dup_res.json()["status"] == "duplicate"
            assert resume_count["count"] == 1


@pytest.mark.asyncio
async def test_dual_delivery_and_concurrency_scenarios_resume_at_most_once() -> None:
    async def _pause_job(mode: str = "customer"):
        transport = _RedisFake()
        job_proc, coordinator, _, mcp_calls, resume_count = _build_hitl_harness(transport)
        job_id = uuid4()
        thread_id = uuid4()
        await job_proc.process_entry(
            "1-0",
            _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode=mode),
        )
        exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])
        stream_proc = HitlDecisionStreamProcessor(transport=transport, coordinator=coordinator)
        payload_dict = {
            "decision_id": str(uuid4()),
            "decision": "approved",
            "invoice_id": str(INVOICE_ID),
            "amount": "250.00",
            "org_id": str(ORG_A),
            "approver_id": str(ADMIN_ID),
            "approval_token": "adm-tok-dual",
            "idempotency_key": "hitl-idemp-1",
            "job_id": str(job_id),
            "execution_id": str(exec_id),
            "thread_id": str(thread_id),
            "mode": mode,
        }
        return transport, coordinator, stream_proc, payload_dict, mcp_calls, resume_count

    # 1. HTTP followed by Redis
    t1, coord1, sp1, p1, mcp1, rc1 = await _pause_job()
    r_http = await coord1.process_decision(HitlDecisionPayload.model_validate(p1))
    r_redis = await sp1.process_entry("h-1", {"payload": json.dumps(p1)})
    assert r_http.status == "resumed"
    assert r_redis == "duplicate"
    assert rc1["count"] == 1
    assert len(mcp1) == 1
    assert "h-1" in t1.acked

    # 2. Redis followed by HTTP
    t2, coord2, sp2, p2, mcp2, rc2 = await _pause_job()
    assert await sp2.process_entry("h-2", {"payload": json.dumps(p2)}) == "resumed"
    assert (
        await coord2.process_decision(HitlDecisionPayload.model_validate(p2))
    ).status == "duplicate"
    assert rc2["count"] == 1
    assert len(mcp2) == 1

    # 3. Two concurrent HTTP deliveries
    _, coord3, _, p3, mcp3, rc3 = await _pause_job()
    res_conc_http = await asyncio.gather(
        coord3.process_decision(HitlDecisionPayload.model_validate(p3)),
        coord3.process_decision(HitlDecisionPayload.model_validate(p3)),
        return_exceptions=True,
    )
    assert rc3["count"] == 1
    assert len(mcp3) == 1
    assert any(getattr(r, "status", None) == "resumed" for r in res_conc_http)

    # 4. Two concurrent Redis deliveries
    _, _, sp4, p4, mcp4, rc4 = await _pause_job()
    res_conc_red = await asyncio.gather(
        sp4.process_entry("h-4a", {"payload": json.dumps(p4)}),
        sp4.process_entry("h-4b", {"payload": json.dumps(p4)}),
    )
    assert rc4["count"] == 1
    assert len(mcp4) == 1
    assert "resumed" in res_conc_red

    # 5. HTTP and Redis simultaneously
    _, coord5, sp5, p5, mcp5, rc5 = await _pause_job()
    res_sim = await asyncio.gather(
        coord5.process_decision(HitlDecisionPayload.model_validate(p5)),
        sp5.process_entry("h-5", {"payload": json.dumps(p5)}),
        return_exceptions=True,
    )
    assert rc5["count"] == 1
    assert len(mcp5) == 1
    assert any(r == "resumed" or getattr(r, "status", None) == "resumed" for r in res_sim)

    # 6. Transient failure during handling followed by retry recovers cleanly
    t6, coord6, sp6, p6, mcp6, rc6 = await _pause_job()
    t6.fail_on_resume_calls = 1
    with pytest.raises(ConnectionError):
        await sp6.process_entry("h-6", {"payload": json.dumps(p6)})
    assert "h-6" not in t6.acked  # kept in PEL for retry
    assert rc6["count"] == 0
    # Retry succeeds and acks
    assert await sp6.process_entry("h-6", {"payload": json.dumps(p6)}) == "resumed"
    assert "h-6" in t6.acked
    assert rc6["count"] == 1
    assert len(mcp6) == 1

    # 7. Rejection delivered through both channels executes zero refunds and resumes once
    t7, coord7, sp7, p7, mcp7, rc7 = await _pause_job()
    rej = {**p7, "decision": "rejected", "approval_token": None}
    assert (
        await coord7.process_decision(HitlDecisionPayload.model_validate(rej))
    ).status == "resumed"
    assert await sp7.process_entry("h-7", {"payload": json.dumps(rej)}) == "duplicate"
    assert rc7["count"] == 1
    assert mcp7 == []  # Zero refunds executed!


@pytest.mark.asyncio
async def test_hitl_stream_consumer_recovery_dlq_and_graceful_shutdown() -> None:
    transport = _RedisFake()
    job_proc, coordinator, _, _, resume_count = _build_hitl_harness(transport)
    stream_proc = HitlDecisionStreamProcessor(transport=transport, coordinator=coordinator)
    worker = RedisChatWorker(
        transport=transport,
        processor=job_proc,
        hitl_processor=stream_proc,
        read_block_ms=100,
    )
    await worker.startup()
    assert ("stream:hitl_decisions", "orchestrator_hitl_workers") in transport.groups_created

    # Malformed entry routed to DLQ without crashing
    transport.read_queues["stream:hitl_decisions"] = [("bad-1", {"payload": "{malformed"})]
    processed = await worker.run_once()
    assert processed == 1
    assert "bad-1" in transport.acked
    assert len(transport.dlq_entries) == 1
    assert transport.dlq_entries[0][0] == "stream:hitl_decisions:dlq"

    # Pending entry recovered via autoclaim
    job_id = uuid4()
    thread_id = uuid4()
    await job_proc.process_entry(
        "j-1",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])
    valid_decision = {
        "decision_id": str(uuid4()),
        "decision": "rejected",
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "approver_id": str(ADMIN_ID),
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
        "mode": "customer",
    }
    transport.autoclaim_queues["stream:hitl_decisions"] = [
        ("pend-1", {"payload": json.dumps(valid_decision)})
    ]
    assert await worker.run_once() == 1
    assert "pend-1" in transport.acked
    assert resume_count["count"] == 1

    # Graceful shutdown
    stop_event = asyncio.Event()
    stop_event.set()
    await worker.run_forever(stop_event)


# ---------------------------------------------------------------------------
# 3. MCP `update_ticket_status` resolution Schema Alignment Test
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_update_ticket_status_uses_resolution_and_rejects_reason() -> None:
    props = CANONICAL_TOOL_DEFINITIONS["update_ticket_status"].parameters["properties"]
    assert "resolution" in props
    assert "reason" not in props

    async with ProductionMCPClient(client=MockMCPClient()) as mcp_client:
        dispatcher = SpecialistTaskDispatcher(mcp_client=mcp_client)
        req = SpecialistTaskRequest(
            task_id="t_upd_1",
            specialist="triage",
            objective="Resolve ticket",
            expected_outputs=("Updated status",),
            user_context=_staff_ctx(),
        )
        ok_res = await dispatcher.execute_tool_decision(
            req,
            "update_ticket_status",
            {"ticket_id": "TCK-1001", "status": "resolved", "resolution": "Fixed by patch"},
        )
        assert ok_res.status == "succeeded"

        bad_res = await dispatcher.execute_tool_decision(
            req,
            "update_ticket_status",
            {"ticket_id": "TCK-1001", "status": "resolved", "reason": "Legacy arg"},
        )
        assert bad_res.status == "failed"
        assert bad_res.safe_error_code == "VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# 4. Crash Recovery, Lock Heartbeat, Amount Validation & Consumer Identity
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_post_claim_transient_failure_recovers_while_non_transient_fails() -> None:
    transport = _RedisFake()
    job_proc, coordinator, session_orch, mcp_calls, _ = _build_hitl_harness(transport)
    repo = job_proc._repo_ref  # type: ignore[attr-defined]
    stream_proc = HitlDecisionStreamProcessor(transport=transport, coordinator=coordinator)

    job_id = uuid4()
    thread_id = uuid4()
    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])

    # Simulate transient ConnectionError inside aresume() AFTER claim_waiting_for_approval()
    orig_aresume = session_orch._graph.aresume  # type: ignore[attr-defined]
    calls = {"n": 0}

    async def _flaky_aresume(**kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ConnectionError("MCP transient timeout")
        return await orig_aresume(**kwargs)

    session_orch._graph.aresume = _flaky_aresume  # type: ignore[attr-defined]
    decision_payload = {
        "decision_id": str(uuid4()),
        "decision": "approved",
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "approver_id": str(ADMIN_ID),
        "approval_token": "adm-tok-retry",
        "idempotency_key": "hitl-idemp-1",
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
        "mode": "customer",
    }

    with pytest.raises(ConnectionError):
        await stream_proc.process_entry("d-1", {"payload": json.dumps(decision_payload)})
    assert "d-1" not in transport.acked
    assert transport.dlq_entries == []
    assert repo.execs[exec_id][1] == "waiting_for_approval"

    # Retry succeeds and completes once
    assert (
        await stream_proc.process_entry("d-1", {"payload": json.dumps(decision_payload)})
        == "resumed"
    )
    assert "d-1" in transport.acked
    assert len(mcp_calls) == 1
    assert repo.execs[exec_id][1] == "completed"

    # Non-transient error marks failed and is NOT blindly retried
    job_id_2 = uuid4()
    thread_id_2 = uuid4()
    await job_proc.process_entry(
        "2-0",
        _job_fields(job_id=job_id_2, thread_id=thread_id_2, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id_2 = UUID(json.loads(transport.histories[str(job_id_2)][-1])["data"]["execution_id"])

    async def _bad_aresume(**_kw):
        raise ValueError("Non-transient schema failure")

    session_orch._graph.aresume = _bad_aresume  # type: ignore[attr-defined]
    p2 = {
        **decision_payload,
        "decision_id": str(uuid4()),
        "job_id": str(job_id_2),
        "execution_id": str(exec_id_2),
        "thread_id": str(thread_id_2),
    }
    with pytest.raises(ValueError, match="Non-transient"):
        await coordinator.process_decision(HitlDecisionPayload.model_validate(p2))
    assert repo.execs[exec_id_2][1] == "failed"


@pytest.mark.asyncio
async def test_abandoned_running_execution_recovery_respects_active_leases() -> None:
    transport = _RedisFake()
    job_proc, coordinator, _, mcp_calls, _ = _build_hitl_harness(transport)
    repo = job_proc._repo_ref  # type: ignore[attr-defined]
    stream_proc = HitlDecisionStreamProcessor(transport=transport, coordinator=coordinator)

    job_id = uuid4()
    thread_id = uuid4()
    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])
    scope = TrustedRequestScope(org_id=ORG_A, user_id=CUST_USER_ID, conversation_id=str(thread_id))

    # Simulate active Process A holding 'running' lease -> must NOT be reclaimed or DLQ'd
    repo.execs[exec_id] = (scope, "running")
    repo.lease_expired[exec_id] = False
    decision_payload = {
        "decision_id": str(uuid4()),
        "decision": "approved",
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "approver_id": str(ADMIN_ID),
        "approval_token": "adm-tok-abandoned",
        "idempotency_key": "hitl-idemp-1",
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
        "mode": "customer",
    }
    assert (
        await stream_proc.process_entry("d-active", {"payload": json.dumps(decision_payload)})
        == "in_progress"
    )
    assert "d-active" not in transport.acked
    assert transport.dlq_entries == []
    assert mcp_calls == []

    # Process A lease expires -> Process B reclaims and completes cleanly
    repo.lease_expired[exec_id] = True
    assert (
        await stream_proc.process_entry("d-active", {"payload": json.dumps(decision_payload)})
        == "resumed"
    )
    assert "d-active" in transport.acked
    assert len(mcp_calls) == 1
    assert repo.execs[exec_id][1] == "completed"


@pytest.mark.asyncio
async def test_crash_after_complete_turn_recovers_terminal_sse_without_rerunning_graph() -> None:
    transport = _RedisFake()
    job_proc, coordinator, _, mcp_calls, resume_count = _build_hitl_harness(transport)
    repo = job_proc._repo_ref  # type: ignore[attr-defined]

    job_id = uuid4()
    thread_id = uuid4()
    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])

    # Crash right when emitting 'done' AFTER complete_turn() persisted PostgreSQL completion
    transport.fail_emit_done_once = True
    decision_id = uuid4()
    payload = HitlDecisionPayload.model_validate(
        {
            "decision_id": str(decision_id),
            "decision": "approved",
            "invoice_id": str(INVOICE_ID),
            "amount": "250.00",
            "org_id": str(ORG_A),
            "approver_id": str(ADMIN_ID),
            "approval_token": "adm-tok-crash",
            "idempotency_key": "hitl-idemp-1",
            "job_id": str(job_id),
            "execution_id": str(exec_id),
            "thread_id": str(thread_id),
            "mode": "customer",
        }
    )
    with pytest.raises(ConnectionError):
        await coordinator.process_decision(payload)

    assert repo.execs[exec_id][1] == "completed"
    assert str(job_id) not in transport.results
    assert f"{HITL_DECISION_DONE_PREFIX}{decision_id}" not in transport.kv
    assert len(mcp_calls) == 1
    assert resume_count["count"] == 1

    # Retry recovers terminal SSE event from persisted completion WITHOUT rerunning graph/refund
    outcome = await coordinator.process_decision(payload)
    assert outcome.status == "resumed"
    assert str(job_id) in transport.results
    assert f"{HITL_DECISION_DONE_PREFIX}{decision_id}" in transport.kv
    assert f"{HITL_EXEC_DONE_PREFIX}{ORG_A}:{exec_id}" in transport.kv
    assert len(mcp_calls) == 1
    done_ev = json.loads(transport.results[str(job_id)])
    assert done_ev["type"] == "done"
    assert done_ev["data"]["reply"]

    # Repeated retry returns duplicate without emitting duplicate terminal result
    hist_len = len(transport.histories[str(job_id)])
    dup_outcome = await coordinator.process_decision(payload)
    assert dup_outcome.status == "duplicate"
    assert len(transport.histories[str(job_id)]) == hist_len


@pytest.mark.asyncio
async def test_lock_heartbeat_renewal_and_lease_loss_safety() -> None:
    transport = _RedisFake()
    job_proc, _, session_orch, mcp_calls, _ = _build_hitl_harness(transport)
    job_proc._lock_renew_interval_seconds = 0.02

    # Ownership check on renew & delete
    assert await transport.set_key_nx("hitl:decision:lock:k1", "owner-A", ttl_seconds=10)
    assert await transport.renew_key_lock("hitl:decision:lock:k1", "owner-A", ttl_seconds=10)
    assert not await transport.renew_key_lock("hitl:decision:lock:k1", "owner-B", ttl_seconds=10)
    assert not await transport.delete_key("hitl:decision:lock:k1", expected_value="owner-B")
    assert await transport.delete_key("hitl:decision:lock:k1", expected_value="owner-A")

    job_id = uuid4()
    thread_id = uuid4()
    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])

    # Long-running resume triggers heartbeat renewals without losing ownership
    orig_aresume = session_orch._graph.aresume  # type: ignore[attr-defined]

    async def _slow_aresume(**kwargs):
        await asyncio.sleep(0.08)
        return await orig_aresume(**kwargs)

    session_orch._graph.aresume = _slow_aresume  # type: ignore[attr-defined]
    coord = HitlDecisionCoordinator(
        transport=transport,
        session_orchestrator=session_orch,
        job_processor=job_proc,
        lock_ttl_seconds=1,
        lock_renew_interval_seconds=0.02,
    )
    decision_id = uuid4()
    payload = HitlDecisionPayload.model_validate(
        {
            "decision_id": str(decision_id),
            "decision": "approved",
            "invoice_id": str(INVOICE_ID),
            "amount": "250.00",
            "org_id": str(ORG_A),
            "approver_id": str(ADMIN_ID),
            "approval_token": "adm-tok-slow",
            "idempotency_key": "hitl-idemp-1",
            "job_id": str(job_id),
            "execution_id": str(exec_id),
            "thread_id": str(thread_id),
            "mode": "customer",
        }
    )
    res = await coord.process_decision(payload)
    assert res.status == "resumed"
    assert f"hitl:decision:lock:{decision_id}" in transport.renewed_keys
    assert str(job_id) in transport.renewed_job_locks
    assert len(mcp_calls) == 1

    # Lease loss during processing aborts cleanly as HitlDecisionInProgressError
    job_id_2 = uuid4()
    thread_id_2 = uuid4()
    await job_proc.process_entry(
        "2-0",
        _job_fields(job_id=job_id_2, thread_id=thread_id_2, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id_2 = UUID(json.loads(transport.histories[str(job_id_2)][-1])["data"]["execution_id"])
    transport.fail_renew_key = True
    payload_2 = HitlDecisionPayload.model_validate(
        {
            "decision_id": str(uuid4()),
            "decision": "approved",
            "invoice_id": str(INVOICE_ID),
            "amount": "250.00",
            "org_id": str(ORG_A),
            "approver_id": str(ADMIN_ID),
            "approval_token": "adm-tok-loss",
            "idempotency_key": "hitl-idemp-1",
            "job_id": str(job_id_2),
            "execution_id": str(exec_id_2),
            "thread_id": str(thread_id_2),
            "mode": "customer",
        }
    )
    with pytest.raises(HitlDecisionInProgressError):
        await coord.process_decision(payload_2)


@pytest.mark.asyncio
async def test_decimal_amount_correlation_validation() -> None:
    transport = _RedisFake()
    job_proc, coordinator, _, _, _ = _build_hitl_harness(transport)
    job_id = uuid4()
    thread_id = uuid4()
    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])

    base = {
        "decision_id": str(uuid4()),
        "decision": "rejected",
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "approver_id": str(ADMIN_ID),
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
        "mode": "customer",
    }

    # Mismatched amount rejected
    with pytest.raises(HitlCorrelationError, match="Amount mismatch"):
        await coordinator.process_decision(
            HitlDecisionPayload.model_validate({**base, "amount": "250.01"})
        )

    # Zero/negative amount rejected by schema
    with pytest.raises(ValueError):
        HitlDecisionPayload.model_validate({**base, "amount": "0.00"})

    # Missing or malformed stored amount rejected
    ctx_key = f"{HITL_JOB_CTX_PREFIX}{job_id}"
    orig_ctx = json.loads(transport.kv[ctx_key])
    transport.kv[ctx_key] = json.dumps({**orig_ctx, "amount": "not-a-decimal"})
    with pytest.raises(HitlCorrelationError, match="Malformed stored amount"):
        await coordinator.process_decision(HitlDecisionPayload.model_validate(base))

    transport.kv[ctx_key] = json.dumps({**orig_ctx, "amount": ""})
    with pytest.raises(HitlCorrelationError, match="Missing stored amount"):
        await coordinator.process_decision(HitlDecisionPayload.model_validate(base))

    # Restore valid stored amount ("250.00") and send equal decimal ("250.0")
    transport.kv[ctx_key] = json.dumps(orig_ctx)
    res = await coordinator.process_decision(
        HitlDecisionPayload.model_validate({**base, "amount": "250.0"})
    )
    assert res.status == "resumed"


def test_unique_redis_consumer_identities_per_process_and_role() -> None:
    c1 = build_process_consumer_id("shared-worker", role="chat")
    c2 = build_process_consumer_id("shared-worker", role="chat")
    h1 = build_process_consumer_id("shared-worker", role="hitl")
    assert c1 != c2
    assert c1 != h1
    assert c1.startswith("shared-worker-chat-")
    assert h1.startswith("shared-worker-hitl-")

    transport = _RedisFake()
    job_proc, coordinator, _, _, _ = _build_hitl_harness(transport)
    stream_proc = HitlDecisionStreamProcessor(transport=transport, coordinator=coordinator)
    assert job_proc.worker_id == job_proc.worker_id
    assert stream_proc.worker_id == stream_proc.worker_id
    assert job_proc.worker_id != stream_proc.worker_id


@pytest.mark.asyncio
async def test_internal_hitl_validate_preserves_paused_state_on_mismatch_and_allows_retry() -> None:
    transport = _RedisFake()
    job_proc, coordinator, session_orch, mcp_calls, resume_count = _build_hitl_harness(transport)
    job_id = uuid4()
    thread_id = uuid4()

    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    hitl_ev = json.loads(transport.histories[str(job_id)][-1])
    exec_id = UUID(hitl_ev["data"]["execution_id"])

    now = int(datetime.now(UTC).timestamp())
    verifier = InternalServiceVerifier(
        internal_service_key=SHARED_SECRET,
        replay_transport=transport,
        clock=lambda: float(now),
    )

    class _StubReqSvc(AuthenticatedRequestService):
        pass

    req_svc = _StubReqSvc(
        identity_resolver=object(),  # type: ignore[arg-type]
        graph=object(),  # type: ignore[arg-type]
        session_orchestrator=session_orch,
    )
    app = create_app(
        request_service=req_svc,
        internal_verifier=verifier,
        hitl_coordinator=coordinator,
    )

    validate_payload = {
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
    }

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            for override in (
                {"invoice_id": str(uuid4())},
                {"execution_id": str(uuid4())},
                {"org_id": str(uuid4())},
                {"amount": "199.00"},
                {"job_id": str(uuid4())},
            ):
                bad_body = json.dumps({**validate_payload, **override}).encode()
                bad_res = await client.post(
                    "/internal/hitl/validate",
                    content=bad_body,
                    headers=_signed_headers(
                        raw_body=bad_body, ts=now, path="/internal/hitl/validate"
                    ),
                )
                assert bad_res.status_code == 409
                assert bad_res.json()["error"]["code"] == "CONFLICT"

            assert resume_count["count"] == 0
            assert not any(
                k.startswith("hitl:decision:") or k.startswith("hitl:exec:done:")
                for k in transport.kv
            )

            ok_body = json.dumps(validate_payload).encode()
            ok_res = await client.post(
                "/internal/hitl/validate",
                content=ok_body,
                headers=_signed_headers(
                    raw_body=ok_body, ts=now, path="/internal/hitl/validate"
                ),
            )
            assert ok_res.status_code == 200
            assert ok_res.json() == {"valid": True, "mode": "customer"}
            assert resume_count["count"] == 0
            assert not any(
                k.startswith("hitl:decision:") or k.startswith("hitl:exec:done:")
                for k in transport.kv
            )

            decision_body = json.dumps(
                {
                    "decision_id": str(uuid4()),
                    "decision": "approved",
                    "invoice_id": str(INVOICE_ID),
                    "amount": "250.00",
                    "org_id": str(ORG_A),
                    "approver_id": str(ADMIN_ID),
                    "approval_token": "adm-tok-retry",
                    "idempotency_key": "hitl-idemp-retry",
                    "job_id": str(job_id),
                    "execution_id": str(exec_id),
                    "thread_id": str(thread_id),
                    "mode": "customer",
                }
            ).encode()
            dec_res = await client.post(
                "/internal/hitl/decision",
                content=decision_body,
                headers=_signed_headers(raw_body=decision_body, ts=now),
            )
            assert dec_res.status_code == 200
            assert dec_res.json()["status"] == "resumed"
            assert resume_count["count"] == 1
            assert len(mcp_calls) == 1


@pytest.mark.asyncio
async def test_worker_restart_redelivery_after_resume_is_duplicate_no_second_refund() -> None:
    transport = _RedisFake()
    job_proc, coordinator, _, mcp_calls, resume_count = _build_hitl_harness(transport)
    job_id = uuid4()
    thread_id = uuid4()

    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])

    decision_fields = {
        "decision_id": str(uuid4()),
        "decision": "approved",
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "approver_id": str(ADMIN_ID),
        "approval_token": "adm-tok-restart",
        "idempotency_key": "hitl-idemp-restart",
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
        "mode": "customer",
    }

    worker_1 = HitlDecisionStreamProcessor(transport=transport, coordinator=coordinator)
    res_1 = await worker_1.process_entry("10-0", {"payload": json.dumps(decision_fields)})
    assert res_1 == "resumed"
    assert resume_count["count"] == 1
    assert len(mcp_calls) == 1

    # Simulate worker restart with a new processor instance receiving PEL redelivery
    worker_2 = HitlDecisionStreamProcessor(transport=transport, coordinator=coordinator)
    res_2 = await worker_2.process_entry("10-0", {"payload": json.dumps(decision_fields)})
    assert res_2 == "duplicate"
    assert resume_count["count"] == 1
    assert len(mcp_calls) == 1


@pytest.mark.asyncio
async def test_hitl_expiry_validation_with_controllable_clock() -> None:
    from support_agent_orchestrator.application.hitl_decisions import (
        HitlDecisionValidationError,
    )
    transport = _RedisFake()
    job_proc, _, session_orch, mcp_calls, resume_count = _build_hitl_harness(transport)
    job_id = uuid4()
    thread_id = uuid4()
    await job_proc.process_entry(
        "1-0",
        _job_fields(job_id=job_id, thread_id=thread_id, ctx=_customer_ctx(), mode="customer"),
    )
    exec_id = UUID(json.loads(transport.histories[str(job_id)][-1])["data"]["execution_id"])

    fixed_now = 1_700_000_000.0
    strict_coord = HitlDecisionCoordinator(
        transport=transport,
        session_orchestrator=session_orch,
        clock=lambda: fixed_now,
        require_approval_expiry=True,
    )

    base = {
        "decision_id": str(uuid4()),
        "decision": "approved",
        "invoice_id": str(INVOICE_ID),
        "amount": "250.00",
        "org_id": str(ORG_A),
        "approver_id": str(ADMIN_ID),
        "approval_token": "adm-tok-no-ts",
        "idempotency_key": "hitl-idemp-exp",
        "job_id": str(job_id),
        "execution_id": str(exec_id),
        "thread_id": str(thread_id),
        "mode": "customer",
    }

    # Missing expiry when required -> fail closed before resume
    with pytest.raises(HitlDecisionValidationError, match="expiry is required"):
        await strict_coord.process_decision(HitlDecisionPayload.model_validate(base))

    # Expired explicit expires_at -> fail closed
    with pytest.raises(HitlDecisionValidationError, match="expired"):
        await strict_coord.process_decision(
            HitlDecisionPayload.model_validate(
                {**base, "decision_id": str(uuid4()), "expires_at": int(fixed_now) - 1}
            )
        )

    # Expired timestamped approval_token -> fail closed
    with pytest.raises(HitlDecisionValidationError, match="expired"):
        await strict_coord.process_decision(
            HitlDecisionPayload.model_validate(
                {
                    **base,
                    "decision_id": str(uuid4()),
                    "approval_token": f"{int(fixed_now)}.{ADMIN_ID}.deadbeef",
                }
            )
        )
    assert resume_count["count"] == 0
    assert len(mcp_calls) == 0

    # Valid future expires_at -> resumes once
    res = await strict_coord.process_decision(
        HitlDecisionPayload.model_validate(
            {**base, "decision_id": str(uuid4()), "expires_at": int(fixed_now) + 300}
        )
    )
    assert res.status == "resumed"
    assert resume_count["count"] == 1
    assert len(mcp_calls) == 1
