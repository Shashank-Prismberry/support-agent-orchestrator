"""Integration tests for the FastAPI HTTP transport layer."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from decimal import Decimal
from uuid import UUID, uuid4

import httpx
from langgraph.checkpoint.memory import InMemorySaver

from support_agent_orchestrator.api.app import create_app
from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.ingress import AuthenticatedRequestService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import SessionOrchestrationService
from support_agent_orchestrator.application.specialist_executor import SpecialistTaskDispatcher
from support_agent_orchestrator.application.specialists import build_specialist_nodes
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.memory import PersistedSessionMessage
from support_agent_orchestrator.domain.planning import PlanProposal
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.backend_client import (
    HttpIdentityResolver,
    HttpRefundApprovalClient,
)
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.mcp import MCPToolClient
from support_agent_orchestrator.ports.memory import (
    ExecutionRecoveryResult,
    ExecutionTransitionError,
    SessionMemoryRepository,
)
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.routing import SupervisorRouter

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
ORG_B = UUID("22222222-2222-2222-2222-222222222222")
ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
BOB_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")
CHARLIE_ID = UUID("ccccccc1-1111-1111-1111-111111111111")
EVE_ID = UUID("eeeeeee1-1111-1111-1111-111111111111")
DAVE_ID = UUID("ddddddd2-2222-2222-2222-222222222222")
INVOICE_ID = UUID("769a2504-7c6c-5950-88f9-6382cfeafd12")


class _InMemorySessionRepo(SessionMemoryRepository):
    def __init__(self) -> None:
        self.executions: dict[tuple[UUID, UUID, str, UUID], str] = {}
        self.responses: dict[UUID, str] = {}
        self.messages: list[tuple[TrustedRequestScope, UUID, str]] = []

    async def load_recent_messages(self, scope, *, limit=20, exclude_message_id=None):
        return ()

    async def load_messages_with_metadata(self, scope, *, limit=20, exclude_message_id=None):
        return tuple(
            PersistedSessionMessage(
                message_id=mid,
                role="human",
                content=txt,
                message_order=idx + 1,
                created_at=datetime.now(UTC),
            )
            for idx, (s, mid, txt) in enumerate(self.messages)
            if s == scope and mid != exclude_message_id
        )[-limit:]

    async def search_conversation_messages(
        self, scope, *, terms, limit=20, before_message_order=None
    ):
        return ()

    async def complete_turn(self, *, execution_id, scope, content, lease_owner=None):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        self.executions[key] = "completed"
        self.responses[execution_id] = content

    async def mark_running(self, *, execution_id, scope, lease_owner=None, lease_ttl_seconds=150.0):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        self.executions[key] = "running"
        return "exec:owner-1"

    async def mark_failed(self, *, execution_id, scope, lease_owner=None):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        self.executions[key] = "failed"

    async def mark_cancelled(self, *, execution_id, scope, lease_owner=None):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        self.executions[key] = "cancelled"

    async def renew_lease(self, *, execution_id, scope, lease_owner, lease_ttl_seconds=150.0):
        return None

    async def recover_abandoned_execution(
        self, *, execution_id, scope, has_checkpoint, lease_ttl_seconds=150.0
    ):
        return ExecutionRecoveryResult(outcome="marked_failed", execution_id=execution_id)

    async def mark_waiting_for_approval(self, *, execution_id, scope, lease_owner=None):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        self.executions[key] = "waiting_for_approval"

    async def claim_waiting_for_approval(self, *, execution_id, scope, lease_ttl_seconds=150.0):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        if self.executions.get(key) != "waiting_for_approval":
            raise ExecutionTransitionError("Not waiting for approval")
        self.executions[key] = "running"
        return "approval:owner-2"

    async def resolve_waiting_execution_scope(self, *, execution_id, org_id, conversation_id):
        for (k_org, k_user, k_conv, k_eid), status in self.executions.items():
            if (
                k_eid == execution_id
                and k_org == org_id
                and k_conv == conversation_id
                and status == "waiting_for_approval"
            ):
                return TrustedRequestScope(org_id=k_org, user_id=k_user, conversation_id=k_conv)
        return None

    async def get_assistant_response(self, *, execution_id, scope):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        if key not in self.executions:
            return None
        return self.responses.get(execution_id)

    async def get_execution_status(self, *, execution_id, scope):
        key = (scope.org_id, scope.user_id, scope.conversation_id, execution_id)
        return self.executions.get(key)


class _InMemoryAcceptor:
    def __init__(self, repo: _InMemorySessionRepo) -> None:
        self._repo = repo
        self._idem: dict[tuple[UUID, UUID, str, str], tuple[UUID, UUID]] = {}

    async def accept(self, candidate: AcceptanceCandidate) -> AtomicAcceptanceRecord:
        req = candidate.request
        key = (req.scope.org_id, req.scope.user_id, req.scope.conversation_id, req.request_id)
        if key in self._idem:
            eid, mid = self._idem[key]
            return AtomicAcceptanceRecord(
                outcome="duplicate",
                execution_id=eid,
                message_id=mid,
                stored_fingerprint_version=1,
            )
        eid, mid = uuid4(), uuid4()
        self._idem[key] = (eid, mid)
        self._repo.messages.append((req.scope, mid, req.message))
        self._repo.executions[
            (req.scope.org_id, req.scope.user_id, req.scope.conversation_id, eid)
        ] = "accepted"
        return AtomicAcceptanceRecord(outcome="accepted", execution_id=eid, message_id=mid)


def _build_test_app(*, ready: bool = True, fail_approve_refund: list[bool] | None = None):
    mcp_calls: list[tuple[str, dict[str, object]]] = []
    approve_calls: list[str] = []

    class _MCP(MCPToolClient):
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
            mcp_calls.append((name, dict(arguments)))

            class _Res:
                success = True
                is_error = False
                error = None
                data = {"invoice_id": str(INVOICE_ID), "amount": "250.00", "status": "refunded"}

            return _Res()

    class _Analyzer(RequestAnalyzer):
        async def analyze(self, request: RequestAnalysisInput) -> RequestAnalysis:
            if "refund" in request.current_request.lower():
                return RequestAnalysis(
                    mode="quick", intent="billing", requested_outcomes=("refund",)
                )
            return RequestAnalysis(
                mode="conversational", intent="general_support", requested_outcomes=("greet",)
            )

    class _Router(SupervisorRouter):
        async def route(self, messages) -> str:
            return "billing"

    class _Planner(Planner):
        async def plan(self, request: PlanningInput) -> PlanProposal:
            return PlanProposal(disposition="clarification_required", clarification_question="?")

    class _Gen(AgentResponseGenerator):
        async def generate(self, request: GenerationRequest) -> object:
            if any("refund" in m.content.lower() for m in request.messages):
                return {
                    "tool_name": "issue_refund",
                    "arguments": {
                        "invoice_id": str(INVOICE_ID),
                        "amount": "250.00",
                        "reason": "Damaged",
                        "idempotency_key": "idem-api-1234",
                    },
                }
            return "Hello from orchestrator!"

    def _backend_handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        if request.url.path == "/api/v1/auth/me":
            if auth == "Bearer alice-jwt":
                return httpx.Response(
                    200,
                    json={
                        "id": str(ALICE_ID),
                        "user_id": str(ALICE_ID),
                        "email": "alice@orga.com",
                        "full_name": "Alice Admin",
                        "org_id": str(ORG_A),
                        "customer_id": None,
                        "role": "Org_Admin",
                        "permissions": ["*"],
                        "authorized_kb_tiers": ["public"],
                    },
                )
            if auth == "Bearer bob-jwt":
                return httpx.Response(
                    200,
                    json={
                        "id": str(BOB_ID),
                        "user_id": str(BOB_ID),
                        "email": "bob@orga.com",
                        "full_name": "Bob Manager",
                        "org_id": str(ORG_A),
                        "customer_id": None,
                        "role": "Support_Manager",
                        "permissions": ["tickets.read", "refund.issue"],
                        "authorized_kb_tiers": ["public", "internal_staff"],
                    },
                )
            if auth == "Bearer charlie-jwt":
                return httpx.Response(
                    200,
                    json={
                        "id": str(CHARLIE_ID),
                        "user_id": str(CHARLIE_ID),
                        "email": "charlie@orga.com",
                        "full_name": "Charlie Agent",
                        "org_id": str(ORG_A),
                        "customer_id": None,
                        "role": "Support_Agent",
                        "permissions": ["tickets.read"],
                        "authorized_kb_tiers": ["public", "internal_staff"],
                    },
                )
            if auth == "Bearer eve-jwt":
                return httpx.Response(
                    200,
                    json={
                        "id": str(EVE_ID),
                        "user_id": str(EVE_ID),
                        "email": "eve@orga.com",
                        "full_name": "Eve Customer",
                        "org_id": str(ORG_A),
                        "customer_id": str(EVE_ID),
                        "role": "Customer",
                        "permissions": ["tickets.create"],
                        "authorized_kb_tiers": ["public"],
                    },
                )
            if auth == "Bearer dave-jwt":
                return httpx.Response(
                    200,
                    json={
                        "id": str(DAVE_ID),
                        "user_id": str(DAVE_ID),
                        "email": "dave@orgb.com",
                        "full_name": "Dave Admin",
                        "org_id": str(ORG_B),
                        "customer_id": None,
                        "role": "Org_Admin",
                        "permissions": ["*"],
                        "authorized_kb_tiers": ["public"],
                    },
                )
            if auth == "Bearer backend-down":
                return httpx.Response(503, json={"detail": "Down"})
            return httpx.Response(401, json={"detail": "Unauthorized"})
        if request.url.path == f"/api/v1/invoices/{INVOICE_ID}/approve-refund":
            approve_calls.append(auth)
            if fail_approve_refund and fail_approve_refund[0]:
                return httpx.Response(503, json={"detail": "Backend unavailable"})
            if auth in ("Bearer alice-jwt", "Bearer bob-jwt"):
                return httpx.Response(
                    200,
                    json={
                        "invoice_id": str(INVOICE_ID),
                        "amount": str(Decimal("250.00")),
                        "approval_token": "1893456000.aaaaaaa1.hmacsig",
                        "expires_at": 1893456000,
                    },
                )
            return httpx.Response(403, json={"detail": "Forbidden"})
        return httpx.Response(404, json={"detail": "Not found"})

    backend_http = httpx.AsyncClient(
        base_url="http://backend.test/api/v1",
        transport=httpx.MockTransport(_backend_handler),
    )
    gen = _Gen()
    dispatcher = SpecialistTaskDispatcher(triage=gen, knowledge=gen, billing=gen, mcp_client=_MCP())
    saver = InMemorySaver()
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
    repo = _InMemorySessionRepo()
    session_orch = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_InMemoryAcceptor(repo)),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph,
        approval_client=HttpRefundApprovalClient(backend_http),
    )
    req_svc = AuthenticatedRequestService(
        identity_resolver=HttpIdentityResolver(backend_http),
        graph=graph,
        session_orchestrator=session_orch,
    )

    async def _ready() -> bool:
        return ready

    app = create_app(request_service=req_svc, checkpointer=saver, readiness_check=_ready)
    return app, mcp_calls, approve_calls


async def test_api_health_auth_session_idempotency_hitl_and_isolation() -> None:
    app, mcp_calls, _ = _build_test_app(ready=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # Health probes
            live = await client.get("/health/live")
            assert live.status_code == 200
            assert live.json() == {"status": "alive"}
            assert "X-Request-ID" in live.headers

            ready = await client.get("/health/ready")
            assert ready.status_code == 200
            assert ready.json() == {"status": "ready"}

            # Missing / invalid JWT & Backend unavailable
            no_auth = await client.post(
                "/api/v1/sessions/turns",
                json={"conversation_id": "c1", "request_id": "r1", "message": "Hi"},
            )
            assert no_auth.status_code == 401
            assert no_auth.json()["error"]["code"] == "UNAUTHORIZED"

            bad_auth = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer bad-jwt"},
                json={"conversation_id": "c1", "request_id": "r1", "message": "Hi"},
            )
            assert bad_auth.status_code == 401

            down = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer backend-down"},
                json={"conversation_id": "c1", "request_id": "r1", "message": "Hi"},
            )
            assert down.status_code == 503
            assert down.json()["error"]["code"] == "SERVICE_UNAVAILABLE"

            # Conversational turn + idempotent replay
            turn1 = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c1", "request_id": "r1", "message": "Hi"},
            )
            assert turn1.status_code == 200
            assert turn1.json()["outcome"] == "executed"
            assert turn1.json()["response_text"] == "Hello from orchestrator!"
            exec1_id = turn1.json()["execution_id"]

            replay = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c1", "request_id": "r1", "message": "Hi"},
            )
            assert replay.status_code == 200
            assert replay.json()["outcome"] == "replayed"
            assert replay.json()["response_text"] == "Hello from orchestrator!"

            # Cross-tenant status lookup returns 404
            cross_status = await client.get(
                f"/api/v1/executions/{exec1_id}?conversation_id=c1",
                headers={"Authorization": "Bearer dave-jwt"},
            )
            assert cross_status.status_code == 404

            own_status = await client.get(
                f"/api/v1/executions/{exec1_id}?conversation_id=c1",
                headers={"Authorization": "Bearer alice-jwt"},
            )
            assert own_status.status_code == 200
            assert own_status.json()["status"] == "completed"

            # High-value refund interrupts -> waiting_for_approval -> approved -> executed
            hitl = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c2", "request_id": "r2", "message": "Refund $250"},
            )
            assert hitl.status_code == 200
            body = hitl.json()
            assert body["outcome"] == "waiting_for_approval"
            assert body["pending_approval"]["amount"] == "250.00"
            assert mcp_calls == []
            hitl_exec_id = body["execution_id"]

            approved = await client.post(
                f"/api/v1/executions/{hitl_exec_id}/refund-decision",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c2", "decision": "approved"},
            )
            assert approved.status_code == 200
            assert approved.json()["outcome"] == "executed"
            assert len(mcp_calls) == 1
            assert mcp_calls[0][1]["approval_token"] == "1893456000.aaaaaaa1.hmacsig"

            # Public recovery endpoint is removed (internal worker operation only)
            rec = await client.post(
                f"/api/v1/executions/{hitl_exec_id}/recover",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c2"},
            )
            assert rec.status_code == 404
            assert rec.json()["error"]["code"] == "NOT_FOUND"


async def test_api_readiness_returns_503_when_db_not_ready() -> None:
    app, _, _ = _build_test_app(ready=False)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            ready = await client.get("/health/ready")
            assert ready.status_code == 503
            assert ready.json()["error"]["code"] == "SERVICE_UNAVAILABLE"


async def test_hitl_cross_user_rbac_and_substitution_protection() -> None:
    app, mcp_calls, approve_calls = _build_test_app(ready=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # Customer initiates high-value refund
            hitl = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer eve-jwt"},
                json={
                    "conversation_id": "c-cust",
                    "request_id": "r-cust",
                    "message": "Refund $250",
                },
            )
            assert hitl.status_code == 200
            exec_id = hitl.json()["execution_id"]
            assert hitl.json()["outcome"] == "waiting_for_approval"

            # Customer cannot approve or reject their own refund
            cust_app = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer eve-jwt"},
                json={"conversation_id": "c-cust", "decision": "approved"},
            )
            assert cust_app.status_code == 403
            assert cust_app.json()["error"]["code"] == "FORBIDDEN"

            cust_rej = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer eve-jwt"},
                json={"conversation_id": "c-cust", "decision": "rejected"},
            )
            assert cust_rej.status_code == 403

            # Support_Agent without refund.issue cannot approve
            agent_app = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer charlie-jwt"},
                json={"conversation_id": "c-cust", "decision": "approved"},
            )
            assert agent_app.status_code == 403

            # Cross-tenant Org_Admin cannot approve or see the execution
            cross_app = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer dave-jwt"},
                json={"conversation_id": "c-cust", "decision": "approved"},
            )
            assert cross_app.status_code == 409
            assert cross_app.json()["error"]["code"] == "CONFLICT"

            # Approver cannot substitute invoice_id or amount in payload (extra="forbid")
            sub = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer alice-jwt"},
                json={
                    "conversation_id": "c-cust",
                    "decision": "approved",
                    "invoice_id": str(uuid4()),
                    "amount": "999.99",
                },
            )
            assert sub.status_code == 422
            assert sub.json()["error"]["code"] == "VALIDATION_ERROR"
            assert approve_calls == []

            # Authorized Org_Admin approves Customer's execution using owner's thread
            approved = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c-cust", "decision": "approved"},
            )
            assert approved.status_code == 200
            assert approved.json()["outcome"] == "executed"
            assert len(mcp_calls) == 1
            assert mcp_calls[0][1]["approval_token"] == "1893456000.aaaaaaa1.hmacsig"

            # Owner's status is now completed
            owner_status = await client.get(
                f"/api/v1/executions/{exec_id}?conversation_id=c-cust",
                headers={"Authorization": "Bearer eve-jwt"},
            )
            assert owner_status.status_code == 200
            assert owner_status.json()["status"] == "completed"

            # Duplicate approval submission is rejected
            dup = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c-cust", "decision": "approved"},
            )
            assert dup.status_code == 409


async def test_hitl_support_manager_rejection_never_executes_refund() -> None:
    app, mcp_calls, approve_calls = _build_test_app(ready=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            hitl = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer eve-jwt"},
                json={"conversation_id": "c-rej", "request_id": "r-rej", "message": "Refund $250"},
            )
            exec_id = hitl.json()["execution_id"]

            rej = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer bob-jwt"},
                json={"conversation_id": "c-rej", "decision": "rejected"},
            )
            assert rej.status_code == 200
            assert rej.json()["outcome"] == "executed"
            assert mcp_calls == []
            assert approve_calls == []


async def test_hitl_backend_failure_releases_claim_and_concurrent_approvals() -> None:
    fail_flag = [True]
    app, mcp_calls, approve_calls = _build_test_app(ready=True, fail_approve_refund=fail_flag)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            hitl = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer eve-jwt"},
                json={
                    "conversation_id": "c-race",
                    "request_id": "r-race",
                    "message": "Refund $250",
                },
            )
            exec_id = hitl.json()["execution_id"]

            # Backend 503 during approve-refund must release waiting_for_approval claim
            failed_app = await client.post(
                f"/api/v1/executions/{exec_id}/refund-decision",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c-race", "decision": "approved"},
            )
            assert failed_app.status_code == 503

            status_after = await client.get(
                f"/api/v1/executions/{exec_id}?conversation_id=c-race",
                headers={"Authorization": "Bearer eve-jwt"},
            )
            assert status_after.status_code == 200
            assert status_after.json()["status"] == "waiting_for_approval"

            # Backend recovers; two approvers race concurrently -> only 1 wins & 1 token minted
            fail_flag[0] = False
            approve_calls.clear()
            r1, r2 = await asyncio.gather(
                client.post(
                    f"/api/v1/executions/{exec_id}/refund-decision",
                    headers={"Authorization": "Bearer alice-jwt"},
                    json={"conversation_id": "c-race", "decision": "approved"},
                ),
                client.post(
                    f"/api/v1/executions/{exec_id}/refund-decision",
                    headers={"Authorization": "Bearer bob-jwt"},
                    json={"conversation_id": "c-race", "decision": "approved"},
                ),
            )
            codes = sorted([r1.status_code, r2.status_code])
            assert codes == [200, 409]
            assert len(approve_calls) == 1
            assert len(mcp_calls) == 1


async def test_contract_error_envelopes_and_request_id_sanitization() -> None:
    app, _, _ = _build_test_app(ready=True)
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            # Malformed JSON
            bad_json = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer alice-jwt", "Content-Type": "application/json"},
                content="{not-json",
            )
            assert bad_json.status_code == 422
            assert bad_json.json()["error"]["code"] == "VALIDATION_ERROR"

            # Missing required field
            missing = await client.post(
                "/api/v1/sessions/turns",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c1"},
            )
            assert missing.status_code == 422
            assert missing.json()["error"]["code"] == "VALIDATION_ERROR"
            assert isinstance(missing.json()["error"]["details"], list)

            # Invalid enum value
            bad_enum = await client.post(
                f"/api/v1/executions/{uuid4()}/refund-decision",
                headers={"Authorization": "Bearer alice-jwt"},
                json={"conversation_id": "c1", "decision": "maybe"},
            )
            assert bad_enum.status_code == 422
            assert bad_enum.json()["error"]["code"] == "VALIDATION_ERROR"

            # Invalid UUID path parameter
            bad_uuid = await client.get(
                "/api/v1/executions/not-a-uuid?conversation_id=c1",
                headers={"Authorization": "Bearer alice-jwt"},
            )
            assert bad_uuid.status_code == 422
            assert bad_uuid.json()["error"]["code"] == "VALIDATION_ERROR"

            # Valid X-Request-ID is preserved
            valid_rid = await client.get("/health/live", headers={"X-Request-ID": "req-abc_1.2"})
            assert valid_rid.headers["X-Request-ID"] == "req-abc_1.2"

            # Malformed / oversized / control / CR-LF / Unicode IDs are replaced with UUIDv4
            for bad_id in ("", "x" * 65, "bad id", "bad/id", "bad\tcontrol"):
                res = await client.get("/health/live", headers={"X-Request-ID": bad_id})
                returned = res.headers["X-Request-ID"]
                assert returned != bad_id
                assert UUID(returned).version == 4

            # Raw ASGI headers with CR/LF, NUL, and non-ASCII bytes are also sanitized
            async def _receive():
                return {"type": "http.request", "body": b"", "more_body": False}

            for raw_bad in (b"bad\r\ninjected", b"bad\x00id", "unicode-\u2603".encode()):
                captured_headers: list[tuple[bytes, bytes]] = []

                async def _send(message, *, sink=captured_headers):
                    if message["type"] == "http.response.start":
                        sink.extend(message.get("headers", []))

                await app(
                    {
                        "type": "http",
                        "asgi": {"version": "3.0"},
                        "http_version": "1.1",
                        "method": "GET",
                        "path": "/health/live",
                        "raw_path": b"/health/live",
                        "query_string": b"",
                        "headers": [(b"x-request-id", raw_bad)],
                        "scheme": "http",
                        "server": ("test", 80),
                    },
                    _receive,
                    _send,
                )
                rid_vals = [v.decode() for k, v in captured_headers if k.lower() == b"x-request-id"]
                assert len(rid_vals) == 1
                assert UUID(rid_vals[0]).version == 4


async def test_api_rbac_and_downstream_error_envelope_without_leakage() -> None:
    """API preserves Contract v3.0 envelopes across 401/403/404/409/422/500/503 without leaks."""
    from support_agent_orchestrator.infrastructure.adapters.backend_client import (
        BackendAuthorizationError,
        BackendNotFoundError,
        BackendUnavailableError,
        BackendValidationError,
    )

    secret_leak = "SENSITIVE_DB_PASSWORD_OR_STACK_TRACE_XYZ"
    app, _, _ = _build_test_app(ready=True)
    orig_svc = app.state if hasattr(app, "state") else None
    assert orig_svc is not None

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://test",
        ) as client:
            real_svc = app.state.request_service
            cases = [
                (BackendAuthorizationError(f"Denied: {secret_leak}"), 403, "FORBIDDEN", True),
                (BackendNotFoundError(f"Missing: {secret_leak}"), 404, "NOT_FOUND", True),
                (BackendValidationError(f"Invalid: {secret_leak}"), 422, "VALIDATION_ERROR", True),
                (BackendUnavailableError(f"Down: {secret_leak}"), 503, "SERVICE_UNAVAILABLE", True),
                (RuntimeError(f"Crash: {secret_leak}"), 500, "INTERNAL_ERROR", False),
            ]
            for exc, expected_status, expected_code, _ in cases:

                async def _raise_turn(_exc=exc, **_kwargs):
                    raise _exc

                real_svc.handle_session_turn = _raise_turn  # type: ignore[method-assign]
                res = await client.post(
                    "/api/v1/sessions/turns",
                    headers={"Authorization": "Bearer alice-jwt"},
                    json={"conversation_id": "c-err", "request_id": "r-err", "message": "Hi"},
                )
                assert res.status_code == expected_status
                body = res.json()
                assert body["error"]["code"] == expected_code
                if expected_status == 500:
                    assert secret_leak not in str(body)
                    assert "Traceback" not in str(body)
