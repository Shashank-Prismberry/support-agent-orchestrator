"""Comprehensive unit tests for Shared Team Contract v4.1 migration."""

from __future__ import annotations

import asyncio
import json
import socket
from contextlib import suppress
from typing import Any, get_type_hints
from uuid import UUID, uuid4

import httpx
import pytest
import uvicorn
from fastmcp import FastMCP
from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.escalation import (
    EscalationHandoffService,
    EscalationIsolationError,
)
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    derive_operation_idempotency_key,
    execution_idempotency_scope,
    get_execution_idempotency_job_id,
)
from support_agent_orchestrator.application.worker import RedisChatJobProcessor, RedisChatWorker
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.checkpointing import TrustedRequestScope, derive_thread_id
from support_agent_orchestrator.domain.context import (
    InvalidTrustedContextPayloadError,
    TrustedUserContext,
)
from support_agent_orchestrator.domain.execution import EvidenceRef, TaskResult
from support_agent_orchestrator.domain.knowledge import KnowledgeAccessScope
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.domain.redis_jobs import (
    CopilotAuthorizationError,
    InvalidRedisJobError,
    RedisChatEvent,
    RedisJobPayload,
)
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.domain.tool_contract import (
    CANONICAL_TOOL_NAMES,
    MUTATING_IDEMPOTENT_TOOL_NAMES,
)
from support_agent_orchestrator.infrastructure.adapters.mcp_client import (
    MCPClientConfig,
    ProductionMCPClient,
)
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import MockMCPClient
from support_agent_orchestrator.infrastructure.adapters.rag_client import (
    HttpKnowledgeRetriever,
    RAGAuthorizationError,
    RAGServiceUnavailableError,
)
from support_agent_orchestrator.infrastructure.adapters.redis_streams import (
    LOCK_RELEASE_LUA,
    LOCK_RENEW_LUA,
    RedisStreamsAdapter,
)
from support_agent_orchestrator.ports.agents import GenerationRequest
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.redis import RedisStreamTransport

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
AGENT_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
CUSTOMER_ID = UUID("ccccccc1-1111-1111-1111-111111111111")


def _agent_context(*, user_id: UUID = AGENT_ID) -> TrustedUserContext:
    return TrustedUserContext(
        id=user_id,
        email="agent@orga.com",
        full_name="Support Agent",
        org_id=ORG_A,
        customer_id=None,
        role="Support_Agent",
        permissions=(
            "ticket.read:org",
            "ticket.write:org",
            "ticket.status:update",
            "ticket.note:read",
            "ticket.note:write",
            "refund.issue",
        ),
        authorized_kb_tiers=("public", "internal_staff"),
    )


def _customer_context(*, user_id: UUID = CUSTOMER_ID) -> TrustedUserContext:
    return TrustedUserContext(
        id=user_id,
        email="cust@orga.com",
        full_name="Charlie Customer",
        org_id=ORG_A,
        customer_id=CUSTOMER_ID,
        role="Customer",
        permissions=("ticket.read:own", "ticket.write:own"),
        authorized_kb_tiers=("public",),
    )


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeRedisTransport(RedisStreamTransport):
    """In-memory fake RedisStreamTransport modeling locks, streams, PEL, DLQ, and atomic events."""

    def __init__(self) -> None:
        self.groups_created: list[tuple[str, str]] = []
        self.locks: dict[str, str] = {}
        self.results: dict[str, str] = {}
        self.histories: dict[str, list[str]] = {}
        self.published: list[tuple[str, str]] = []
        self.acked: list[str] = []
        self.dlq_entries: list[tuple[str, dict[str, str]]] = []
        self.delivery_counts: dict[str, int] = {}
        self.autoclaim_entries: list[tuple[str, dict[str, Any]]] = []
        self.read_entries: list[tuple[str, dict[str, Any]]] = []
        self.fail_renew_once = False
        self.fail_emit = False
        self.kv: dict[str, str] = {}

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
        items = list(self.read_entries[:count])
        self.read_entries = self.read_entries[count:]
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
        items = list(self.autoclaim_entries[:count])
        self.autoclaim_entries = self.autoclaim_entries[count:]
        return items

    async def get_delivery_count(self, stream_key: str, group_name: str, entry_id: str) -> int:
        return self.delivery_counts.get(entry_id, 1)

    async def ack_message(self, stream_key: str, group_name: str, entry_id: str) -> None:
        self.acked.append(entry_id)

    async def add_to_dlq(self, dlq_stream_key: str, fields: dict[str, str]) -> str:
        self.dlq_entries.append((dlq_stream_key, fields))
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
        if self.fail_renew_once:
            self.fail_renew_once = False
            return False
        return self.locks.get(job_id) == worker_id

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
        if self.fail_emit:
            raise RuntimeError("Simulated Redis pipeline failure")
        payload = event.to_json()
        self.histories.setdefault(job_id, []).append(payload)
        self.published.append((f"chat:events:{job_id}", payload))
        if event.is_terminal:
            self.results[job_id] = payload

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        if key in self.kv:
            return False
        self.kv[key] = value
        return True

    async def renew_key_lock(self, key: str, owner_token: str, *, ttl_seconds: int) -> bool:
        return self.kv.get(key) == owner_token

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


# ---------------------------------------------------------------------------
# 1. Settings & Config Validation
# ---------------------------------------------------------------------------


def test_settings_defaults_and_fail_closed_worker_validation() -> None:
    settings = Settings(
        _env_file=None,
        mcp_base_url="http://localhost:8002",
        mcp_internal_service_key="svc-key-123",
        redis_url="redis://localhost:6379/0",
        database_url="postgresql+asyncpg://u:p@localhost:5433/orchestrator_test_db",
    )
    assert settings.mcp_transport == "streamable_http"
    assert settings.mcp_base_url == "http://localhost:8002/mcp"
    settings.validate_production_worker_settings()

    with pytest.raises(ValueError, match="REDIS_LOCK_RENEW_INTERVAL_SECONDS"):
        Settings(
            _env_file=None,
            database_url="postgresql+asyncpg://u:p@localhost:5434/orchestrator_test_db",
            redis_job_lock_ttl_seconds=60,
            redis_lock_renew_interval_seconds=60,
        )

    incomplete = Settings(
        _env_file=None,
        database_url="postgresql+asyncpg://u:p@localhost:5434/orchestrator_test_db",
    )
    with pytest.raises(ValueError, match="must be configured"):
        incomplete.validate_production_worker_settings()


def test_mcp_client_config_enforces_service_key_for_streamable_http() -> None:
    with pytest.raises(ValueError, match="MCP_INTERNAL_SERVICE_KEY"):
        MCPClientConfig(
            transport="streamable_http",
            base_url="http://127.0.0.1:8002/mcp",
            internal_service_key="",
        )
    with pytest.raises(ValueError, match="MCP_BASE_URL"):
        MCPClientConfig(
            transport="streamable_http",
            base_url="ftp://invalid",
            internal_service_key="secret",
        )


# ---------------------------------------------------------------------------
# 2. TrustedUserContext v4.1 Validation & Spoofing Protection
# ---------------------------------------------------------------------------


def test_v41_job_context_validation_and_jwt_rejection() -> None:
    payload = {
        "user_id": str(AGENT_ID),
        "org_id": str(ORG_A),
        "customer_id": None,
        "role": "Support_Agent",
        "permissions": ["ticket.read:org", "refund.issue"],
        "authorized_kb_tiers": ["public", "internal_staff"],
        "is_active": True,
    }
    ctx = TrustedUserContext.from_v41_job_context(payload)
    assert ctx.id == AGENT_ID
    assert ctx.user_id == AGENT_ID
    assert ctx.has_permission("refund.issue")
    assert not ctx.has_permission("nonexistent.perm")

    # Disabled account rejected
    with pytest.raises(InvalidTrustedContextPayloadError, match="Disabled"):
        TrustedUserContext.from_v41_job_context({**payload, "is_active": False})

    # Raw JWT field rejected
    with pytest.raises(InvalidTrustedContextPayloadError, match="Raw JWT"):
        TrustedUserContext.from_v41_job_context({**payload, "access_token": "eyJhbGc.aaa.bbb"})

    # Invalid tier rejected
    with pytest.raises(InvalidTrustedContextPayloadError):
        TrustedUserContext.from_v41_job_context({**payload, "authorized_kb_tiers": ["top_secret"]})


# ---------------------------------------------------------------------------
# 3. Real StreamableHttpTransport Integration Against Local FastMCP ASGI App
# ---------------------------------------------------------------------------


async def test_real_streamable_http_transport_headers_discovery_and_concurrency() -> None:
    """Exercise ProductionMCPClient over real HTTP /mcp with StreamableHttpTransport."""
    captured_headers: list[dict[str, str]] = []
    server_app = FastMCP("v41-test-mcp")

    # Register all 8 canonical tools plus a probe tool that must be filtered out
    @server_app.tool()
    async def get_ticket_details(ticket_id: str) -> dict[str, Any]:
        return {"success": True, "data": {"ticket_id": ticket_id, "status": "open"}, "error": None}

    @server_app.tool()
    async def search_tickets(query: str | None = None) -> dict[str, Any]:
        return {"success": True, "data": {"tickets": []}, "error": None}

    @server_app.tool()
    async def get_assigned_tickets(unassigned_only: bool = False) -> dict[str, Any]:
        return {"success": True, "data": [], "error": None}

    @server_app.tool()
    async def get_ticket_summary(days: int | None = None) -> dict[str, Any]:
        return {"success": True, "data": {"total_tickets": 0}, "error": None}

    @server_app.tool()
    async def count_tickets(status: str | None = None) -> dict[str, Any]:
        return {"success": True, "data": {"total_count": 0, "partial": False}, "error": None}

    @server_app.tool()
    async def create_ticket(
        title: str | None = None,
        description: str = "",
        customer_id: str | None = None,
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        return {"success": True, "data": {"id": "TCK-HTTP-1"}, "error": None}

    @server_app.tool()
    async def update_ticket_status(ticket_id: str, status: str) -> dict[str, Any]:
        return {
            "success": True,
            "data": {"ticket_id": ticket_id, "new_status": status},
            "error": None,
        }

    @server_app.tool()
    async def get_ticket_messages(ticket_id: str) -> dict[str, Any]:
        return {"success": True, "data": [], "error": None}

    @server_app.tool()
    async def get_internal_notes(ticket_id: str) -> dict[str, Any]:
        return {"success": True, "data": [], "error": None}

    @server_app.tool()
    async def add_internal_note(ticket_id: str, note: str) -> dict[str, Any]:
        return {"success": True, "data": {"note_id": "N-1"}, "error": None}

    @server_app.tool()
    async def add_ticket_message(
        ticket_id: str, body: str, sender_type: str | None = None
    ) -> dict[str, Any]:
        return {"success": True, "data": {"id": "M-1"}, "error": None}

    @server_app.tool()
    async def list_invoices(status: str | None = None) -> dict[str, Any]:
        return {"success": True, "data": [], "error": None}

    @server_app.tool()
    async def get_invoice_details(invoice_id: str) -> dict[str, Any]:
        return {"success": True, "data": {"id": invoice_id}, "error": None}

    @server_app.tool()
    async def issue_refund(
        invoice_id: str, amount: str, reason: str, idempotency_key: str
    ) -> dict[str, Any]:
        return {
            "success": True,
            "data": {"invoice_id": invoice_id, "amount": amount},
            "error": None,
        }

    @server_app.tool()
    async def search_customers(query: str | None = None) -> dict[str, Any]:
        return {"success": True, "data": [], "error": None}

    @server_app.tool()
    async def get_customer_profile(customer_id: str | None = None) -> dict[str, Any]:
        return {"success": True, "data": {"id": customer_id or "CUST-1"}, "error": None}

    @server_app.tool()
    async def check_health() -> dict[str, Any]:
        return {"status": "ok"}

    inner_asgi = server_app.http_app(transport="streamable-http", path="/mcp")

    async def recording_asgi(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "http":
            headers = {
                k.decode("latin-1").lower(): v.decode("latin-1")
                for k, v in scope.get("headers", [])
            }
            captured_headers.append(headers)
        await inner_asgi(scope, receive, send)

    port = _free_port()
    uvi_config = uvicorn.Config(recording_asgi, host="127.0.0.1", port=port, log_level="warning")
    uvi_server = uvicorn.Server(uvi_config)
    serve_task = asyncio.create_task(uvi_server.serve())

    try:
        for _ in range(100):
            if uvi_server.started:
                break
            await asyncio.sleep(0.05)
        assert uvi_server.started

        cfg = MCPClientConfig(
            transport="streamable_http",
            base_url=f"http://127.0.0.1:{port}/mcp",
            internal_service_key="secret-svc-key-v41",
            timeout_seconds=10.0,
        )
        async with ProductionMCPClient(cfg) as client:
            tools = await client.discover_tools()
            assert {t.name for t in tools} == set(CANONICAL_TOOL_NAMES)
            assert "check_health" not in {t.name for t in tools}

            # Concurrent connect/close refcounting must leave session open while inner task uses it
            await client.connect()
            res_a, res_b = await asyncio.gather(
                client.call_tool(
                    "get_ticket_details",
                    {"ticket_id": "TCK-HTTP-A"},
                    user_context=_agent_context(user_id=AGENT_ID),
                    idempotency_key="job-1:op-a",
                ),
                client.call_tool(
                    "get_ticket_details",
                    {"ticket_id": "TCK-HTTP-B"},
                    user_context=_customer_context(user_id=CUSTOMER_ID),
                    idempotency_key="job-1:op-b",
                ),
            )
            await client.close()

            assert res_a.success is True
            assert res_b.success is True

        tool_calls_headers = [h for h in captured_headers if "x-user-context" in h]
        assert len(tool_calls_headers) == 2
        seen_users = {json.loads(h["x-user-context"])["user_id"] for h in tool_calls_headers}
        assert seen_users == {str(AGENT_ID), str(CUSTOMER_ID)}
        for hdr in tool_calls_headers:
            assert hdr["x-internal-service-key"] == "secret-svc-key-v41"
            assert hdr["idempotency-key"] in {"job-1:op-a", "job-1:op-b"}
            assert "authorization" not in hdr
    finally:
        uvi_server.should_exit = True
        with suppress(asyncio.CancelledError):
            await asyncio.wait_for(serve_task, timeout=5.0)


# ---------------------------------------------------------------------------
# 4. Operation-Level Idempotency & Replay Deduplication
# ---------------------------------------------------------------------------


async def test_operation_level_idempotency_and_mock_replay_deduplication() -> None:
    # Outside execution scope, no random key is generated
    assert (
        derive_operation_idempotency_key(
            job_id=get_execution_idempotency_job_id(),
            operation_id="task-1:create_ticket",
        )
        is None
    )

    with execution_idempotency_scope("job-abc-123"):
        k1 = derive_operation_idempotency_key(
            job_id=get_execution_idempotency_job_id(),
            operation_id="task-1:create_ticket",
        )
        k1_retry = derive_operation_idempotency_key(
            job_id=get_execution_idempotency_job_id(),
            operation_id="task-1:create_ticket",
        )
        k2 = derive_operation_idempotency_key(
            job_id=get_execution_idempotency_job_id(),
            operation_id="task-2:create_ticket",
        )
        assert k1 == "job-abc-123:task-1:create_ticket"
        assert k1 == k1_retry
        assert k1 != k2

    # MockMCPClient deduplicates mutating operations using meta["idempotency_key"]
    mock_mcp = MockMCPClient()
    async with ProductionMCPClient(client=mock_mcp) as mcp_client:
        for tool_name in MUTATING_IDEMPOTENT_TOOL_NAMES:
            assert tool_name in CANONICAL_TOOL_NAMES

        ctx = _agent_context()
        first = await mcp_client.call_tool(
            "add_ticket_message",
            {"ticket_id": "TCK-1001", "body": "Hello", "sender_type": "ai_agent"},
            user_context=ctx,
            idempotency_key="job-1:msg:0",
        )
        replay = await mcp_client.call_tool(
            "add_ticket_message",
            {"ticket_id": "TCK-1001", "body": "Hello", "sender_type": "ai_agent"},
            user_context=ctx,
            idempotency_key="job-1:msg:0",
        )
        assert first.success is True
        assert replay.data == first.data

    # Also verify dispatcher rejects explicit invalid internal fields cleanly
    class _DirectGen:
        async def generate(self, request: GenerationRequest) -> str:
            return "{}"

    dispatcher = SpecialistTaskDispatcher(triage=_DirectGen(), mcp_client=mock_mcp)
    req = SpecialistTaskRequest(
        task_id="t-1",
        specialist="triage",
        objective="Get ticket",
        expected_outputs=("Ticket",),
        user_context=ctx,
    )
    bad_res = await dispatcher.execute_tool_decision(
        req, "get_ticket_details", {"ticket_id": "TCK-1", "org_id": "spoofed"}
    )
    assert bad_res.status == "failed"
    assert bad_res.safe_error_code == "VALIDATION_ERROR"


# ---------------------------------------------------------------------------
# 5. Redis Streams Adapter, Worker Leases, DLQ, Atomic Events, and HITL
# ---------------------------------------------------------------------------


def test_redis_job_payload_rejects_raw_jwt_and_checks_permissions() -> None:
    valid_payload = {
        "job_id": str(uuid4()),
        "thread_id": str(uuid4()),
        "ticket_id": None,
        "message": "Where is my invoice?",
        "created_at": "2026-12-10T10:00:00Z",
        "context": {
            "user_id": str(CUSTOMER_ID),
            "org_id": str(ORG_A),
            "customer_id": str(CUSTOMER_ID),
            "role": "Customer",
            "permissions": ["ticket.read:own"],
            "authorized_kb_tiers": ["public"],
        },
    }
    parsed = RedisJobPayload.from_stream_fields({"payload": json.dumps(valid_payload)})
    assert parsed.resolve_conversation_channel() == "customer"

    # Copilot permission denied even if customer sends mode="copilot"
    copilot_attempt = RedisJobPayload.from_stream_fields(
        {"payload": json.dumps({**valid_payload, "mode": "copilot"})}
    )
    with pytest.raises(CopilotAuthorizationError):
        copilot_attempt.resolve_conversation_channel()

    # Raw JWT embedded in stream job payload rejected fail-closed
    with pytest.raises(InvalidRedisJobError, match="Raw JWT"):
        RedisJobPayload.from_stream_fields(
            {"payload": json.dumps({**valid_payload, "jwt": "eyJhbGc.xxx.yyy"})}
        )


async def test_redis_streams_adapter_lua_scripts_and_atomic_pipeline() -> None:
    calls: list[tuple[Any, ...]] = []

    class _FakePipe:
        def __init__(self) -> None:
            self.ops: list[tuple[Any, ...]] = []

        async def __aenter__(self) -> _FakePipe:
            return self

        async def __aexit__(self, *args: object) -> None:
            pass

        def rpush(self, key: str, val: str) -> None:
            self.ops.append(("rpush", key, val))

        def expire(self, key: str, ttl: int) -> None:
            self.ops.append(("expire", key, ttl))

        def set(self, key: str, val: str, *, ex: int) -> None:
            self.ops.append(("set", key, val, ex))

        def publish(self, chan: str, val: str) -> None:
            self.ops.append(("publish", chan, val))

        async def execute(self) -> list[Any]:
            calls.extend(self.ops)
            return [True] * len(self.ops)

    class _FakeAsyncRedis:
        def pipeline(self, *, transaction: bool = True) -> _FakePipe:
            assert transaction is True
            return _FakePipe()

        async def set(self, key: str, value: str, *, nx: bool, ex: int) -> bool:
            calls.append(("set_lock", key, value, nx, ex))
            return True

        async def eval(self, script: str, numkeys: int, *args: Any) -> int:
            calls.append(("eval", script, numkeys, *args))
            return 1

    adapter = RedisStreamsAdapter(_FakeAsyncRedis())  # type: ignore[arg-type]
    assert await adapter.acquire_job_lock("j1", "w1", 120) is True
    assert await adapter.renew_job_lock("j1", "w1", 120) is True
    assert await adapter.release_job_lock("j1", "w1") is True

    # Non-terminal event must NOT write job:result:{job_id}
    await adapter.emit_atomic_event(
        "j1", RedisChatEvent(seq=1, type="token", data={"text": "hi"}), ttl_seconds=3600
    )
    assert not any(c[0] == "set" and c[1] == "job:result:j1" for c in calls)

    # Terminal done event writes chat:history + expire + job:result + publish in one tx
    await adapter.emit_atomic_event(
        "j1", RedisChatEvent(seq=2, type="done", data={"reply": "hi"}), ttl_seconds=3600
    )
    assert ("eval", LOCK_RENEW_LUA, 1, "job:lock:j1", "w1", "120") in calls
    assert ("eval", LOCK_RELEASE_LUA, 1, "job:lock:j1", "w1") in calls
    assert any(c[0] == "set" and c[1] == "job:result:j1" and c[3] == 3600 for c in calls)
    assert any(c[0] == "publish" and c[1] == "chat:events:j1" for c in calls)


async def test_worker_lifecycle_duplicate_dlq_lock_loss_and_hitl() -> None:
    transport = _FakeRedisTransport()
    job_id = str(uuid4())
    thread_id = str(uuid4())
    raw_job = {
        "job_id": job_id,
        "thread_id": thread_id,
        "ticket_id": None,
        "message": "Check invoice INV-1",
        "created_at": "2026-12-10T10:00:00Z",
        "context": {
            "user_id": str(AGENT_ID),
            "org_id": str(ORG_A),
            "customer_id": None,
            "role": "Support_Agent",
            "permissions": ["ticket.read:org", "refund.issue"],
            "authorized_kb_tiers": ["public"],
        },
    }

    class _StubGraph:
        def __init__(self, outcome: str = "ready", delay: float = 0.0) -> None:
            self._outcome = outcome
            self._delay = delay

        async def ainvoke(self, graph_input: Any) -> WorkflowResult:
            if self._delay:
                await asyncio.sleep(self._delay)
            state_user = {
                "id": str(graph_input.user_context.id),
                "email": graph_input.user_context.email,
                "full_name": graph_input.user_context.full_name,
                "org_id": str(graph_input.user_context.org_id),
                "customer_id": (
                    str(graph_input.user_context.customer_id)
                    if graph_input.user_context.customer_id
                    else None
                ),
                "role": graph_input.user_context.role,
                "permissions": list(graph_input.user_context.permissions),
                "authorized_kb_tiers": list(graph_input.user_context.authorized_kb_tiers),
            }
            if self._outcome == "waiting_for_approval":
                return WorkflowResult(
                    state={
                        "messages": [AIMessage(content="Approval required")],
                        "user_context": state_user,
                        "active_agent": "billing",
                        "approval_status": "pending",
                    },
                    disposition="waiting_for_approval",
                    interrupt_payload={
                        "invoice_id": "INV-99",
                        "amount": "250.00",
                        "reason": "Outage",
                        "idempotency_key": f"{job_id}:refund",
                    },
                )
            return WorkflowResult(
                state={
                    "messages": [AIMessage(content="Invoice INV-1 is paid.")],
                    "user_context": state_user,
                    "active_agent": "billing",
                    "approval_status": "not_required",
                },
                disposition="conversational",
            )

    processor = RedisChatJobProcessor(transport=transport, graph=_StubGraph("ready"))  # type: ignore[arg-type]

    # 1. Normal completion writes sequenced history, job:result, and acks strictly once
    status = await processor.process_entry("1-0", {"payload": json.dumps(raw_job)})
    assert status == "completed"
    assert transport.acked == ["1-0"]
    assert job_id in transport.results
    seqs = [json.loads(ev)["seq"] for ev in transport.histories[job_id]]
    assert seqs == list(range(1, len(seqs) + 1))

    # 2. Duplicate delivery skips execution immediately
    dup_status = await processor.process_entry("1-1", {"payload": json.dumps(raw_job)})
    assert dup_status == "already_completed"
    assert "1-1" in transport.acked

    # 3. Delivery attempts > max sends to DLQ + error + ACK
    dlq_job_id = str(uuid4())
    dlq_job = {**raw_job, "job_id": dlq_job_id}
    transport.delivery_counts["2-0"] = 4
    dlq_status = await processor.process_entry("2-0", {"payload": json.dumps(dlq_job)})
    assert dlq_status == "dlq"
    assert len(transport.dlq_entries) == 1
    assert "2-0" in transport.acked
    assert dlq_job_id in transport.results

    # 4. Lock held by another worker skips without ACK
    locked_job_id = str(uuid4())
    transport.locks[locked_job_id] = "other-worker"
    lock_status = await processor.process_entry(
        "3-0", {"payload": json.dumps({**raw_job, "job_id": locked_job_id})}
    )
    assert lock_status == "locked_by_other"
    assert "3-0" not in transport.acked

    # 5. HITL > $100 emits hitl_required without any raw JWT and ACKs
    hitl_job_id = str(uuid4())
    hitl_processor = RedisChatJobProcessor(
        transport=transport,
        graph=_StubGraph("waiting_for_approval"),  # type: ignore[arg-type]
    )
    hitl_status = await hitl_processor.process_entry(
        "4-0", {"payload": json.dumps({**raw_job, "job_id": hitl_job_id})}
    )
    assert hitl_status == "waiting_for_approval"
    events = [json.loads(e) for e in transport.histories[hitl_job_id]]
    assert events[-1]["type"] == "hitl_required"
    assert events[-1]["data"]["amount"] == "250.00"
    assert "auth_token" not in json.dumps(events)
    assert "4-0" in transport.acked

    # 6. Heartbeat lease loss cancels execution and leaves PEL unacked for XAUTOCLAIM
    lease_job_id = str(uuid4())
    transport.fail_renew_once = True
    lease_processor = RedisChatJobProcessor(
        transport=transport,
        graph=_StubGraph("ready", delay=0.2),  # type: ignore[arg-type]
        lock_renew_interval_seconds=0.02,
    )
    lease_status = await lease_processor.process_entry(
        "4b-0", {"payload": json.dumps({**raw_job, "job_id": lease_job_id})}
    )
    assert lease_status == "lease_lost"
    assert "4b-0" not in transport.acked

    # 7. Worker autoclaims + reads
    worker = RedisChatWorker(transport=transport, processor=processor)
    transport.autoclaim_entries.append(("5-0", {"payload": json.dumps(raw_job)}))
    processed_count = await worker.run_once()
    assert processed_count == 1
    assert "5-0" in transport.acked


# ---------------------------------------------------------------------------
# 6. Escalation Transcript Handoff & Copilot Isolation
# ---------------------------------------------------------------------------


async def test_escalation_handoff_and_copilot_isolation() -> None:
    recorded: list[tuple[str, dict[str, Any], str | None]] = []

    class _EscMCPClient:
        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ) -> Any:
            recorded.append((name, dict(arguments or {}), idempotency_key))

            class _Res:
                success = True
                is_error = False
                error = None
                data = {"id": "TCK-ESC-1"}

            return _Res()

    service = EscalationHandoffService(_EscMCPClient())  # type: ignore[arg-type]
    ctx = _agent_context()

    # Copilot channel NEVER escalates to customer ticket
    with pytest.raises(EscalationIsolationError):
        await service.escalate_conversation(
            job_id="job-cop",
            user_context=ctx,
            conversation_channel="copilot",
            title="Private copilot",
            summary_description="Internal thread",
            messages=[HumanMessage(content="Summarize ticket")],
        )
    assert recorded == []

    # Customer channel creates ticket once and copies public turns only (skipping drafts)
    messages = [
        HumanMessage(content="My billing failed."),
        AIMessage(content="Let me check your account."),
        AIMessage(content="PRIVATE COPILOT DRAFT", additional_kwargs={"is_private_copilot": True}),
    ]
    res = await service.escalate_conversation(
        job_id="job-pub-9",
        user_context=ctx,
        conversation_channel="customer",
        title="Billing failure",
        summary_description="Customer unable to pay",
        messages=messages,
    )
    assert res.ticket_id == "TCK-ESC-1"
    assert res.copied_message_count == 2
    assert [r[0] for r in recorded] == ["create_ticket", "add_ticket_message", "add_ticket_message"]
    assert [r[2] for r in recorded] == [
        "job-pub-9:escalation:create_ticket",
        "job-pub-9:escalation:msg:0",
        "job-pub-9:escalation:msg:1",
    ]
    assert recorded[1][1]["body"] == "My billing failed."
    assert recorded[1][1]["sender_type"] == "customer"
    assert recorded[2][1]["sender_type"] == "ai_agent"

    # Copilot checkpoints strictly isolated from customer checkpoints
    scope = TrustedRequestScope(org_id=ORG_A, user_id=AGENT_ID, conversation_id="conv-1")
    assert derive_thread_id(scope, channel="customer") != derive_thread_id(scope, channel="copilot")
    assert set(get_type_hints(AgentState).keys()) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


async def test_worker_handoffs_transcript_on_direct_create_ticket_customer_only() -> None:
    recorded: list[tuple[str, dict[str, Any], str | None]] = []

    class _EscMCPClient:
        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any] | None = None,
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ) -> Any:
            recorded.append((name, dict(arguments or {}), idempotency_key))

            class _Res:
                success = True
                is_error = False
                error = None
                data = {"id": "TCK-DIRECT-1"}

            return _Res()

    class _NoopGraph:
        async def ainvoke(self, graph_input: Any) -> WorkflowResult:
            raise AssertionError("not called in unit test")

    processor = RedisChatJobProcessor(
        transport=_FakeRedisTransport(),
        graph=_NoopGraph(),  # type: ignore[arg-type]
        escalation_service=EscalationHandoffService(_EscMCPClient()),  # type: ignore[arg-type]
    )
    customer_ctx = _customer_context()
    state_user = {
        "id": str(customer_ctx.id),
        "email": customer_ctx.email,
        "full_name": customer_ctx.full_name,
        "org_id": str(customer_ctx.org_id),
        "customer_id": str(customer_ctx.customer_id),
        "role": customer_ctx.role,
        "permissions": list(customer_ctx.permissions),
        "authorized_kb_tiers": list(customer_ctx.authorized_kb_tiers),
    }
    direct_result = WorkflowResult(
        state={
            "messages": [
                HumanMessage(content="My login keeps failing."),
                AIMessage(content="I created ticket TCK-DIRECT-1 for our team."),
                AIMessage(
                    content="INTERNAL COPILOT NOTE",
                    additional_kwargs={"is_private_copilot": True},
                ),
            ],
            "user_context": state_user,
            "active_agent": "triage",
            "approval_status": "not_required",
        },
        disposition="conversational",
        last_task_result=TaskResult(
            task_id="t-create",
            status="succeeded",
            summary="Created ticket",
            evidence=(
                EvidenceRef(
                    source_type="ticket",
                    identifier="TCK-DIRECT-1",
                    summary="MCP create_ticket result for ticket TCK-DIRECT-1.",
                ),
            ),
        ),
    )

    cust_job = RedisJobPayload(
        job_id=uuid4(),
        thread_id=uuid4(),
        message="My login keeps failing.",
        context=customer_ctx,
        created_at="2026-12-10T10:00:00Z",
        mode="customer",
    )
    escalated_id = await processor._maybe_escalate(
        job=cust_job,
        channel="customer",
        workflow_result=direct_result,
    )
    assert escalated_id == "TCK-DIRECT-1"
    assert [r[0] for r in recorded] == ["add_ticket_message", "add_ticket_message"]
    assert recorded[0][1]["ticket_id"] == "TCK-DIRECT-1"
    assert recorded[0][1]["sender_type"] == "customer"
    assert recorded[0][1]["body"] == "My login keeps failing."
    assert recorded[1][1]["sender_type"] == "ai_agent"
    assert recorded[1][1]["body"] == "I created ticket TCK-DIRECT-1 for our team."
    assert recorded[1][2] == f"{cust_job.job_id}:escalation:msg:1"

    recorded.clear()
    copilot_job = RedisJobPayload(
        job_id=uuid4(),
        thread_id=uuid4(),
        message="Summarize this for me",
        context=_agent_context(),
        created_at="2026-12-10T10:00:00Z",
        mode="copilot",
    )
    copilot_escalated = await processor._maybe_escalate(
        job=copilot_job,
        channel="copilot",
        workflow_result=direct_result,
    )
    assert copilot_escalated is None
    assert recorded == []


# ---------------------------------------------------------------------------
# 7. External HTTP RAG Retrieval Boundary
# ---------------------------------------------------------------------------


async def test_rag_http_client_enforces_scope_and_fails_closed() -> None:
    scope = KnowledgeAccessScope(
        org_id=ORG_A,
        authorized_kb_tiers=("public",),
    )

    # Unconfigured / missing token fail closed without fabricating passages
    with pytest.raises(RAGServiceUnavailableError):
        await HttpKnowledgeRetriever(base_url=None, service_token="tok").retrieve(
            "password reset", scope=scope
        )
    with pytest.raises(RAGAuthorizationError):
        await HttpKnowledgeRetriever(base_url="http://localhost:8004", service_token=None).retrieve(
            "password reset", scope=scope
        )

    captured: list[dict[str, str]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(dict(request.headers))
        assert request.url.path == "/v1/kb/retrieve"
        payload_req = json.loads(request.content.decode("utf-8"))
        if payload_req.get("query") == "trigger-404":
            return httpx.Response(404, json={"detail": "Not Found"})
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "document_id": str(uuid4()),
                        "chunk_index": 0,
                        "title": "Public Reset Guide",
                        "content": "Click forgot password.",
                        "access_level": "public",
                        "similarity_score": 0.92,
                    },
                    {
                        "document_id": str(uuid4()),
                        "chunk_index": 1,
                        "title": "Admin Secret Guide",
                        "content": "SHOULD BE FILTERED",
                        "access_level": "admin_only",
                        "similarity_score": 0.99,
                    },
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as http_client:
        retriever = HttpKnowledgeRetriever(
            base_url="http://rag.local",
            service_token="rag-svc-tok",
            http_client=http_client,
        )
        result = await retriever.retrieve("reset password", limit=5, scope=scope)
        assert len(result.results) == 1
        assert result.results[0].title == "Public Reset Guide"
        assert captured[0]["x-org-id"] == str(ORG_A)
        assert captured[0]["x-authorized-tiers"] == "public"
        assert captured[0]["authorization"] == "Bearer rag-svc-tok"

        with pytest.raises(RAGServiceUnavailableError, match="/v1/kb/retrieve"):
            await retriever.retrieve("trigger-404", limit=5, scope=scope)
