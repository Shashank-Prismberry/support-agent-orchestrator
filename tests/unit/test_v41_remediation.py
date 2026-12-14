"""Comprehensive regression tests for Orchestrator v4.1 integration remediation (Tasks A-I)."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import httpx
import pytest
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langgraph.checkpoint.memory import InMemorySaver

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.aggregation import AggregationService
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.escalation import (
    EscalationCustomerScopeError,
    EscalationHandoffService,
    should_escalate_workflow,
)
from support_agent_orchestrator.application.ingress import SessionTurnOrchestrator
from support_agent_orchestrator.application.knowledge import KnowledgeRetrievalService
from support_agent_orchestrator.application.planning import PlanningService
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.application.session_orchestration import (
    RefundApprovalAuthorizationError,
    SessionOrchestrationService,
)
from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
    execution_idempotency_scope,
)
from support_agent_orchestrator.application.specialists import (
    SpecialistNode,
    build_specialist_nodes,
)
from support_agent_orchestrator.application.worker import RedisChatJobProcessor
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.aggregation import (
    AggregatedExecutionOutcome,
    TaskOutcomeSummary,
)
from support_agent_orchestrator.domain.checkpointing import (
    derive_thread_id,
    resolve_scoped_conversation_channel,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import DagExecutionState, EvidenceRef, TaskResult
from support_agent_orchestrator.domain.planning import (
    PlannedTask,
    PlanProposal,
    ValidatedPlan,
    WorkflowResult,
)
from support_agent_orchestrator.domain.redis_jobs import TERMINAL_EVENT_TYPES, RedisChatEvent
from support_agent_orchestrator.domain.request_analysis import RequestAnalysis
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.graph.production import build_production_orchestration_graph
from support_agent_orchestrator.graph.workflow import build_orchestration_graph
from support_agent_orchestrator.infrastructure.adapters.rag_client import HttpKnowledgeRetriever
from support_agent_orchestrator.infrastructure.checkpointing import (
    CheckpointerConfigurationError,
    PostgresCheckpointerManager,
)
from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import RequestAnalysisInput, RequestAnalyzer
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.planning import Planner, PlanningInput
from support_agent_orchestrator.ports.redis import RedisStreamTransport
from support_agent_orchestrator.ports.routing import SupervisorRouter

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
CUSTOMER_USER_ID = UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa")
CUSTOMER_RECORD_ID = UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb")
STAFF_USER_ID = UUID("cccccccc-cccc-cccc-cccc-cccccccccccc")
ADMIN_USER_ID = UUID("dddddddd-dddd-dddd-dddd-dddddddddddd")
INVOICE_ID = UUID("769a2504-7c6c-5950-88f9-6382cfeafd12")


def _customer_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=CUSTOMER_USER_ID,
        email="cust@example.com",
        full_name="Customer One",
        org_id=ORG_A,
        customer_id=CUSTOMER_RECORD_ID,
        role="Customer",
        permissions=("ticket.read:own", "ticket.write:own", "ticket.message:own"),
        authorized_kb_tiers=("public",),
    )


def _staff_context(
    *, permissions: tuple[str, ...] = ("ticket.read:org", "ticket.write:org")
) -> TrustedUserContext:
    return TrustedUserContext(
        id=STAFF_USER_ID,
        email="agent@example.com",
        full_name="Staff Agent",
        org_id=ORG_A,
        customer_id=None,
        role="Support_Agent",
        permissions=permissions,
        authorized_kb_tiers=("public", "internal_staff"),
    )


def _admin_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=ADMIN_USER_ID,
        email="admin@example.com",
        full_name="Org Admin",
        org_id=ORG_A,
        customer_id=None,
        role="Org_Admin",
        permissions=("*",),
        authorized_kb_tiers=("public", "internal_staff", "admin_only"),
    )


class _StubGenerator(AgentResponseGenerator):
    def __init__(self, response: object) -> None:
        self._response = response
        self.requests: list[GenerationRequest] = []

    async def generate(self, request: GenerationRequest) -> object:
        self.requests.append(request)
        if callable(self._response):
            return self._response(request)
        return self._response


class _StaticMCPResult:
    def __init__(
        self,
        data: Any,
        *,
        success: bool = True,
        is_error: bool = False,
        error: dict[str, Any] | None = None,
    ) -> None:
        self.data = data
        self.success = success
        self.is_error = is_error
        self.error = error


class _StubMCPClient:
    def __init__(self, handler: Any) -> None:
        self._handler = handler
        self.calls: list[tuple[str, dict[str, Any], TrustedUserContext, str | None]] = []

    async def discover_tools(self):
        return ()

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> Any:
        args = dict(arguments or {})
        self.calls.append((name, args, user_context, idempotency_key))
        return self._handler(name, args, user_context, idempotency_key)


class _InMemoryRedisTransport(RedisStreamTransport):
    def __init__(self) -> None:
        self.histories: dict[str, list[str]] = {}
        self.results: dict[str, str] = {}
        self.locks: dict[str, str] = {}
        self.acked: list[str] = []
        self.dlq_entries: list[dict[str, str]] = []
        self.delivery_counts: dict[str, int] = {}
        self.kv: dict[str, str] = {}

    async def ensure_consumer_group(self, stream_key: str, group_name: str) -> None:
        return None

    async def autoclaim(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        min_idle_ms: int,
        start_id: str = "0-0",
        count: int = 10,
    ) -> list[tuple[str, dict[str, str]]]:
        return []

    async def read_group(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        count: int = 5,
        block_ms: int = 2000,
    ) -> list[tuple[str, dict[str, str]]]:
        return []

    async def get_delivery_count(self, stream_key: str, group_name: str, entry_id: str) -> int:
        return self.delivery_counts.get(entry_id, 1)

    async def ack_message(self, stream_key: str, group_name: str, entry_id: str) -> None:
        self.acked.append(entry_id)

    async def add_to_dlq(self, dlq_stream_key: str, fields: dict[str, str]) -> str:
        self.dlq_entries.append(dict(fields))
        return "dlq-1"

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
        return self.locks.get(job_id) == worker_id

    async def release_job_lock(self, job_id: str, worker_id: str) -> bool:
        if self.locks.get(job_id) == worker_id:
            del self.locks[job_id]
            return True
        return False

    async def emit_atomic_event(
        self, job_id: str, event: RedisChatEvent, *, ttl_seconds: int
    ) -> None:
        serialized = event.to_json()
        self.histories.setdefault(job_id, []).append(serialized)
        if event.is_terminal:
            self.results[job_id] = serialized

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


def _make_job_fields(
    *,
    job_id: UUID,
    user_context: TrustedUserContext,
    message: str = "Help me please",
    thread_id: UUID | None = None,
    ticket_id: UUID | None = None,
    mode: str | None = None,
) -> dict[str, str]:
    payload: dict[str, Any] = {
        "job_id": str(job_id),
        "thread_id": str(thread_id or uuid4()),
        "ticket_id": str(ticket_id) if ticket_id is not None else None,
        "message": message,
        "created_at": datetime.now(UTC).isoformat(),
        "context": {
            "id": str(user_context.id),
            "org_id": str(user_context.org_id),
            "customer_id": str(user_context.customer_id) if user_context.customer_id else None,
            "role": user_context.role,
            "permissions": list(user_context.permissions),
            "authorized_kb_tiers": list(user_context.authorized_kb_tiers),
            "email": user_context.email,
            "full_name": user_context.full_name,
        },
    }
    if mode is not None:
        payload["mode"] = mode
    return {"payload": json.dumps(payload)}


# ---------------------------------------------------------------------------
# Task A: search_tickets list / dict / empty / malformed normalization
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_a_search_tickets_handles_list_dict_empty_and_malformed() -> None:
    ctx = _staff_context()
    req = SpecialistTaskRequest(
        task_id="t_search_1",
        specialist="triage",
        objective="Find billing tickets",
        expected_outputs=("Matching tickets",),
        user_context=ctx,
    )

    # 1. Real mcp-server list[dict] shape
    list_mcp = _StubMCPClient(
        lambda *_a: _StaticMCPResult(
            [
                {"id": "TCK-LIST-1", "title": "Invoice crash", "status": "open"},
                {"id": "TCK-LIST-2", "subject": "Charge duplicate", "status": "in_progress"},
            ]
        )
    )
    list_disp = SpecialistTaskDispatcher(
        triage=_StubGenerator({"tool_name": "search_tickets", "arguments": {"query": "invoice"}}),
        mcp_client=list_mcp,
    )
    res_list = await list_disp.execute(req)
    assert res_list.status == "succeeded"
    assert [ev.identifier for ev in res_list.evidence] == ["TCK-LIST-1", "TCK-LIST-2"]
    assert "Found 2 matching tickets" in res_list.summary
    assert "TCK-LIST-1" in res_list.summary

    # 2. Dict {"tickets": [...], "total": ...} shape
    dict_mcp = _StubMCPClient(
        lambda *_a: _StaticMCPResult(
            {
                "total": 3,
                "tickets": [{"ticket_id": "TCK-DICT-1", "title": "API timeout", "status": "open"}],
            }
        )
    )
    dict_disp = SpecialistTaskDispatcher(
        triage=_StubGenerator({"tool_name": "search_tickets", "arguments": {"query": "api"}}),
        mcp_client=dict_mcp,
    )
    res_dict = await dict_disp.execute(req)
    assert res_dict.status == "succeeded"
    assert [ev.identifier for ev in res_dict.evidence] == ["TCK-DICT-1"]
    assert "Found 3 matching tickets" in res_dict.summary

    # 3. Empty list & empty dict
    for empty_payload in ([], {"tickets": [], "total": 0}):
        empty_mcp = _StubMCPClient(lambda *_a, p=empty_payload: _StaticMCPResult(p))
        empty_disp = SpecialistTaskDispatcher(
            triage=_StubGenerator({"tool_name": "search_tickets", "arguments": {"query": "none"}}),
            mcp_client=empty_mcp,
        )
        res_empty = await empty_disp.execute(req)
        assert res_empty.status == "succeeded"
        assert res_empty.evidence == ()
        assert res_empty.summary == "No matching tickets were found."

    # 4. Malformed payloads must fail cleanly (never silently turn into empty success)
    for bad_payload in (
        None,
        "bad",
        42,
        ["bad-item"],
        {"other": []},
        {"tickets": "malformed"},
        {"tickets": ["bad"]},
        {"tickets": [], "total": "three"},
    ):
        bad_mcp = _StubMCPClient(lambda *_a, p=bad_payload: _StaticMCPResult(p))
        bad_disp = SpecialistTaskDispatcher(
            triage=_StubGenerator({"tool_name": "search_tickets", "arguments": {"query": "bad"}}),
            mcp_client=bad_mcp,
        )
        res_bad = await bad_disp.execute(req)
        assert res_bad.status == "failed"
        assert res_bad.safe_error_code == "PROVIDER_FAILURE"
        assert res_bad.evidence == ()


# ---------------------------------------------------------------------------
# Task B: Deterministic mutation idempotency in Quick/Context retries
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_b_quick_specialist_mutation_idempotency_is_deterministic_across_retries() -> (
    None
):
    recorded_keys: list[tuple[str, str | None]] = []

    def _handler(
        name: str, _args: dict[str, Any], _ctx: TrustedUserContext, idemp_key: str | None
    ) -> Any:
        recorded_keys.append((name, idemp_key))
        return _StaticMCPResult(
            {"id": "TCK-NEW-1", "status": "open", "invoice_id": str(INVOICE_ID), "amount": "20.00"}
        )

    mcp = _StubMCPClient(_handler)
    ctx = _customer_context()

    for tool_name, arguments, agent_name in (
        ("create_ticket", {"title": "Need help", "description": "Cannot access portal"}, "triage"),
        ("update_ticket_status", {"ticket_id": "TCK-1", "status": "resolved"}, "triage"),
        ("add_internal_note", {"ticket_id": "TCK-1", "note": "Investigated"}, "triage"),
        ("add_ticket_message", {"ticket_id": "TCK-1", "body": "Checking"}, "triage"),
        (
            "issue_refund",
            {"invoice_id": str(INVOICE_ID), "amount": "20.00", "reason": "Duplicate"},
            "billing",
        ),
    ):
        recorded_keys.clear()
        dispatcher = SpecialistTaskDispatcher(
            triage=_StubGenerator({"tool_name": tool_name, "arguments": arguments}),
            billing=_StubGenerator({"tool_name": tool_name, "arguments": arguments}),
            mcp_client=mcp,
        )
        node = SpecialistNode(
            agent_name,  # type: ignore[arg-type]
            _StubGenerator({"tool_name": tool_name, "arguments": arguments}),
            dispatcher,
        )
        state_turn1 = {
            "messages": [HumanMessage(content="Please run action")],
            "user_context": ctx,
            "active_agent": agent_name,
            "approval_status": None,
        }
        with execution_idempotency_scope("job-retry-1"):
            await node(state_turn1)
            await node(state_turn1)  # Simulated retry on same turn + same job_id

        assert len(recorded_keys) == 2
        assert recorded_keys[0][1] is not None
        assert recorded_keys[0] == recorded_keys[1]

        # Different turn in same conversation -> distinct idempotency key
        state_turn2 = {
            "messages": [
                HumanMessage(content="Please run action"),
                AIMessage(content="Done"),
                HumanMessage(content="Please run action"),
            ],
            "user_context": ctx,
            "active_agent": agent_name,
            "approval_status": None,
        }
        with execution_idempotency_scope("job-retry-1"):
            await node(state_turn2)

        assert recorded_keys[2][1] != recorded_keys[0][1]

        # Different job -> distinct idempotency key
        with execution_idempotency_scope("job-retry-2"):
            await node(state_turn1)
        assert recorded_keys[3][1] != recorded_keys[0][1]


# ---------------------------------------------------------------------------
# Task C: Escalation decision policy, no over-escalation, dedupe, staff customer_id
# ---------------------------------------------------------------------------


def test_task_c_centralized_escalation_policy_avoids_over_escalation() -> None:
    ctx = _customer_context()
    base_state: AgentState = {
        "messages": [HumanMessage(content="Help"), AIMessage(content="Response")],
        "user_context": ctx,
        "active_agent": "triage",
        "approval_status": "not_required",
    }

    # Escalates on Deep unsupported
    assert should_escalate_workflow(
        WorkflowResult(state=base_state, disposition="unsupported"),
        conversation_channel="customer",
    ) == (True, "unsupported_request")

    # Escalates on Quick/Context operational provider failure
    assert should_escalate_workflow(
        WorkflowResult(
            state=base_state,
            disposition="quick",
            last_task_result=TaskResult(
                task_id="q1", status="failed", summary="Down", safe_error_code="PROVIDER_FAILURE"
            ),
        ),
        conversation_channel="customer",
    ) == (True, "specialist_execution_failed")

    # Does NOT escalate on expected authorization / validation / not-found refusals
    for refusal_code in (
        "FORBIDDEN",
        "UNAUTHORIZED",
        "NOT_FOUND",
        "VALIDATION_ERROR",
        "CONFLICT",
        "REQUIRES_APPROVAL",
    ):
        assert should_escalate_workflow(
            WorkflowResult(
                state=base_state,
                disposition="context",
                last_task_result=TaskResult(
                    task_id="q2", status="failed", summary="Refused", safe_error_code=refusal_code
                ),
            ),
            conversation_channel="customer",
        ) == (False, None)

    deep_plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="t1",
                specialist="triage",
                objective="Check ticket status",
                expected_outputs=("Ticket status",),
            ),
        )
    )

    # Does NOT escalate on Deep failure caused purely by FORBIDDEN
    forbidden_task = TaskResult(
        task_id="t1", status="failed", summary="Denied", safe_error_code="FORBIDDEN"
    )
    forbidden_dag = DagExecutionState(
        plan=deep_plan,
        task_statuses={"t1": "failed"},
        task_results={"t1": forbidden_task},
    )
    forbidden_outcome = AggregatedExecutionOutcome(
        disposition="failed",
        task_outcomes=(
            TaskOutcomeSummary(
                task_id="t1",
                status="failed",
                specialist="triage",
                summary="Denied",
                safe_error_code="FORBIDDEN",
            ),
        ),
    )
    assert should_escalate_workflow(
        WorkflowResult(
            state=base_state,
            disposition="ready",
            plan=deep_plan,
            dag_execution=forbidden_dag,
            aggregated_outcome=forbidden_outcome,
        ),
        conversation_channel="customer",
    ) == (False, None)

    # Escalates on Deep failure caused by SERVICE_UNAVAILABLE
    unavailable_task = TaskResult(
        task_id="t1", status="failed", summary="Down", safe_error_code="SERVICE_UNAVAILABLE"
    )
    unavailable_dag = DagExecutionState(
        plan=deep_plan,
        task_statuses={"t1": "failed"},
        task_results={"t1": unavailable_task},
    )
    unavailable_outcome = AggregatedExecutionOutcome(
        disposition="failed",
        task_outcomes=(
            TaskOutcomeSummary(
                task_id="t1",
                status="failed",
                specialist="triage",
                summary="Down",
                safe_error_code="SERVICE_UNAVAILABLE",
            ),
        ),
    )
    assert should_escalate_workflow(
        WorkflowResult(
            state=base_state,
            disposition="ready",
            plan=deep_plan,
            dag_execution=unavailable_dag,
            aggregated_outcome=unavailable_outcome,
        ),
        conversation_channel="customer",
    ) == (True, "deep_workflow_failed")

    # NEVER escalates copilot turns
    assert should_escalate_workflow(
        WorkflowResult(state=base_state, disposition="unsupported"),
        conversation_channel="copilot",
    ) == (False, None)


@pytest.mark.asyncio
async def test_task_c_worker_quick_failure_escalates_once_and_resolves_staff_customer_id() -> None:
    mcp_calls: list[tuple[str, dict[str, Any], str | None]] = []

    def _mcp_handler(
        name: str, args: dict[str, Any], _ctx: TrustedUserContext, key: str | None
    ) -> Any:
        mcp_calls.append((name, args, key))
        if name == "get_ticket_details":
            return _StaticMCPResult(
                {"id": args["ticket_id"], "customer_id": str(CUSTOMER_RECORD_ID)}
            )
        if name == "create_ticket":
            if "customer_id" not in args:
                return _StaticMCPResult(
                    None,
                    success=False,
                    is_error=True,
                    error={"code": "VALIDATION_ERROR", "message": "customer_id required"},
                )
            return _StaticMCPResult({"id": "TCK-ESC-STAFF-1"})
        if name == "add_ticket_message":
            return _StaticMCPResult({"id": "MSG-1"})
        raise AssertionError(f"Unexpected tool {name}")

    mcp = _StubMCPClient(_mcp_handler)
    esc_service = EscalationHandoffService(mcp)  # type: ignore[arg-type]

    # Staff escalation without source ticket fails explicitly with EscalationCustomerScopeError
    with pytest.raises(EscalationCustomerScopeError):
        await esc_service.escalate_conversation(
            job_id="staff-no-cust",
            user_context=_staff_context(),
            conversation_channel="customer",
            title="Need escalation",
            summary_description="Issue",
            messages=[HumanMessage(content="Help")],
        )

    # Worker Quick failure with source_ticket_id resolves customer_id via get_ticket_details
    class _QuickFailedGraph:
        async def ainvoke(self, graph_input: Any) -> WorkflowResult:
            return WorkflowResult(
                state={
                    "messages": [
                        HumanMessage(content="System broken"),
                        AIMessage(content="Service unavailable."),
                    ],
                    "user_context": graph_input.user_context,
                    "active_agent": "triage",
                    "approval_status": "not_required",
                },
                disposition="quick",
                last_task_result=TaskResult(
                    task_id="q1",
                    status="failed",
                    summary="Service unavailable.",
                    safe_error_code="PROVIDER_FAILURE",
                    evidence=(
                        EvidenceRef(source_type="ticket", identifier="TCK-SRC-9", summary="Ref"),
                    ),
                ),
            )

    mcp_calls.clear()
    transport = _InMemoryRedisTransport()
    processor = RedisChatJobProcessor(
        transport=transport,
        graph=_QuickFailedGraph(),  # type: ignore[arg-type]
        escalation_service=esc_service,
    )
    job_id = uuid4()
    fields = _make_job_fields(
        job_id=job_id,
        user_context=_staff_context(permissions=("ticket.read:org", "ticket.write:org")),
        message="Lookup failed",
        mode="customer",
    )
    status = await processor.process_entry("1-0", fields)
    assert status == "completed"
    done_ev = json.loads(transport.histories[str(job_id)][-1])
    assert done_ev["type"] == "done"
    assert done_ev["data"]["escalated_ticket_id"] == "TCK-ESC-STAFF-1"
    assert [c[0] for c in mcp_calls] == [
        "get_ticket_details",
        "create_ticket",
        "add_ticket_message",
        "add_ticket_message",
    ]
    assert mcp_calls[1][1]["customer_id"] == str(CUSTOMER_RECORD_ID)

    # Duplicate escalation invocation on same processor for same job_id is deduplicated
    assert (
        await processor._maybe_escalate(
            job=json.loads(fields["payload"])
            and __import__(
                "support_agent_orchestrator.domain.redis_jobs", fromlist=["RedisJobPayload"]
            ).RedisJobPayload.from_stream_fields(fields),
            channel="customer",
            workflow_result=await _QuickFailedGraph().ainvoke(
                __import__(
                    "support_agent_orchestrator.domain.input",
                    fromlist=["create_internal_graph_input"],
                ).create_internal_graph_input(
                    user_context=_staff_context(), messages=[HumanMessage(content="Lookup failed")]
                )
            ),
        )
        is None
    )


# ---------------------------------------------------------------------------
# Task D + E + F: HITL worker pause/resume + copilot channel + Protocol alignment
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_d_e_f_hitl_worker_pause_resume_and_copilot_channel_isolation() -> None:
    mcp_calls: list[tuple[str, dict[str, Any]]] = []

    class _RecordingMCP:
        async def discover_tools(self):
            return ()

        async def call_tool(
            self,
            name: str,
            arguments: dict[str, Any],
            *,
            user_context: TrustedUserContext,
            idempotency_key: str | None = None,
        ):
            mcp_calls.append((name, dict(arguments)))
            return _StaticMCPResult(
                {"invoice_id": str(INVOICE_ID), "amount": "250.00", "status": "refunded"}
            )

    class _Router(SupervisorRouter):
        async def route(self, _inp):
            return "billing"

    class _Analyzer(RequestAnalyzer):
        async def analyze(self, _inp: RequestAnalysisInput) -> RequestAnalysis:
            return RequestAnalysis(
                mode="quick", intent="billing", requested_outcomes=("issue refund",)
            )

    class _Planner(Planner):
        async def plan(self, _inp: PlanningInput) -> PlanProposal:
            raise AssertionError("not used")

    gen = _StubGenerator(
        {
            "tool_name": "issue_refund",
            "arguments": {
                "invoice_id": str(INVOICE_ID),
                "amount": "250.00",
                "reason": "Duplicate invoice",
                "idempotency_key": "hitl-key-1",
            },
        }
    )
    dispatcher = SpecialistTaskDispatcher(billing=gen, mcp_client=_RecordingMCP())
    graph = build_orchestration_graph(
        router=_Router(),
        analyzer=_Analyzer(),
        planning_service=PlanningService(_Planner()),
        conversational_generator=_StubGenerator("unused"),
        specialists=build_specialist_nodes(
            triage=gen, knowledge=gen, billing=gen, task_executor=dispatcher
        ),
        dag_scheduler=DagScheduler(dispatcher),
        result_aggregator=AggregationService(),
        checkpointer=InMemorySaver(),
    )

    class _MemRepo:
        def __init__(self) -> None:
            self.execs: dict[UUID, tuple[TrustedRequestScope, str]] = {}
            self.responses: dict[UUID, str] = {}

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
            return "lease-owner-1"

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
            return "approval-lease-2"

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

    class _Acceptor:
        def __init__(self, repo: _MemRepo) -> None:
            self._repo = repo
            self._seen: dict[str, tuple[UUID, str]] = {}

        async def accept(self, candidate: AcceptanceCandidate) -> AtomicAcceptanceRecord:
            req_id = candidate.request.request_id
            fp = candidate.fingerprints_by_version[1]
            if req_id in self._seen:
                eid, _stored_fp = self._seen[req_id]
                return AtomicAcceptanceRecord(
                    outcome="duplicate",
                    execution_id=eid,
                    message_id=uuid4(),
                    stored_fingerprint_version=1,
                )
            eid = uuid4()
            self._seen[req_id] = (eid, fp)
            return AtomicAcceptanceRecord(outcome="accepted", execution_id=eid, message_id=uuid4())

    repo = _MemRepo()
    session_orch = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_Acceptor(repo)),
        memory_repository=repo,
        context_assembler=ContextAssemblyService(memory_repository=repo),
        graph=graph,
    )
    # Task F: Protocol compatibility
    assert isinstance(session_orch, SessionTurnOrchestrator)

    transport = _InMemoryRedisTransport()
    processor = RedisChatJobProcessor(transport=transport, session_orchestrator=session_orch)

    # Run inside copilot channel (Task E + D combined!)
    job_id = uuid4()
    conv_uuid = uuid4()
    fields = _make_job_fields(
        job_id=job_id,
        user_context=_staff_context(),
        message="Refund $250 for duplicate charge",
        thread_id=conv_uuid,
        mode="copilot",
    )
    status = await processor.process_entry("10-0", fields)
    assert status == "waiting_for_approval"
    assert mcp_calls == []
    assert str(job_id) not in transport.results
    events = [json.loads(e) for e in transport.histories[str(job_id)]]
    assert events[-1]["type"] == "hitl_required"
    exec_id = UUID(events[-1]["data"]["execution_id"])

    # Duplicate stream delivery while paused must not crash or emit blank hitl_required
    dup_status = await processor.process_entry("10-1", fields)
    assert dup_status == "waiting_for_approval"
    assert len(transport.histories[str(job_id)]) == len(events)

    # Task E: Customer channel lookup cannot cross into copilot waiting execution
    from support_agent_orchestrator.ports.memory import ExecutionTransitionError

    with pytest.raises(ExecutionTransitionError):
        await session_orch.submit_refund_decision(
            user_context=_admin_context(),
            conversation_id=str(conv_uuid),
            execution_id=exec_id,
            decision="approved",
            approval_token="adm-tok-1",
            conversation_channel="customer",
        )

    # Non-admin without refund.issue is rejected
    with pytest.raises(RefundApprovalAuthorizationError):
        await processor.resume_hitl_decision(
            job_id=job_id,
            approver_context=_customer_context(),
            conversation_id=str(conv_uuid),
            execution_id=exec_id,
            decision="approved",
            approval_token="adm-tok-1",
            conversation_channel="copilot",
        )

    # Admin approval preserves copilot channel, executes refund once, emits terminal done
    resumed = await processor.resume_hitl_decision(
        job_id=job_id,
        approver_context=_admin_context(),
        conversation_id=str(conv_uuid),
        execution_id=exec_id,
        decision="approved",
        approval_token="adm-tok-1",
        conversation_channel="copilot",
    )
    assert resumed.outcome == "executed"
    assert len(mcp_calls) == 1
    assert mcp_calls[0][1]["approval_token"] == "adm-tok-1"
    assert str(job_id) in transport.results
    final_events = [json.loads(e) for e in transport.histories[str(job_id)]]
    assert final_events[-1]["type"] == "done"
    assert final_events[-1]["data"]["decision"] == "approved"

    # Second resume attempt rejected because terminal result already recorded
    with pytest.raises(RuntimeError, match="already completed"):
        await processor.resume_hitl_decision(
            job_id=job_id,
            approver_context=_admin_context(),
            conversation_id=str(conv_uuid),
            execution_id=exec_id,
            decision="approved",
            approval_token="adm-tok-2",
            conversation_channel="copilot",
        )


def test_task_e_resolve_scoped_conversation_channel_prevents_cross_channel_mixing() -> None:
    assert resolve_scoped_conversation_channel("conv-1", "customer") == ("conv-1", "customer")
    assert resolve_scoped_conversation_channel("conv-1", "copilot") == ("copilot:conv-1", "copilot")
    assert resolve_scoped_conversation_channel("copilot:conv-1", None) == (
        "copilot:conv-1",
        "copilot",
    )
    with pytest.raises(ValueError):
        resolve_scoped_conversation_channel("copilot:conv-1", "customer")


@pytest.mark.asyncio
async def test_task_e_postgres_memory_recover_derives_copilot_thread_id() -> None:
    scope_cust = TrustedRequestScope(org_id=ORG_A, user_id=STAFF_USER_ID, conversation_id="conv-9")
    scope_cop = TrustedRequestScope(
        org_id=ORG_A, user_id=STAFF_USER_ID, conversation_id="copilot:conv-9"
    )

    class _FakeRow:
        status = "running"
        lease_expires_at = datetime.now(UTC)
        is_expired = True

    class _FakeRowResult:
        def __init__(self, rowcount: int = 1) -> None:
            self.rowcount = rowcount

        def one_or_none(self):
            return _FakeRow()

    class _FakeSession:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def begin(self):
            return self

        async def execute(self, *_a, **_kw):
            return _FakeRowResult(1)

    repo = PostgresSessionMemoryRepository(lambda: _FakeSession())  # type: ignore[arg-type]
    rec_cop = await repo.recover_abandoned_execution(
        execution_id=uuid4(),
        scope=scope_cop,
        has_checkpoint=True,
    )
    assert rec_cop.outcome == "checkpoint_available"
    assert rec_cop.thread_id == derive_thread_id(scope_cop, channel="copilot")
    assert rec_cop.thread_id != derive_thread_id(scope_cust, channel="customer")


# ---------------------------------------------------------------------------
# Task G: Checkpointer startup verifies tables cleanly when setup=False
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_task_g_checkpointer_manager_verifies_missing_tables_on_setup_false() -> None:
    class _FakeCursor:
        def __init__(self, tbl_map: dict[str, str | None]) -> None:
            self._tbl_map = tbl_map
            self._last_tbl: str | None = None

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        async def execute(self, sql: str) -> None:
            for name, val in self._tbl_map.items():
                if name in sql:
                    self._last_tbl = val

        async def fetchone(self):
            return {"tbl": self._last_tbl}

    class _FakeConn:
        def __init__(self, tbl_map: dict[str, str | None]) -> None:
            self._tbl_map = tbl_map

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_a):
            return False

        def cursor(self):
            return _FakeCursor(self._tbl_map)

    class _FakePool:
        def __init__(self, tbl_map: dict[str, str | None]) -> None:
            self.tbl_map = tbl_map
            self.opened = False
            self.closed = False

        async def open(self, wait: bool = True) -> None:
            self.opened = True

        async def close(self) -> None:
            self.closed = True

        def connection(self):
            return _FakeConn(self.tbl_map)

    mgr = PostgresCheckpointerManager(
        "postgresql+asyncpg://user:pass@localhost:5433/orchestrator_test_db"
    )
    # Missing checkpoint_writes -> must fail loudly and close pool
    fake_pool_missing = _FakePool(
        {
            "orchestrator.checkpoints": "orchestrator.checkpoints",
            "orchestrator.checkpoint_blobs": "orchestrator.checkpoint_blobs",
            "orchestrator.checkpoint_writes": None,
        }
    )
    mgr._pool = fake_pool_missing  # type: ignore[assignment]
    with pytest.raises(CheckpointerConfigurationError, match="checkpoint_writes"):
        await mgr.open(setup=False)
    assert fake_pool_missing.closed is True

    # All tables present -> opens cleanly
    fake_pool_ok = _FakePool(
        {
            "orchestrator.checkpoints": "orchestrator.checkpoints",
            "orchestrator.checkpoint_blobs": "orchestrator.checkpoint_blobs",
            "orchestrator.checkpoint_writes": "orchestrator.checkpoint_writes",
        }
    )
    mgr_ok = PostgresCheckpointerManager(
        "postgresql+asyncpg://user:pass@localhost:5433/orchestrator_test_db"
    )
    mgr_ok._pool = fake_pool_ok  # type: ignore[assignment]
    saver = await mgr_ok.open(setup=False)
    assert saver is mgr_ok.checkpointer
    assert fake_pool_ok.opened is True


# ---------------------------------------------------------------------------
# Task H: Production RAG KnowledgeRetrievalService wiring & security
# ---------------------------------------------------------------------------


class _DummyStructuredChatModel(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "dummy"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs):
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def with_structured_output(self, schema: Any, **_kw):
        class _Runnable:
            async def ainvoke(self, *_a, **_kw):
                return schema(decision="respond", response_text="Grounded answer")

        return _Runnable()


@pytest.mark.asyncio
async def test_task_h_production_graph_wires_knowledge_service_and_fails_safely() -> None:
    captured_requests: list[tuple[dict[str, str], dict[str, Any]]] = []
    doc_id = uuid4()

    def _rag_handler(request: httpx.Request) -> httpx.Response:
        captured_requests.append((dict(request.headers), json.loads(request.content.decode())))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "document_id": str(doc_id),
                        "chunk_index": 0,
                        "title": "Password Reset Policy",
                        "content": "Customers can reset MFA from Security Settings.",
                        "access_level": "public",
                        "similarity_score": 0.91,
                    },
                    {
                        "document_id": str(uuid4()),
                        "chunk_index": 1,
                        "title": "Restricted Admin Runbook",
                        "content": "Secret admin escalation note",
                        "access_level": "admin_only",
                        "similarity_score": 0.99,
                    },
                ]
            },
        )

    rag_client = httpx.AsyncClient(transport=httpx.MockTransport(_rag_handler))
    knowledge_svc = KnowledgeRetrievalService(
        HttpKnowledgeRetriever(
            base_url="http://rag.local",
            service_token="rag-svc-tok",
            http_client=rag_client,
        )
    )

    # 1. Production graph builder wires KnowledgeRetrievalService automatically from rag_base_url
    settings = Settings(
        database_url="postgresql+asyncpg://u:p@localhost:5433/orchestrator_test_db",
        rag_base_url="http://rag.local",
        rag_service_token="rag-svc-tok",
    )
    prod_graph = build_production_orchestration_graph(
        settings=settings,
        chat_model=_DummyStructuredChatModel(),
    )
    assert prod_graph is not None

    # 2. Knowledge SpecialistNode executes scoped retrieval (filtering unauthorized admin_only tier)
    kb_gen = _StubGenerator("Customers can reset MFA from Security Settings.")
    kb_node = SpecialistNode("knowledge", kb_gen, knowledge_service=knowledge_svc)
    cust_ctx = _customer_context()
    update = await kb_node(
        {
            "messages": [HumanMessage(content="How do I reset MFA?")],
            "user_context": cust_ctx,
            "active_agent": "knowledge",
            "approval_status": None,
        }
    )
    assert len(captured_requests) == 1
    headers, payload = captured_requests[0]
    assert headers["x-org-id"] == str(cust_ctx.org_id)
    assert headers["x-authorized-tiers"] == "public"
    assert payload["query"] == "How do I reset MFA?"
    assert "Secret admin escalation note" not in kb_gen.requests[0].messages[-2].content
    assert "Password Reset Policy" in kb_gen.requests[0].messages[-2].content
    assert update["last_task_result"].status == "succeeded"
    assert [ev.source_type for ev in update["last_task_result"].evidence] == ["kb_passage"]
    assert update["last_task_result"].evidence[0].identifier == str(doc_id)

    # 3. Deep SpecialistTaskDispatcher fails safely when external /v1/kb/retrieve returns 404
    down_client = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(404, json={"detail": "Not Found"})
        )
    )
    down_kb = KnowledgeRetrievalService(
        HttpKnowledgeRetriever(
            base_url="http://rag.local",
            service_token="rag-svc-tok",
            http_client=down_client,
        )
    )
    dispatcher = SpecialistTaskDispatcher(knowledge=kb_gen, knowledge_service=down_kb)
    task_res = await dispatcher.execute(
        SpecialistTaskRequest(
            task_id="deep_kb_1",
            specialist="knowledge",
            objective="Retrieve password policy",
            expected_outputs=("Policy summary",),
            user_context=cust_ctx,
        )
    )
    assert task_res.status == "failed"
    assert task_res.safe_error_code == "SERVICE_UNAVAILABLE"
    assert task_res.evidence == ()
    await rag_client.aclose()
    await down_client.aclose()


# ---------------------------------------------------------------------------
# Task I: Worker streaming / event invariants check
# ---------------------------------------------------------------------------


def test_task_i_terminal_event_types_exclude_hitl_required() -> None:
    assert "hitl_required" not in TERMINAL_EVENT_TYPES
    assert TERMINAL_EVENT_TYPES == frozenset({"done", "error"})
    assert RedisChatEvent(seq=1, type="hitl_required", data={}).is_terminal is False
    assert RedisChatEvent(seq=2, type="done", data={}).is_terminal is True
