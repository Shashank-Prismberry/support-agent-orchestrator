"""Unit tests for ticket-to-conversation immutability, message scoping, and HITL resume."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any
from uuid import UUID, uuid4

import pytest

from support_agent_orchestrator.application.acceptance import (
    ConversationTicketConflictError,
    RequestAcceptanceService,
    _fingerprint,
    _interpret_record,
)
from support_agent_orchestrator.application.scheduler import DagScheduler
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    AtomicAcceptanceRecord,
    InboundRequest,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import (
    PendingApprovalOperation,
    TaskResult,
    create_initial_execution_state,
    transition_task,
)
from support_agent_orchestrator.domain.planning import PlannedTask, ValidatedPlan
from support_agent_orchestrator.infrastructure.acceptance import PostgresAtomicRequestAcceptor
from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest

TICKET_A = UUID("11111111-1111-4111-8111-111111111111")
TICKET_B = UUID("22222222-2222-4222-8222-222222222222")


def test_fingerprint_includes_ticket_id_to_prevent_cross_scope_idempotency_collision() -> None:
    scope = TrustedRequestScope(
        org_id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        user_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        conversation_id="copilot:conv-1",
    )
    req_a = InboundRequest(scope=scope, request_id="req-1", message="Summarize", ticket_id=TICKET_A)
    req_b = InboundRequest(scope=scope, request_id="req-1", message="Summarize", ticket_id=TICKET_B)
    req_none = InboundRequest(scope=scope, request_id="req-1", message="Summarize", ticket_id=None)

    fp_a = _fingerprint(req_a, 1)
    fp_b = _fingerprint(req_b, 1)
    fp_none = _fingerprint(req_none, 1)

    assert fp_a == _fingerprint(req_a, 1)
    assert fp_a != fp_b
    assert fp_a != fp_none
    assert fp_b != fp_none


def test_interpret_record_raises_ticket_conflict_on_mismatch() -> None:
    with pytest.raises(ConversationTicketConflictError):
        _interpret_record(
            AtomicAcceptanceRecord(outcome="ticket_scope_mismatch"),
            {1: "a" * 64},
        )


@pytest.mark.asyncio
async def test_acceptance_service_propagates_ticket_conflict() -> None:
    class _MismatchAcceptor:
        async def accept(self, _candidate: Any) -> AtomicAcceptanceRecord:
            return AtomicAcceptanceRecord(outcome="ticket_scope_mismatch")

    scope = TrustedRequestScope(
        org_id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        user_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        conversation_id="copilot:conv-1",
    )
    req = InboundRequest(scope=scope, request_id="req-1", message="Summarize", ticket_id=TICKET_B)
    with pytest.raises(ConversationTicketConflictError):
        await RequestAcceptanceService(_MismatchAcceptor()).accept(req)


@pytest.mark.asyncio
async def test_resume_pending_approval_passes_active_ticket_id_to_approved_task() -> None:
    captured_requests: list[SpecialistTaskRequest] = []

    class _ApprovedExecutor:
        async def execute(self, request: SpecialistTaskRequest) -> TaskResult:
            return TaskResult(
                task_id=request.task_id,
                status="succeeded",
                summary="Done",
                evidence=(),
            )

        async def execute_approved_operation(
            self,
            request: SpecialistTaskRequest,
            _pending: PendingApprovalOperation,
        ) -> TaskResult:
            captured_requests.append(request)
            return TaskResult(
                task_id=request.task_id,
                status="succeeded",
                summary="Refund issued",
                evidence=(),
            )

    plan = ValidatedPlan(
        tasks=(
            PlannedTask(
                task_id="task_1",
                specialist="billing",
                objective="Issue refund for active ticket",
                expected_outputs=("Refund confirmation",),
            ),
        )
    )
    pending = PendingApprovalOperation(
        task_id="task_1",
        specialist="billing",
        tool_name="issue_refund",
        arguments={"invoice_id": "33333333-3333-4333-8333-333333333333", "amount": 150.0},
        invoice_id="33333333-3333-4333-8333-333333333333",
        amount="150.00",
        reason="Duplicate charge",
        idempotency_key="job:task_1:issue_refund",
    )
    state = create_initial_execution_state(plan)
    state = transition_task(state, "task_1", "running")
    state = transition_task(state, "task_1", "waiting_for_approval", pending_approval=pending)

    user_ctx = TrustedUserContext(
        id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        org_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        customer_id=None,
        role="support_agent",
        permissions=("ticket.read:org", "refund.issue"),
        authorized_kb_tiers=("public", "internal"),
    )

    scheduler = DagScheduler(_ApprovedExecutor())
    resumed = await scheduler.resume_pending_approval(
        state,
        decision="approved",
        user_context=user_ctx,
        active_ticket_id=str(TICKET_A),
    )
    assert resumed.is_terminal
    assert len(captured_requests) == 1
    assert captured_requests[0].active_ticket_id == str(TICKET_A)


class _FakeBegin:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_args: object) -> None:
        return None


class _FakeMappingsResult:
    def one_or_none(self) -> None:
        return None


class _FakeResult:
    def __init__(self, row: object = None, rows: list[object] | None = None, rowcount: int = 1):
        self._row = row
        self._rows = rows if rows is not None else ([] if row is None else [row])
        self.rowcount = rowcount

    def mappings(self) -> _FakeMappingsResult:
        return _FakeMappingsResult()

    def first(self) -> object:
        return self._row

    def all(self) -> list[object]:
        return self._rows


class _TicketRow:
    def __init__(self, ticket_id: UUID | None) -> None:
        self.ticket_id = ticket_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("existing_ticket", "incoming_ticket", "expected_outcome"),
    [
        (TICKET_A, TICKET_B, "ticket_scope_mismatch"),
        (TICKET_A, None, "ticket_scope_mismatch"),
        (None, TICKET_A, "ticket_scope_mismatch"),
        (TICKET_A, TICKET_A, "accepted"),
        (None, None, "accepted"),
    ],
)
async def test_postgres_acceptor_enforces_immutable_ticket_scope(
    existing_ticket: UUID | None,
    incoming_ticket: UUID | None,
    expected_outcome: str,
) -> None:
    store: dict[str, Any] = {"messages": [], "has_existing": existing_ticket is not None or False}
    if existing_ticket is not None or expected_outcome == "accepted" and incoming_ticket is None:
        # Simulate pre-existing message when testing Ticket A -> NULL, NULL -> Ticket A, etc.
        pass

    # Explicit pre-populated conversation row for the 3 mismatch cases + Ticket A -> Ticket A
    has_prior_row = not (existing_ticket is None and incoming_ticket is None)
    if has_prior_row:
        store["messages"].append(_TicketRow(existing_ticket))

    lock = asyncio.Lock()

    class _FakeSession:
        def begin(self) -> _FakeBegin:
            return _FakeBegin()

        async def __aenter__(self) -> _FakeSession:
            await lock.acquire()
            return self

        async def __aexit__(self, *_args: object) -> None:
            lock.release()

        async def execute(self, stmt: object, _params: object = None) -> _FakeResult:
            sql = str(stmt)
            if "idempotency_records" in sql and sql.lstrip().upper().startswith("SELECT"):
                return _FakeResult()
            if "session_messages" in sql and sql.lstrip().upper().startswith("SELECT"):
                return _FakeResult(row=store["messages"][0] if store["messages"] else None)
            if "INSERT INTO orchestrator.session_messages" in sql:
                store["messages"].append(_TicketRow(incoming_ticket))
            return _FakeResult()

        async def scalar(self, stmt: object) -> object:
            sql = str(stmt)
            if "executions" in sql:
                return None
            if "idempotency_records" in sql:
                return "req-1"
            return None

    scope = TrustedRequestScope(
        org_id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        user_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        conversation_id="copilot:conv-1",
    )
    req = InboundRequest(
        scope=scope,
        request_id="req-1",
        message="Summarize",
        ticket_id=incoming_ticket,
    )
    candidate = AcceptanceCandidate(
        request=req,
        fingerprints_by_version={1: _fingerprint(req, 1)},
    )
    acceptor = PostgresAtomicRequestAcceptor(lambda: _FakeSession())  # type: ignore[arg-type]
    record = await acceptor.accept(candidate)
    assert record.outcome == expected_outcome


@pytest.mark.asyncio
async def test_concurrent_accept_requests_cannot_bind_one_conversation_to_two_tickets() -> None:
    lock = asyncio.Lock()
    bound_rows: list[_TicketRow] = []

    class _ConcurrentSession:
        def begin(self) -> _FakeBegin:
            return _FakeBegin()

        async def __aenter__(self) -> _ConcurrentSession:
            await lock.acquire()
            return self

        async def __aexit__(self, *_args: object) -> None:
            lock.release()

        async def execute(self, stmt: object, _params: object = None) -> _FakeResult:
            sql = str(stmt)
            if "session_messages" in sql and sql.lstrip().upper().startswith("SELECT"):
                return _FakeResult(row=bound_rows[0] if bound_rows else None)
            if "INSERT INTO orchestrator.session_messages" in sql:
                params = stmt.compile().params  # type: ignore[attr-defined]
                bound_rows.append(_TicketRow(params.get("ticket_id")))
            return _FakeResult()

        async def scalar(self, stmt: object) -> object:
            sql = str(stmt)
            if "executions" in sql:
                return None
            if "idempotency_records" in sql:
                return "req"
            return None

    scope = TrustedRequestScope(
        org_id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        user_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        conversation_id="copilot:conv-race",
    )
    req_a = InboundRequest(scope=scope, request_id="req-a", message="A", ticket_id=TICKET_A)
    req_b = InboundRequest(scope=scope, request_id="req-b", message="B", ticket_id=TICKET_B)
    acceptor = PostgresAtomicRequestAcceptor(lambda: _ConcurrentSession())  # type: ignore[arg-type]

    res_a, res_b = await asyncio.gather(
        acceptor.accept(
            AcceptanceCandidate(request=req_a, fingerprints_by_version={1: _fingerprint(req_a, 1)})
        ),
        acceptor.accept(
            AcceptanceCandidate(request=req_b, fingerprints_by_version={1: _fingerprint(req_b, 1)})
        ),
    )
    outcomes = sorted([res_a.outcome, res_b.outcome])
    assert outcomes == ["accepted", "ticket_scope_mismatch"]


@pytest.mark.asyncio
async def test_complete_turn_preserves_ticket_id_from_persisted_human_row_when_omitted() -> None:
    inserted_values: list[dict[str, Any]] = []

    class _MemorySession:
        def begin(self) -> _FakeBegin:
            return _FakeBegin()

        async def __aenter__(self) -> _MemorySession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def scalar(self, stmt: object) -> object:
            if "session_messages" in str(stmt):
                return TICKET_A
            return None

        async def execute(self, stmt: object) -> _FakeResult:
            if "INSERT INTO orchestrator.session_messages" in str(stmt):
                inserted_values.append(dict(stmt.compile().params))  # type: ignore[attr-defined]
            return _FakeResult(rowcount=1)

    repo = PostgresSessionMemoryRepository(lambda: _MemorySession())  # type: ignore[arg-type]
    scope = TrustedRequestScope(
        org_id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        user_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        conversation_id="copilot:conv-1",
    )
    await repo.complete_turn(
        execution_id=uuid4(),
        scope=scope,
        content="Resumed HITL response",
        lease_owner="lease-1",
    )
    assert len(inserted_values) == 1
    assert inserted_values[0]["ticket_id"] == TICKET_A


@pytest.mark.asyncio
async def test_memory_queries_filter_subqueries_and_messages_by_ticket_id() -> None:
    executed_sql: list[str] = []

    class _InspectingSession:
        async def __aenter__(self) -> _InspectingSession:
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def scalar(self, stmt: object) -> int:
            executed_sql.append(str(stmt))
            return 1

        async def execute(self, stmt: object) -> _FakeResult:
            sql = str(stmt)
            executed_sql.append(sql)
            if "GROUP BY" in sql:
                row = type(
                    "_AggRow",
                    (),
                    {
                        "conversation_id": "copilot:conv-1",
                        "message_count": 1,
                        "created_at": datetime.now(UTC),
                        "updated_at": datetime.now(UTC),
                        "ticket_id": str(TICKET_B),
                    },
                )()
                return _FakeResult(rows=[row])
            if "rn = :rn_1" in sql or "row_number()" in sql:
                row = type(
                    "_RankRow",
                    (),
                    {
                        "conversation_id": "copilot:conv-1",
                        "content": "Ticket B message",
                        "role": "human",
                    },
                )()
                return _FakeResult(rows=[row])
            msg_row = type(
                "_MsgRow",
                (),
                {
                    "message_id": uuid4(),
                    "role": "human",
                    "content": "Ticket B only",
                    "message_order": 1,
                    "created_at": datetime.now(UTC),
                },
            )()
            return _FakeResult(rows=[msg_row])

    repo = PostgresSessionMemoryRepository(lambda: _InspectingSession())  # type: ignore[arg-type]
    org_id = UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa")
    user_id = UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb")

    await repo.list_conversations(
        org_id=org_id, user_id=user_id, mode="copilot", ticket_id=TICKET_B
    )
    await repo.list_conversation_messages(
        org_id=org_id,
        user_id=user_id,
        conversation_id="conv-1",
        mode="copilot",
        ticket_id=TICKET_B,
    )

    # Every query (total, agg, latest_ranked, first_ranked, msg total, msg select) filters ticket_id
    assert len(executed_sql) == 6
    for sql in executed_sql:
        assert "session_messages.ticket_id" in sql


def test_inbound_request_strict_uuid_accepts_parsed_str_ticket_id() -> None:
    scope = TrustedRequestScope(
        org_id=UUID("aaaaaaaa-aaaa-4aaa-8aaa-aaaaaaaaaaaa"),
        user_id=UUID("bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb"),
        conversation_id="copilot:conv-1",
    )
    req = InboundRequest(
        scope=scope,
        request_id="req-str",
        message="Summarize",
        ticket_id=UUID(str(TICKET_A)),
    )
    assert req.ticket_id == TICKET_A

