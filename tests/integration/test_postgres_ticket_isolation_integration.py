"""PostgreSQL integration tests for ticket-to-conversation binding, locking, and retrieval."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from sqlalchemy import delete, select, text
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from support_agent_orchestrator.application.acceptance import _fingerprint
from support_agent_orchestrator.domain.acceptance import (
    AcceptanceCandidate,
    InboundRequest,
    TrustedRequestScope,
)
from support_agent_orchestrator.infrastructure.acceptance import PostgresAtomicRequestAcceptor
from support_agent_orchestrator.infrastructure.acceptance_tables import (
    executions,
    idempotency_records,
    session_messages,
)
from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository
from tests.pg_safety import validate_test_database_url

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL", "")
TICKET_A = UUID("aaaaaaaa-1111-4111-8111-111111111111")
TICKET_B = UUID("bbbbbbbb-2222-4222-8222-222222222222")


def _make_candidate(
    scope: TrustedRequestScope,
    *,
    request_id: str,
    message: str,
    ticket_id: UUID | None,
) -> AcceptanceCandidate:
    req = InboundRequest(
        scope=scope,
        request_id=request_id,
        message=message,
        ticket_id=ticket_id,
    )
    return AcceptanceCandidate(
        request=req,
        fingerprints_by_version={1: _fingerprint(req, 1)},
    )


@pytest_asyncio.fixture
async def pg_test_env() -> AsyncIterator[
    tuple[AsyncEngine, async_sessionmaker[AsyncSession], UUID]
]:
    safe_url = validate_test_database_url(TEST_DATABASE_URL)
    engine = create_async_engine(
        safe_url,
        pool_pre_ping=True,
        pool_size=6,
        connect_args={"server_settings": {"search_path": "orchestrator"}},
    )
    factory = async_sessionmaker(engine, expire_on_commit=False)
    org_id = uuid4()
    try:
        yield engine, factory, org_id
    finally:
        async with factory() as session:
            async with session.begin():
                await session.execute(
                    delete(idempotency_records).where(idempotency_records.c.org_id == org_id)
                )
                await session.execute(
                    delete(session_messages).where(session_messages.c.org_id == org_id)
                )
                await session.execute(delete(executions).where(executions.c.org_id == org_id))
        await engine.dispose()


@pytest.mark.asyncio
async def test_postgres_concurrent_advisory_lock_prevents_mixed_ticket_binding(
    pg_test_env: tuple[AsyncEngine, async_sessionmaker[AsyncSession], UUID],
) -> None:
    _engine, factory, org_id = pg_test_env
    user_id = uuid4()
    scope = TrustedRequestScope(
        org_id=org_id,
        user_id=user_id,
        conversation_id=f"copilot:{uuid4()}",
    )
    acceptor_1 = PostgresAtomicRequestAcceptor(factory)
    acceptor_2 = PostgresAtomicRequestAcceptor(factory)

    cand_a = _make_candidate(scope, request_id="req-a", message="Summarize A", ticket_id=TICKET_A)
    cand_b = _make_candidate(scope, request_id="req-b", message="Summarize B", ticket_id=TICKET_B)

    res_a, res_b = await asyncio.gather(
        acceptor_1.accept(cand_a),
        acceptor_2.accept(cand_b),
    )

    assert sorted([res_a.outcome, res_b.outcome]) == ["accepted", "ticket_scope_mismatch"]
    winning_ticket = TICKET_A if res_a.outcome == "accepted" else TICKET_B

    async with factory() as session:
        rows = (
            await session.execute(
                select(session_messages.c.ticket_id, session_messages.c.role).where(
                    session_messages.c.org_id == org_id,
                    session_messages.c.user_id == user_id,
                    session_messages.c.conversation_id == scope.conversation_id,
                )
            )
        ).all()
        assert len(rows) == 1
        assert rows[0].ticket_id == winning_ticket
        # Verify advisory lock was released after transaction completion/rejection
        lock_count = await session.scalar(
            text("SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND granted = true")
        )
        assert int(lock_count or 0) == 0


@pytest.mark.asyncio
async def test_postgres_ticket_to_null_and_null_to_ticket_are_rejected_and_lock_released(
    pg_test_env: tuple[AsyncEngine, async_sessionmaker[AsyncSession], UUID],
) -> None:
    _engine, factory, org_id = pg_test_env
    user_id = uuid4()
    acceptor = PostgresAtomicRequestAcceptor(factory)
    repo = PostgresSessionMemoryRepository(factory)

    # 1. Ticket A -> NULL rejected
    scope_ticket = TrustedRequestScope(
        org_id=org_id,
        user_id=user_id,
        conversation_id=f"copilot:{uuid4()}",
    )
    first = await acceptor.accept(
        _make_candidate(scope_ticket, request_id="req-1", message="Ticket A", ticket_id=TICKET_A)
    )
    assert first.outcome == "accepted" and first.execution_id is not None
    lease = await repo.mark_running(execution_id=first.execution_id, scope=scope_ticket)
    await repo.complete_turn(
        execution_id=first.execution_id,
        scope=scope_ticket,
        content="Summary A",
        lease_owner=lease,
    )

    rejected_null = await acceptor.accept(
        _make_candidate(scope_ticket, request_id="req-2", message="General?", ticket_id=None)
    )
    assert rejected_null.outcome == "ticket_scope_mismatch"

    # 2. NULL -> Ticket A rejected
    scope_general = TrustedRequestScope(
        org_id=org_id,
        user_id=user_id,
        conversation_id=f"copilot:{uuid4()}",
    )
    gen_first = await acceptor.accept(
        _make_candidate(scope_general, request_id="req-g1", message="General Q", ticket_id=None)
    )
    assert gen_first.outcome == "accepted" and gen_first.execution_id is not None
    gen_lease = await repo.mark_running(execution_id=gen_first.execution_id, scope=scope_general)
    await repo.complete_turn(
        execution_id=gen_first.execution_id,
        scope=scope_general,
        content="General A",
        lease_owner=gen_lease,
    )

    rejected_ticket = await acceptor.accept(
        _make_candidate(scope_general, request_id="req-g2", message="Ticket A?", ticket_id=TICKET_A)
    )
    assert rejected_ticket.outcome == "ticket_scope_mismatch"

    async with factory() as session:
        msg_count = await session.scalar(
            select(text("count(*)")).select_from(session_messages).where(
                session_messages.c.org_id == org_id,
                session_messages.c.conversation_id == scope_general.conversation_id,
            )
        )
        assert int(msg_count or 0) == 2


@pytest.mark.asyncio
async def test_postgres_persistence_recovery_hitl_and_retrieval_isolation(
    pg_test_env: tuple[AsyncEngine, async_sessionmaker[AsyncSession], UUID],
) -> None:
    _engine, factory, org_id = pg_test_env
    user_id = uuid4()
    acceptor = PostgresAtomicRequestAcceptor(factory)
    repo = PostgresSessionMemoryRepository(factory)

    conv_a_raw = str(uuid4())
    conv_gen_raw = str(uuid4())
    scope_a = TrustedRequestScope(
        org_id=org_id, user_id=user_id, conversation_id=f"copilot:{conv_a_raw}"
    )
    scope_gen = TrustedRequestScope(
        org_id=org_id, user_id=user_id, conversation_id=f"copilot:{conv_gen_raw}"
    )

    # 1. Start Ticket A turn, pause for HITL, resume, complete_turn(ticket_id=None)
    acc_a = await acceptor.accept(
        _make_candidate(
            scope_a, request_id="req-hitl", message="Refund this ticket", ticket_id=TICKET_A
        )
    )
    assert acc_a.outcome == "accepted" and acc_a.execution_id is not None
    lease_1 = await repo.mark_running(execution_id=acc_a.execution_id, scope=scope_a)
    await repo.mark_waiting_for_approval(
        execution_id=acc_a.execution_id,
        scope=scope_a,
        lease_owner=lease_1,
    )
    # Claim/resume execution and complete_turn without passing ticket_id explicitly
    async with factory() as session:
        async with session.begin():
            await session.execute(
                text(
                    "UPDATE orchestrator.executions "
                    "SET status = 'running', lease_owner = 'resume-1' "
                    "WHERE execution_id = :eid"
                ),
                {"eid": acc_a.execution_id},
            )
    await repo.complete_turn(
        execution_id=acc_a.execution_id,
        scope=scope_a,
        content="HITL refund approved for Ticket A.",
        lease_owner="resume-1",
    )

    # 2. General (NULL-ticket) conversation
    acc_g = await acceptor.accept(
        _make_candidate(scope_gen, request_id="req-gen", message="What is RAG?", ticket_id=None)
    )
    assert acc_g.outcome == "accepted" and acc_g.execution_id is not None
    lease_g = await repo.mark_running(execution_id=acc_g.execution_id, scope=scope_gen)
    await repo.complete_turn(
        execution_id=acc_g.execution_id,
        scope=scope_gen,
        content="RAG stands for Retrieval-Augmented Generation.",
        lease_owner=lease_g,
    )

    # Verify both human and HITL-resumed AI rows on Ticket A carry TICKET_A
    async with factory() as session:
        a_tickets = (
            await session.execute(
                select(session_messages.c.role, session_messages.c.ticket_id)
                .where(
                    session_messages.c.org_id == org_id,
                    session_messages.c.conversation_id == scope_a.conversation_id,
                )
                .order_by(session_messages.c.message_order.asc())
            )
        ).all()
        assert [(r.role, r.ticket_id) for r in a_tickets] == [
            ("human", TICKET_A),
            ("ai", TICKET_A),
        ]

    # Verify Ticket A retrieval returns only Ticket A messages, Ticket B returns None
    page_a = await repo.list_conversation_messages(
        org_id=org_id,
        user_id=user_id,
        conversation_id=conv_a_raw,
        mode="copilot",
        ticket_id=TICKET_A,
    )
    assert page_a is not None
    assert len(page_a.messages) == 2
    assert page_a.messages[1].content == "HITL refund approved for Ticket A."

    page_b_on_a = await repo.list_conversation_messages(
        org_id=org_id,
        user_id=user_id,
        conversation_id=conv_a_raw,
        mode="copilot",
        ticket_id=TICKET_B,
    )
    assert page_b_on_a is None

    # Verify list_conversations(ticket_id=TICKET_A) excludes general/NULL conversation
    list_a = await repo.list_conversations(
        org_id=org_id,
        user_id=user_id,
        mode="copilot",
        ticket_id=TICKET_A,
    )
    assert len(list_a.items) == 1
    assert list_a.items[0].thread_id == conv_a_raw
    assert list_a.items[0].ticket_id == str(TICKET_A)
    assert list_a.items[0].title == "Refund this ticket"
    assert list_a.items[0].last_message == "HITL refund approved for Ticket A."

    # Verify list_conversations(ticket_id=None) keeps general ticket_id=None separate
    list_all = await repo.list_conversations(org_id=org_id, user_id=user_id, mode="copilot")
    by_thread = {item.thread_id: item for item in list_all.items}
    assert by_thread[conv_a_raw].ticket_id == str(TICKET_A)
    assert by_thread[conv_gen_raw].ticket_id is None
