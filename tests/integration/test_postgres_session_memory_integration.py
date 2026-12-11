"""PostgreSQL integration tests for PostgresSessionMemoryRepository."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import delete, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.domain.acceptance import InboundRequest, TrustedRequestScope
from support_agent_orchestrator.infrastructure.acceptance import PostgresAtomicRequestAcceptor
from support_agent_orchestrator.infrastructure.acceptance_tables import (
    executions,
    idempotency_records,
    session_messages,
)
from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository
from support_agent_orchestrator.ports.memory import (
    DuplicateAssistantResponseError,
    ExecutionTransitionError,
)

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
ORG_A_ID = UUID("11111111-1111-1111-1111-111111111111")
ORG_B_ID = UUID("22222222-2222-2222-2222-222222222222")
ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
BOB_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="TEST_DATABASE_URL is not configured for PostgreSQL integration tests",
)


@pytest_asyncio.fixture
async def pg_memory() -> AsyncIterator[
    tuple[
        async_sessionmaker[AsyncSession],
        RequestAcceptanceService,
        PostgresSessionMemoryRepository,
    ]
]:
    assert TEST_DATABASE_URL is not None
    url = make_url(TEST_DATABASE_URL)
    if url.drivername != "postgresql+asyncpg" or url.database not in {
        "orchestrator_db",
        "orchestrator_test_db",
    }:
        pytest.fail(
            "TEST_DATABASE_URL must target orchestrator_db or orchestrator_test_db "
            "using postgresql+asyncpg"
        )

    engine: AsyncEngine = create_async_engine(
        TEST_DATABASE_URL,
        pool_pre_ping=True,
        connect_args={"server_settings": {"search_path": "orchestrator"}},
    )
    session_factory = async_sessionmaker(engine, expire_on_commit=False)
    acceptor = RequestAcceptanceService(PostgresAtomicRequestAcceptor(session_factory))
    repo = PostgresSessionMemoryRepository(session_factory)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        yield session_factory, acceptor, repo
    finally:
        await engine.dispose()


async def _cleanup_conversation(
    session_factory: async_sessionmaker[AsyncSession],
    conv_id: str,
) -> None:
    async with session_factory() as session:
        async with session.begin():
            await session.execute(
                delete(idempotency_records).where(idempotency_records.c.conversation_id == conv_id)
            )
            await session.execute(
                delete(session_messages).where(session_messages.c.conversation_id == conv_id)
            )
            await session.execute(delete(executions).where(executions.c.conversation_id == conv_id))


async def test_session_memory_history_and_complete_turn(pg_memory) -> None:
    session_factory, acceptor, repo = pg_memory
    conv_id = f"mem1-test-{uuid4()}"
    scope = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    try:
        acc1 = await acceptor.accept(
            InboundRequest(scope=scope, request_id="req-1", message="Hello")
        )
        owner = await repo.mark_running(execution_id=acc1.execution_id, scope=scope)
        await repo.complete_turn(
            execution_id=acc1.execution_id,
            scope=scope,
            content="Hi Alice!",
            lease_owner=owner,
        )

        acc2 = await acceptor.accept(
            InboundRequest(scope=scope, request_id="req-2", message="Check TKT-101")
        )
        history = await repo.load_recent_messages(
            scope, limit=20, exclude_message_id=acc2.message_id
        )
        assert [type(m) for m in history] == [HumanMessage, AIMessage]
        assert [m.content for m in history] == ["Hello", "Hi Alice!"]
        assert await repo.get_assistant_response(execution_id=acc1.execution_id, scope=scope) == (
            "Hi Alice!"
        )
    finally:
        await _cleanup_conversation(session_factory, conv_id)


async def test_duplicate_ai_response_rejected_and_scope_isolated(pg_memory) -> None:
    session_factory, acceptor, repo = pg_memory
    conv_id = f"mem1-dup-{uuid4()}"
    scope_a = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    scope_b = TrustedRequestScope(org_id=ORG_B_ID, user_id=BOB_ID, conversation_id=conv_id)
    try:
        acc = await acceptor.accept(
            InboundRequest(scope=scope_a, request_id="req-1", message="Hello")
        )
        await repo.complete_turn(execution_id=acc.execution_id, scope=scope_a, content="First AI")
        with pytest.raises((DuplicateAssistantResponseError, ExecutionTransitionError)):
            await repo.complete_turn(
                execution_id=acc.execution_id, scope=scope_a, content="Second AI"
            )
        assert (
            await repo.get_assistant_response(execution_id=acc.execution_id, scope=scope_b) is None
        )
        assert await repo.load_recent_messages(scope_b) == ()
    finally:
        await _cleanup_conversation(session_factory, conv_id)


async def test_mark_failed_and_cancelled_transitions(pg_memory) -> None:
    session_factory, acceptor, repo = pg_memory
    conv_id = f"mem1-fail-{uuid4()}"
    scope = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    try:
        acc1 = await acceptor.accept(
            InboundRequest(scope=scope, request_id="req-1", message="Fail me")
        )
        owner = await repo.mark_running(execution_id=acc1.execution_id, scope=scope)
        await repo.mark_failed(execution_id=acc1.execution_id, scope=scope, lease_owner=owner)
        assert await repo.get_execution_status(execution_id=acc1.execution_id, scope=scope) == (
            "failed"
        )
        with pytest.raises(ExecutionTransitionError):
            await repo.mark_cancelled(execution_id=acc1.execution_id, scope=scope)
    finally:
        await _cleanup_conversation(session_factory, conv_id)


async def test_metadata_and_historical_search_with_isolation(pg_memory) -> None:
    session_factory, acceptor, repo = pg_memory
    conv_id = f"mem2a-search-{uuid4()}"
    other_conv_id = f"mem2a-other-{uuid4()}"
    scope_a = TrustedRequestScope(org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=conv_id)
    scope_b = TrustedRequestScope(org_id=ORG_B_ID, user_id=BOB_ID, conversation_id=conv_id)
    scope_other_conv = TrustedRequestScope(
        org_id=ORG_A_ID, user_id=ALICE_ID, conversation_id=other_conv_id
    )
    try:
        acc1 = await acceptor.accept(
            InboundRequest(scope=scope_a, request_id="r1", message="Issue with TKT-101 and 100%")
        )
        await repo.complete_turn(
            execution_id=acc1.execution_id, scope=scope_a, content="Checking TKT-101"
        )
        acc2 = await acceptor.accept(
            InboundRequest(scope=scope_a, request_id="r2", message="Follow up on INV-500")
        )
        await repo.complete_turn(
            execution_id=acc2.execution_id, scope=scope_a, content="Checking INV-500"
        )
        acc3 = await acceptor.accept(
            InboundRequest(scope=scope_a, request_id="r3", message="Recent turn")
        )

        recent = await repo.load_messages_with_metadata(
            scope_a, limit=2, exclude_message_id=acc3.message_id
        )
        assert len(recent) == 2
        assert recent[0].role == "human"
        assert recent[1].role == "ai"
        assert recent[0].message_order < recent[1].message_order

        # Search older messages before the recent window
        older = await repo.search_conversation_messages(
            scope_a,
            terms=["TKT-101", "100%"],
            limit=5,
            before_message_order=recent[0].message_order,
        )
        assert len(older) == 2
        assert older[0].message_id == acc1.message_id
        assert older[0].role == "human"
        assert older[1].role == "ai"

        # Empty terms and wildcard-only terms
        assert await repo.search_conversation_messages(scope_a, terms=["  ", ""]) == ()
        assert await repo.search_conversation_messages(scope_a, terms=["%"]) == (older[0],)

        # Cross-org, cross-user, and cross-conversation isolation
        assert await repo.search_conversation_messages(scope_b, terms=["TKT-101"]) == ()
        assert await repo.search_conversation_messages(scope_other_conv, terms=["TKT-101"]) == ()
    finally:
        await _cleanup_conversation(session_factory, conv_id)
        await _cleanup_conversation(session_factory, other_conv_id)
