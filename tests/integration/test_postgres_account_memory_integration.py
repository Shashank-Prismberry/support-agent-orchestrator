"""PostgreSQL integration tests for PostgresAccountMemoryRepository."""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from uuid import UUID, uuid4

import pytest
import pytest_asyncio
from pydantic import ValidationError
from sqlalchemy import delete, insert, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from support_agent_orchestrator.domain.account_memory import TrustedAccountScope
from support_agent_orchestrator.infrastructure.account_memory import (
    PostgresAccountMemoryRepository,
    account_preferences,
)

TEST_DATABASE_URL = os.environ.get("TEST_DATABASE_URL")
ORG_A_ID = UUID("11111111-1111-1111-1111-111111111111")
ORG_B_ID = UUID("22222222-2222-2222-2222-222222222222")
ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
BOB_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")
DAVE_ID = UUID("ddddddd2-2222-2222-2222-222222222222")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="TEST_DATABASE_URL is not configured for PostgreSQL integration tests",
)


@pytest_asyncio.fixture
async def pg_account_memory() -> AsyncIterator[
    tuple[async_sessionmaker[AsyncSession], PostgresAccountMemoryRepository]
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
    repo = PostgresAccountMemoryRepository(session_factory)
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        yield session_factory, repo
    finally:
        await engine.dispose()


async def _cleanup_scope(
    session_factory: async_sessionmaker[AsyncSession],
    scope: TrustedAccountScope,
) -> None:
    async with session_factory() as session:
        async with session.begin():
            await session.execute(
                delete(account_preferences).where(
                    account_preferences.c.org_id == scope.org_id,
                    account_preferences.c.user_id == scope.user_id,
                )
            )


async def test_migration_creates_account_preferences_in_orchestrator_schema(
    pg_account_memory: tuple[async_sessionmaker[AsyncSession], PostgresAccountMemoryRepository],
) -> None:
    session_factory, _ = pg_account_memory
    async with session_factory() as session:
        table_exists = await session.scalar(
            text("SELECT to_regclass('orchestrator.account_preferences')")
        )
        assert table_exists is not None


async def test_create_retrieve_and_upsert_preserves_created_at(
    pg_account_memory: tuple[async_sessionmaker[AsyncSession], PostgresAccountMemoryRepository],
) -> None:
    session_factory, repo = pg_account_memory
    scope = TrustedAccountScope(org_id=ORG_A_ID, user_id=ALICE_ID)
    try:
        created = await repo.upsert_preference(scope, key="response_tone", value="  CONCISE ")
        assert created.preference_value == "concise"
        assert created.confirmed_by_user is True

        listed = await repo.list_preferences(scope)
        assert listed == (created,)

        updated = await repo.upsert_preference(scope, key="response_tone", value="Formal")
        assert updated.preference_value == "formal"
        assert updated.created_at == created.created_at
        assert updated.updated_at >= created.updated_at
        assert len(await repo.list_preferences(scope)) == 1
    finally:
        await _cleanup_scope(session_factory, scope)


async def test_scope_isolation_across_orgs_and_users(
    pg_account_memory: tuple[async_sessionmaker[AsyncSession], PostgresAccountMemoryRepository],
) -> None:
    session_factory, repo = pg_account_memory
    org_a_alice = TrustedAccountScope(org_id=ORG_A_ID, user_id=ALICE_ID)
    org_a_bob = TrustedAccountScope(org_id=ORG_A_ID, user_id=BOB_ID)
    org_b_alice = TrustedAccountScope(org_id=ORG_B_ID, user_id=ALICE_ID)
    org_b_dave = TrustedAccountScope(org_id=ORG_B_ID, user_id=DAVE_ID)
    try:
        await repo.upsert_preference(org_a_alice, key="response_tone", value="concise")
        assert len(await repo.list_preferences(org_a_alice)) == 1
        assert await repo.list_preferences(org_a_bob) == ()
        assert await repo.list_preferences(org_b_alice) == ()
        assert await repo.list_preferences(org_b_dave) == ()

        assert await repo.delete_preference(org_a_bob, key="response_tone") is False
        assert await repo.delete_preference(org_b_alice, key="response_tone") is False
        assert len(await repo.list_preferences(org_a_alice)) == 1
    finally:
        await _cleanup_scope(session_factory, org_a_alice)


async def test_delete_and_delete_all_preferences(
    pg_account_memory: tuple[async_sessionmaker[AsyncSession], PostgresAccountMemoryRepository],
) -> None:
    session_factory, repo = pg_account_memory
    scope_a = TrustedAccountScope(org_id=ORG_A_ID, user_id=ALICE_ID)
    scope_b = TrustedAccountScope(org_id=ORG_B_ID, user_id=DAVE_ID)
    try:
        await repo.upsert_preference(scope_a, key="response_tone", value="concise")
        await repo.upsert_preference(scope_a, key="preferred_language", value="en-us")
        await repo.upsert_preference(scope_b, key="response_tone", value="detailed")

        assert await repo.delete_preference(scope_a, key="response_tone") is True
        assert await repo.delete_preference(scope_a, key="response_tone") is False
        assert await repo.delete_all_preferences(scope_a) == 1
        assert await repo.list_preferences(scope_a) == ()
        assert len(await repo.list_preferences(scope_b)) == 1
    finally:
        await _cleanup_scope(session_factory, scope_a)
        await _cleanup_scope(session_factory, scope_b)


async def test_limits_constraints_and_invalid_stored_rows(
    pg_account_memory: tuple[async_sessionmaker[AsyncSession], PostgresAccountMemoryRepository],
) -> None:
    session_factory, repo = pg_account_memory
    scope = TrustedAccountScope(org_id=ORG_A_ID, user_id=BOB_ID)
    try:
        with pytest.raises(ValueError):
            await repo.list_preferences(scope, limit=0)
        with pytest.raises(ValueError):
            await repo.list_preferences(scope, limit=-1)
        with pytest.raises(ValueError):
            await repo.list_preferences(scope, limit=11)
        assert await repo.list_preferences(scope, limit=1) == ()
        assert await repo.list_preferences(scope, limit=10) == ()
        with pytest.raises(ValueError):
            await repo.upsert_preference(scope, key="response_tone", value="invalid_tone")

        # Database check constraint rejects confirmed_by_user=False
        async with session_factory() as session:
            with pytest.raises(IntegrityError):
                async with session.begin():
                    await session.execute(
                        insert(account_preferences).values(
                            preference_id=uuid4(),
                            org_id=scope.org_id,
                            user_id=scope.user_id,
                            preference_key="response_tone",
                            preference_value="concise",
                            confirmed_by_user=False,
                        )
                    )

        # Malformed stored row cannot be returned as a valid AccountPreference
        async with session_factory() as session:
            async with session.begin():
                await session.execute(
                    insert(account_preferences).values(
                        preference_id=uuid4(),
                        org_id=scope.org_id,
                        user_id=scope.user_id,
                        preference_key="response_tone",
                        preference_value="corrupted_value",
                        confirmed_by_user=True,
                    )
                )
        with pytest.raises(ValidationError):
            await repo.list_preferences(scope)
    finally:
        await _cleanup_scope(session_factory, scope)
