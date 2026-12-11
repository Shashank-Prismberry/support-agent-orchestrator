"""PostgreSQL implementation of AccountMemoryRepository for MEM-3B."""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    PrimaryKeyConstraint,
    String,
    Table,
    UniqueConstraint,
    Uuid,
    and_,
    delete,
    func,
    select,
)
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent_orchestrator.domain.account_memory import (
    AccountPreference,
    AccountPreferenceKey,
    TrustedAccountScope,
    validate_preference_value,
)
from support_agent_orchestrator.infrastructure.database import AGENT_METADATA, AGENT_SCHEMA
from support_agent_orchestrator.ports.account_memory import (
    DEFAULT_ACCOUNT_PREFERENCES_LIMIT,
    AccountMemoryRepository,
)

MAX_ACCOUNT_PREFERENCES_LIMIT = 10

account_preferences = Table(
    "account_preferences",
    AGENT_METADATA,
    Column("preference_id", Uuid(as_uuid=True), primary_key=True),
    Column("org_id", Uuid(as_uuid=True), nullable=False),
    Column("user_id", Uuid(as_uuid=True), nullable=False),
    Column("preference_key", String(64), nullable=False),
    Column("preference_value", String(128), nullable=False),
    Column("confirmed_by_user", Boolean, nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("confirmed_by_user = TRUE", name="ck_account_preferences_confirmed"),
    UniqueConstraint(
        "org_id",
        "user_id",
        "preference_key",
        name="uq_account_preferences_scope_key",
    ),
    PrimaryKeyConstraint("preference_id", name="pk_account_preferences"),
    schema=AGENT_SCHEMA,
)


def _validate_limit(limit: int) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > MAX_ACCOUNT_PREFERENCES_LIMIT
    ):
        raise ValueError(
            f"Account preferences limit must be between 1 and {MAX_ACCOUNT_PREFERENCES_LIMIT}"
        )
    return limit


def _row_to_preference(row: object) -> AccountPreference:
    return AccountPreference(
        preference_id=row.preference_id,  # type: ignore[attr-defined]
        org_id=row.org_id,  # type: ignore[attr-defined]
        user_id=row.user_id,  # type: ignore[attr-defined]
        preference_key=row.preference_key,  # type: ignore[attr-defined]
        preference_value=row.preference_value,  # type: ignore[attr-defined]
        confirmed_by_user=row.confirmed_by_user,  # type: ignore[attr-defined]
        created_at=row.created_at,  # type: ignore[attr-defined]
        updated_at=row.updated_at,  # type: ignore[attr-defined]
    )


class PostgresAccountMemoryRepository(AccountMemoryRepository):
    """Tenant- and user-scoped PostgreSQL repository for confirmed account preferences."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def list_preferences(
        self,
        scope: TrustedAccountScope,
        *,
        limit: int = DEFAULT_ACCOUNT_PREFERENCES_LIMIT,
    ) -> tuple[AccountPreference, ...]:
        bounded_limit = _validate_limit(limit)
        stmt = (
            select(account_preferences)
            .where(
                and_(
                    account_preferences.c.org_id == scope.org_id,
                    account_preferences.c.user_id == scope.user_id,
                )
            )
            .order_by(account_preferences.c.preference_key.asc())
            .limit(bounded_limit)
        )
        async with self._session_factory() as session:
            result = await session.execute(stmt)
            rows = result.all()
        return tuple(_row_to_preference(row) for row in rows)

    async def upsert_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
        value: str,
    ) -> AccountPreference:
        normalized = validate_preference_value(key, value)
        stmt = (
            pg_insert(account_preferences)
            .values(
                preference_id=uuid4(),
                org_id=scope.org_id,
                user_id=scope.user_id,
                preference_key=key,
                preference_value=normalized,
                confirmed_by_user=True,
            )
            .on_conflict_do_update(
                index_elements=["org_id", "user_id", "preference_key"],
                set_={
                    "preference_value": normalized,
                    "confirmed_by_user": True,
                    "updated_at": func.now(),
                },
            )
            .returning(account_preferences)
        )
        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(stmt)
                row = result.one()
        return _row_to_preference(row)

    async def delete_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
    ) -> bool:
        stmt = delete(account_preferences).where(
            and_(
                account_preferences.c.org_id == scope.org_id,
                account_preferences.c.user_id == scope.user_id,
                account_preferences.c.preference_key == key,
            )
        )
        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(stmt)
        return bool(result.rowcount)

    async def delete_all_preferences(
        self,
        scope: TrustedAccountScope,
    ) -> int:
        stmt = delete(account_preferences).where(
            and_(
                account_preferences.c.org_id == scope.org_id,
                account_preferences.c.user_id == scope.user_id,
            )
        )
        async with self._session_factory() as session:
            async with session.begin():
                result = await session.execute(stmt)
        return int(result.rowcount or 0)
