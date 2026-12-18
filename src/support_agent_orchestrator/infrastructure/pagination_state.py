"""PostgreSQL repository for server-side conversational pagination state."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from sqlalchemy import and_, delete, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.infrastructure.acceptance_tables import (
    conversation_pagination_states,
)
from support_agent_orchestrator.ports.pagination import (
    DEFAULT_PAGINATION_STATE_TTL_SECONDS,
    ConversationPaginationState,
    PaginationStateRepository,
    compute_caller_ticket_scope_hash as compute_caller_ticket_scope_hash,
)


class PostgresPaginationStateRepository(PaginationStateRepository):
    """Stores and retrieves conversation-scoped pagination state safely without exposing cursors to LLM."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def get_state(
        self,
        scope: TrustedRequestScope,
        *,
        expected_scope_hash: str | None = None,
    ) -> ConversationPaginationState | None:
        async with self._session_factory() as session:
            row = (
                await session.execute(
                    select(conversation_pagination_states).where(
                        and_(
                            conversation_pagination_states.c.org_id == scope.org_id,
                            conversation_pagination_states.c.user_id == scope.user_id,
                            conversation_pagination_states.c.conversation_id == scope.conversation_id,
                        )
                    )
                )
            ).mappings().first()

        if row is None:
            return None

        now = datetime.now(timezone.utc)
        expires_at = row["expires_at"]
        if expires_at is not None and expires_at < now:
            await self.clear_state(scope)
            return None

        stored_hash = str(row["scope_hash"] or "")
        if expected_scope_hash is not None and stored_hash and stored_hash != expected_scope_hash:
            # Caller permissions or role changed; purge stale state immediately.
            await self.clear_state(scope)
            return None

        return ConversationPaginationState(
            resource_type=str(row["resource_type"]),
            tool_name=str(row["tool_name"]),
            scope_hash=stored_hash,
            applied_filters=dict(row["applied_filters"] or {}),
            sort_order=str(row["sort_order"] or "created_at_desc"),
            page_size=int(row["page_size"] or 10),
            total_count=row["total_count"],
            returned_count=int(row["returned_count"] or 0),
            range_start=int(row["range_start"] or 0),
            range_end=int(row["range_end"] or 0),
            has_next=bool(row["has_next"]),
            has_previous=bool(row["has_previous"]),
            next_cursor=row["next_cursor"],
            previous_cursor=row["previous_cursor"],
            displayed_items=list(row["displayed_items"] or []),
            updated_at=row["updated_at"],
            expires_at=row["expires_at"],
        )

    async def upsert_state(
        self,
        scope: TrustedRequestScope,
        state: ConversationPaginationState,
        *,
        ttl_seconds: int = DEFAULT_PAGINATION_STATE_TTL_SECONDS,
    ) -> None:
        now = datetime.now(timezone.utc)
        expires_at = now + timedelta(seconds=max(60, int(ttl_seconds)))
        values = {
            "org_id": scope.org_id,
            "user_id": scope.user_id,
            "conversation_id": scope.conversation_id,
            "resource_type": state.resource_type,
            "tool_name": state.tool_name,
            "scope_hash": state.scope_hash,
            "applied_filters": state.applied_filters,
            "sort_order": state.sort_order,
            "page_size": state.page_size,
            "total_count": state.total_count,
            "returned_count": state.returned_count,
            "range_start": state.range_start,
            "range_end": state.range_end,
            "has_next": state.has_next,
            "has_previous": state.has_previous,
            "next_cursor": state.next_cursor,
            "previous_cursor": state.previous_cursor,
            "displayed_items": state.displayed_items,
            "updated_at": now,
            "expires_at": expires_at,
        }
        stmt = pg_insert(conversation_pagination_states).values(**values).on_conflict_do_update(
            index_elements=["org_id", "user_id", "conversation_id"],
            set_={
                k: v
                for k, v in values.items()
                if k not in {"org_id", "user_id", "conversation_id"}
            },
        )
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(stmt)

    async def clear_state(self, scope: TrustedRequestScope) -> None:
        async with self._session_factory() as session:
            async with session.begin():
                await session.execute(
                    delete(conversation_pagination_states).where(
                        and_(
                            conversation_pagination_states.c.org_id == scope.org_id,
                            conversation_pagination_states.c.user_id == scope.user_id,
                            conversation_pagination_states.c.conversation_id == scope.conversation_id,
                        )
                    )
                )
