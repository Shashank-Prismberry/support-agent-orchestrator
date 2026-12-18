"""PostgreSQL implementation of SessionMemoryRepository."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import String, and_, case, cast, func, insert, or_, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.checkpointing import (
    derive_thread_id,
    resolve_scoped_conversation_channel,
)
from support_agent_orchestrator.domain.memory import (
    ConversationListPage,
    ConversationMessagesPage,
    ConversationSummary,
    PersistedConversationChannel,
    PersistedSessionMessage,
)
from support_agent_orchestrator.infrastructure.acceptance import _lock_conversation
from support_agent_orchestrator.infrastructure.acceptance_tables import (
    executions,
    session_messages,
)
from support_agent_orchestrator.ports.memory import (
    DEFAULT_EXECUTION_LEASE_SECONDS,
    DEFAULT_SESSION_HISTORY_LIMIT,
    MAX_SESSION_HISTORY_LIMIT,
    ConversationHistoryRepository,
    DuplicateAssistantResponseError,
    ExecutionInProgressError,
    ExecutionRecoveryResult,
    ExecutionStateSnapshot,
    ExecutionTransitionError,
    SessionMemoryRepository,
    StaleLeaseError,
)

_NON_TERMINAL_FOR_RUNNING = ("accepted",)
_NON_TERMINAL_FOR_COMPLETION = ("accepted", "running")
_NON_TERMINAL_FOR_FAILURE = (
    "accepted",
    "running",
    "waiting_for_approval",
    "cancellation_requested",
)


_MAX_SEARCH_TERMS = 10


def _validate_limit(limit: int) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError("History limit must be a positive integer")
    return min(limit, MAX_SESSION_HISTORY_LIMIT)


def _escape_like_term(term: str) -> str:
    return term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")


def _normalize_search_terms(terms: Sequence[str]) -> tuple[str, ...]:
    seen: set[str] = set()
    normalized: list[str] = []
    for raw in terms:
        if not isinstance(raw, str):
            continue
        cleaned = raw.strip()
        if not cleaned or cleaned.lower() in seen:
            continue
        seen.add(cleaned.lower())
        normalized.append(cleaned)
        if len(normalized) >= _MAX_SEARCH_TERMS:
            break
    return tuple(normalized)


class PostgresSessionMemoryRepository(SessionMemoryRepository, ConversationHistoryRepository):
    """Tenant-scoped PostgreSQL repository for session messages and execution states."""

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def load_recent_messages(
        self,
        scope: TrustedRequestScope,
        *,
        limit: int = DEFAULT_SESSION_HISTORY_LIMIT,
        exclude_message_id: UUID | None = None,
    ) -> tuple[HumanMessage | AIMessage, ...]:
        bounded_limit = _validate_limit(limit)
        conditions = [
            session_messages.c.org_id == scope.org_id,
            session_messages.c.user_id == scope.user_id,
            session_messages.c.conversation_id == scope.conversation_id,
        ]
        if exclude_message_id is not None:
            conditions.append(session_messages.c.message_id != exclude_message_id)

        stmt = (
            select(session_messages.c.role, session_messages.c.content)
            .where(and_(*conditions))
            .order_by(session_messages.c.message_order.desc())
            .limit(bounded_limit)
        )
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).all()

        # Reverse so messages are returned oldest-to-newest.
        result: list[HumanMessage | AIMessage] = []
        for role, content in reversed(rows):
            if role == "human":
                result.append(HumanMessage(content=content))
            elif role == "ai":
                result.append(AIMessage(content=content))
            else:
                raise ValueError(f"Unsupported persisted message role: {role!r}")
        return tuple(result)

    async def complete_turn(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        content: str,
        lease_owner: str | None = None,
        ticket_id: UUID | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> None:
        if not isinstance(content, str) or not content.strip():
            raise ValueError("Assistant response content must be non-empty")

        conditions = [
            executions.c.execution_id == execution_id,
            executions.c.org_id == scope.org_id,
            executions.c.user_id == scope.user_id,
            executions.c.conversation_id == scope.conversation_id,
            executions.c.status.in_(_NON_TERMINAL_FOR_COMPLETION),
        ]
        if lease_owner is not None:
            conditions.append(executions.c.lease_owner == lease_owner)
            conditions.append(
                or_(
                    executions.c.lease_expires_at.is_(None),
                    executions.c.lease_expires_at >= func.now(),
                )
            )
        else:
            conditions.append(executions.c.lease_owner.is_(None))

        async with self._session_factory() as session:
            async with session.begin():
                updated = await session.execute(
                    update(executions)
                    .where(*conditions)
                    .values(
                        status="completed",
                        lease_owner=None,
                        lease_expires_at=None,
                        updated_at=func.now(),
                    )
                )
                if (updated.rowcount or 0) != 1:
                    existing_owner = await session.scalar(
                        select(executions.c.lease_owner).where(
                            executions.c.execution_id == execution_id,
                            executions.c.org_id == scope.org_id,
                            executions.c.user_id == scope.user_id,
                            executions.c.conversation_id == scope.conversation_id,
                        )
                    )
                    if lease_owner is not None or existing_owner is not None:
                        raise StaleLeaseError(
                            "Execution lease ownership was lost, expired, or missing"
                        )
                    raise ExecutionTransitionError(
                        "Execution could not transition to completed in the trusted scope"
                    )

                resolved_ticket_id = ticket_id
                if resolved_ticket_id is None:
                    resolved_ticket_id = await session.scalar(
                        select(session_messages.c.ticket_id)
                        .where(
                            session_messages.c.execution_id == execution_id,
                            session_messages.c.org_id == scope.org_id,
                            session_messages.c.user_id == scope.user_id,
                            session_messages.c.conversation_id == scope.conversation_id,
                            session_messages.c.role == "human",
                        )
                        .order_by(session_messages.c.message_order.desc())
                        .limit(1)
                    )

                try:
                    await session.execute(
                        insert(session_messages).values(
                            message_id=uuid4(),
                            org_id=scope.org_id,
                            user_id=scope.user_id,
                            conversation_id=scope.conversation_id,
                            role="ai",
                            execution_id=execution_id,
                            ticket_id=resolved_ticket_id,
                            content=content,
                            metadata_json=metadata_json,
                        )
                    )
                except IntegrityError as exc:
                    raise DuplicateAssistantResponseError(
                        "An assistant response already exists for this execution"
                    ) from exc

    async def mark_running(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> str:
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")
        owner = lease_owner or f"exec:{uuid4()}"
        lease_expiry_expr = text("NOW() + make_interval(secs => :ttl)").bindparams(
            ttl=float(lease_ttl_seconds)
        )
        async with self._session_factory() as session:
            async with session.begin():
                updated = await session.execute(
                    update(executions)
                    .where(
                        executions.c.execution_id == execution_id,
                        executions.c.org_id == scope.org_id,
                        executions.c.user_id == scope.user_id,
                        executions.c.conversation_id == scope.conversation_id,
                        executions.c.status.in_(_NON_TERMINAL_FOR_RUNNING),
                    )
                    .values(
                        status="running",
                        lease_owner=owner,
                        lease_expires_at=lease_expiry_expr,
                        updated_at=func.now(),
                    )
                )
                if (updated.rowcount or 0) != 1:
                    raise ExecutionTransitionError(
                        "Execution could not transition to 'running' in the trusted scope"
                    )
        return owner

    async def renew_lease(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> None:
        if not lease_owner or not lease_owner.strip():
            raise ValueError("lease_owner is required to renew a lease")
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")
        lease_expiry_expr = text("NOW() + make_interval(secs => :ttl)").bindparams(
            ttl=float(lease_ttl_seconds)
        )
        async with self._session_factory() as session:
            async with session.begin():
                updated = await session.execute(
                    update(executions)
                    .where(
                        executions.c.execution_id == execution_id,
                        executions.c.org_id == scope.org_id,
                        executions.c.user_id == scope.user_id,
                        executions.c.conversation_id == scope.conversation_id,
                        executions.c.status == "running",
                        executions.c.lease_owner == lease_owner,
                    )
                    .values(
                        lease_expires_at=lease_expiry_expr,
                        updated_at=func.now(),
                    )
                )
                if (updated.rowcount or 0) != 1:
                    raise StaleLeaseError(
                        "Execution lease could not be renewed; ownership lost or not running"
                    )

    async def recover_abandoned_execution(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        has_checkpoint: bool,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> ExecutionRecoveryResult:
        """Atomically inspect and claim/reconcile an abandoned running execution."""
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")
        lease_expiry_expr = text("NOW() + make_interval(secs => :ttl)").bindparams(
            ttl=float(lease_ttl_seconds)
        )
        async with self._session_factory() as session:
            async with session.begin():
                await _lock_conversation(session, scope)
                row = (
                    await session.execute(
                        select(
                            executions.c.status,
                            executions.c.lease_expires_at,
                            (executions.c.lease_expires_at < func.now()).label("is_expired"),
                        )
                        .where(
                            executions.c.execution_id == execution_id,
                            executions.c.org_id == scope.org_id,
                            executions.c.user_id == scope.user_id,
                            executions.c.conversation_id == scope.conversation_id,
                        )
                        .limit(1)
                    )
                ).one_or_none()
                if row is None or row.status != "running":
                    return ExecutionRecoveryResult(
                        outcome="not_recoverable",
                        execution_id=execution_id,
                    )
                if row.lease_expires_at is None or not bool(row.is_expired):
                    return ExecutionRecoveryResult(
                        outcome="still_active",
                        execution_id=execution_id,
                    )
                if has_checkpoint:
                    new_owner = f"recovery:{uuid4()}"
                    updated = await session.execute(
                        update(executions)
                        .where(
                            executions.c.execution_id == execution_id,
                            executions.c.org_id == scope.org_id,
                            executions.c.user_id == scope.user_id,
                            executions.c.conversation_id == scope.conversation_id,
                            executions.c.status == "running",
                            executions.c.lease_expires_at < func.now(),
                        )
                        .values(
                            lease_owner=new_owner,
                            lease_expires_at=lease_expiry_expr,
                            updated_at=func.now(),
                        )
                    )
                    if (updated.rowcount or 0) != 1:
                        return ExecutionRecoveryResult(
                            outcome="still_active",
                            execution_id=execution_id,
                        )
                    _, resolved_channel = resolve_scoped_conversation_channel(scope.conversation_id)
                    return ExecutionRecoveryResult(
                        outcome="checkpoint_available",
                        execution_id=execution_id,
                        lease_owner=new_owner,
                        thread_id=derive_thread_id(scope, channel=resolved_channel),
                    )

                updated = await session.execute(
                    update(executions)
                    .where(
                        executions.c.execution_id == execution_id,
                        executions.c.org_id == scope.org_id,
                        executions.c.user_id == scope.user_id,
                        executions.c.conversation_id == scope.conversation_id,
                        executions.c.status == "running",
                        executions.c.lease_expires_at < func.now(),
                    )
                    .values(
                        status="failed",
                        lease_owner=None,
                        lease_expires_at=None,
                        updated_at=func.now(),
                    )
                )
                return ExecutionRecoveryResult(
                    outcome="marked_failed" if (updated.rowcount or 0) == 1 else "not_recoverable",
                    execution_id=execution_id,
                )

    async def mark_failed(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None:
        await self._transition_status(
            execution_id=execution_id,
            scope=scope,
            target_status="failed",
            allowed_from=_NON_TERMINAL_FOR_FAILURE,
            lease_owner=lease_owner,
        )

    async def mark_cancelled(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None:
        await self._transition_status(
            execution_id=execution_id,
            scope=scope,
            target_status="cancelled",
            allowed_from=_NON_TERMINAL_FOR_FAILURE,
            lease_owner=lease_owner,
        )

    async def mark_waiting_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None:
        """Transition running execution to waiting_for_approval and release worker lease."""
        await self._transition_status(
            execution_id=execution_id,
            scope=scope,
            target_status="waiting_for_approval",
            allowed_from=("running",),
            lease_owner=lease_owner,
        )

    async def claim_waiting_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> str:
        """Atomically claim a waiting_for_approval execution for resumed execution."""
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")
        new_owner = f"approval:{uuid4()}"
        lease_expiry_expr = text("NOW() + make_interval(secs => :ttl)").bindparams(
            ttl=float(lease_ttl_seconds)
        )
        async with self._session_factory() as session:
            async with session.begin():
                await _lock_conversation(session, scope)
                updated = await session.execute(
                    update(executions)
                    .where(
                        executions.c.execution_id == execution_id,
                        executions.c.org_id == scope.org_id,
                        executions.c.user_id == scope.user_id,
                        executions.c.conversation_id == scope.conversation_id,
                        executions.c.status == "waiting_for_approval",
                    )
                    .values(
                        status="running",
                        lease_owner=new_owner,
                        lease_expires_at=lease_expiry_expr,
                        updated_at=func.now(),
                    )
                )
                if (updated.rowcount or 0) != 1:
                    raise ExecutionTransitionError(
                        "Execution is not waiting for approval in the trusted scope"
                    )
        return new_owner

    async def resolve_waiting_execution_scope(
        self,
        *,
        execution_id: UUID,
        org_id: UUID,
        conversation_id: str,
    ) -> TrustedRequestScope | None:
        """Resolve the original owner scope for a waiting_for_approval execution in org."""
        stmt = (
            select(
                executions.c.org_id,
                executions.c.user_id,
                executions.c.conversation_id,
            )
            .where(
                executions.c.execution_id == execution_id,
                executions.c.org_id == org_id,
                executions.c.conversation_id == conversation_id,
                executions.c.status == "waiting_for_approval",
            )
            .limit(1)
        )
        async with self._session_factory() as session:
            row = (await session.execute(stmt)).one_or_none()
            if row is None:
                return None
            return TrustedRequestScope(
                org_id=row.org_id,
                user_id=row.user_id,
                conversation_id=row.conversation_id,
            )

    async def inspect_execution_for_decision(
        self,
        *,
        execution_id: UUID,
        org_id: UUID,
        conversation_id: str,
    ) -> ExecutionStateSnapshot | None:
        """Inspect execution status, lease expiry, and completed response in org scope."""
        stmt = (
            select(
                executions.c.org_id,
                executions.c.user_id,
                executions.c.conversation_id,
                executions.c.status,
                executions.c.lease_expires_at,
                (executions.c.lease_expires_at < func.now()).label("is_expired"),
            )
            .where(
                executions.c.execution_id == execution_id,
                executions.c.org_id == org_id,
                executions.c.conversation_id == conversation_id,
            )
            .limit(1)
        )
        async with self._session_factory() as session:
            row = (await session.execute(stmt)).one_or_none()
            if row is None:
                return None
            scope = TrustedRequestScope(
                org_id=row.org_id,
                user_id=row.user_id,
                conversation_id=row.conversation_id,
            )
            lease_expired = row.lease_expires_at is None or bool(row.is_expired)
            assistant_response: str | None = None
            if row.status == "completed":
                assistant_response = await session.scalar(
                    select(session_messages.c.content)
                    .where(
                        session_messages.c.execution_id == execution_id,
                        session_messages.c.org_id == scope.org_id,
                        session_messages.c.user_id == scope.user_id,
                        session_messages.c.conversation_id == scope.conversation_id,
                        session_messages.c.role == "ai",
                    )
                    .limit(1)
                )
            return ExecutionStateSnapshot(
                status=row.status,
                scope=scope,
                lease_expired=lease_expired,
                assistant_response=assistant_response,
            )

    async def reclaim_expired_execution_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> str:
        """Atomically reclaim an expired 'running' execution for HITL resumption."""
        if lease_ttl_seconds <= 0:
            raise ValueError("lease_ttl_seconds must be positive")
        new_owner = f"approval-recovery:{uuid4()}"
        lease_expiry_expr = text("NOW() + make_interval(secs => :ttl)").bindparams(
            ttl=float(lease_ttl_seconds)
        )
        async with self._session_factory() as session:
            async with session.begin():
                await _lock_conversation(session, scope)
                updated = await session.execute(
                    update(executions)
                    .where(
                        executions.c.execution_id == execution_id,
                        executions.c.org_id == scope.org_id,
                        executions.c.user_id == scope.user_id,
                        executions.c.conversation_id == scope.conversation_id,
                        executions.c.status == "running",
                        executions.c.lease_expires_at < func.now(),
                    )
                    .values(
                        lease_owner=new_owner,
                        lease_expires_at=lease_expiry_expr,
                        updated_at=func.now(),
                    )
                )
                if (updated.rowcount or 0) != 1:
                    row = (
                        await session.execute(
                            select(
                                executions.c.status,
                                executions.c.lease_expires_at,
                                (executions.c.lease_expires_at < func.now()).label("is_expired"),
                            )
                            .where(
                                executions.c.execution_id == execution_id,
                                executions.c.org_id == scope.org_id,
                                executions.c.user_id == scope.user_id,
                                executions.c.conversation_id == scope.conversation_id,
                            )
                            .limit(1)
                        )
                    ).one_or_none()
                    if (
                        row is not None
                        and row.status == "running"
                        and row.lease_expires_at is not None
                        and not bool(row.is_expired)
                    ):
                        raise ExecutionInProgressError(
                            "Execution is currently being resumed by an active worker"
                        )
                    raise ExecutionTransitionError(
                        "Execution is not eligible for abandoned HITL recovery"
                    )
        return new_owner

    async def _transition_status(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        target_status: str,
        allowed_from: tuple[str, ...],
        lease_owner: str | None = None,
    ) -> None:
        conditions = [
            executions.c.execution_id == execution_id,
            executions.c.org_id == scope.org_id,
            executions.c.user_id == scope.user_id,
            executions.c.conversation_id == scope.conversation_id,
            executions.c.status.in_(allowed_from),
        ]
        if lease_owner is not None:
            conditions.append(executions.c.lease_owner == lease_owner)
        else:
            conditions.append(executions.c.lease_owner.is_(None))

        async with self._session_factory() as session:
            async with session.begin():
                updated = await session.execute(
                    update(executions)
                    .where(*conditions)
                    .values(
                        status=target_status,
                        lease_owner=None,
                        lease_expires_at=None,
                        updated_at=func.now(),
                    )
                )
                if (updated.rowcount or 0) != 1:
                    existing_owner = await session.scalar(
                        select(executions.c.lease_owner).where(
                            executions.c.execution_id == execution_id,
                            executions.c.org_id == scope.org_id,
                            executions.c.user_id == scope.user_id,
                            executions.c.conversation_id == scope.conversation_id,
                        )
                    )
                    if lease_owner is not None or existing_owner is not None:
                        raise StaleLeaseError(
                            f"Execution lease ownership was lost before '{target_status}'"
                        )
                    raise ExecutionTransitionError(
                        f"Execution could not transition to '{target_status}' in the trusted scope"
                    )

    async def get_assistant_response(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> str | None:
        stmt = (
            select(session_messages.c.content)
            .where(
                session_messages.c.execution_id == execution_id,
                session_messages.c.org_id == scope.org_id,
                session_messages.c.user_id == scope.user_id,
                session_messages.c.conversation_id == scope.conversation_id,
                session_messages.c.role == "ai",
            )
            .limit(1)
        )
        async with self._session_factory() as session:
            return await session.scalar(stmt)

    async def get_assistant_metadata(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> dict[str, Any] | None:
        stmt = (
            select(session_messages.c.metadata_json)
            .where(
                session_messages.c.execution_id == execution_id,
                session_messages.c.org_id == scope.org_id,
                session_messages.c.user_id == scope.user_id,
                session_messages.c.conversation_id == scope.conversation_id,
                session_messages.c.role == "ai",
            )
            .limit(1)
        )
        async with self._session_factory() as session:
            val = await session.scalar(stmt)
            return dict(val) if isinstance(val, dict) else None

    async def load_messages_with_metadata(
        self,
        scope: TrustedRequestScope,
        *,
        limit: int = DEFAULT_SESSION_HISTORY_LIMIT,
        exclude_message_id: UUID | None = None,
    ) -> tuple[PersistedSessionMessage, ...]:
        bounded_limit = _validate_limit(limit)
        conditions = [
            session_messages.c.org_id == scope.org_id,
            session_messages.c.user_id == scope.user_id,
            session_messages.c.conversation_id == scope.conversation_id,
        ]
        if exclude_message_id is not None:
            conditions.append(session_messages.c.message_id != exclude_message_id)

        stmt = (
            select(
                session_messages.c.message_id,
                session_messages.c.role,
                session_messages.c.content,
                session_messages.c.message_order,
                session_messages.c.created_at,
            )
            .where(and_(*conditions))
            .order_by(session_messages.c.message_order.desc())
            .limit(bounded_limit)
        )
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).all()

        return tuple(
            PersistedSessionMessage(
                message_id=row.message_id,
                role=row.role,
                content=row.content,
                message_order=row.message_order,
                created_at=row.created_at,
            )
            for row in reversed(rows)
        )

    async def search_conversation_messages(
        self,
        scope: TrustedRequestScope,
        *,
        terms: Sequence[str],
        limit: int = DEFAULT_SESSION_HISTORY_LIMIT,
        before_message_order: int | None = None,
    ) -> tuple[PersistedSessionMessage, ...]:
        bounded_limit = _validate_limit(limit)
        normalized = _normalize_search_terms(terms)
        if not normalized:
            return ()

        conditions = [
            session_messages.c.org_id == scope.org_id,
            session_messages.c.user_id == scope.user_id,
            session_messages.c.conversation_id == scope.conversation_id,
            or_(
                *(
                    session_messages.c.content.ilike(
                        f"%{_escape_like_term(term)}%",
                        escape="\\",
                    )
                    for term in normalized
                )
            ),
        ]
        if before_message_order is not None:
            conditions.append(session_messages.c.message_order < before_message_order)

        stmt = (
            select(
                session_messages.c.message_id,
                session_messages.c.role,
                session_messages.c.content,
                session_messages.c.message_order,
                session_messages.c.created_at,
            )
            .where(and_(*conditions))
            .order_by(session_messages.c.message_order.desc())
            .limit(bounded_limit)
        )
        async with self._session_factory() as session:
            rows = (await session.execute(stmt)).all()

        return tuple(
            PersistedSessionMessage(
                message_id=row.message_id,
                role=row.role,
                content=row.content,
                message_order=row.message_order,
                created_at=row.created_at,
            )
            for row in reversed(rows)
        )

    async def get_execution_status(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> str | None:
        stmt = (
            select(executions.c.status)
            .where(
                executions.c.execution_id == execution_id,
                executions.c.org_id == scope.org_id,
                executions.c.user_id == scope.user_id,
                executions.c.conversation_id == scope.conversation_id,
            )
            .limit(1)
        )
        async with self._session_factory() as session:
            return await session.scalar(stmt)

    async def get_assistant_metadata(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> dict[str, Any] | None:
        stmt = (
            select(session_messages.c.metadata_json)
            .where(
                session_messages.c.execution_id == execution_id,
                session_messages.c.org_id == scope.org_id,
                session_messages.c.user_id == scope.user_id,
                session_messages.c.conversation_id == scope.conversation_id,
                session_messages.c.role == "ai",
            )
            .limit(1)
        )
        async with self._session_factory() as session:
            val = await session.scalar(stmt)
            return dict(val) if isinstance(val, dict) else None

    async def list_conversations(
        self,
        *,
        org_id: UUID,
        user_id: UUID,
        mode: PersistedConversationChannel | None = None,
        ticket_id: UUID | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> ConversationListPage:
        bounded_limit = max(1, min(int(limit), 100))
        bounded_offset = max(0, int(offset))
        conditions = [
            session_messages.c.org_id == org_id,
            session_messages.c.user_id == user_id,
        ]
        if mode == "copilot":
            conditions.append(session_messages.c.conversation_id.startswith("copilot:"))
        elif mode == "customer":
            conditions.append(~session_messages.c.conversation_id.startswith("copilot:"))
        if ticket_id is not None:
            conditions.append(session_messages.c.ticket_id == ticket_id)

        total_stmt = select(func.count(func.distinct(session_messages.c.conversation_id))).where(
            and_(*conditions)
        )
        agg_stmt = (
            select(
                session_messages.c.conversation_id,
                func.count(session_messages.c.message_id).label("message_count"),
                func.min(session_messages.c.created_at).label("created_at"),
                func.max(session_messages.c.created_at).label("updated_at"),
                func.max(cast(session_messages.c.ticket_id, String)).label("ticket_id"),
            )
            .where(and_(*conditions))
            .group_by(session_messages.c.conversation_id)
            .order_by(
                func.max(session_messages.c.created_at).desc(),
                session_messages.c.conversation_id.asc(),
            )
            .limit(bounded_limit)
            .offset(bounded_offset)
        )

        async with self._session_factory() as session:
            total = int((await session.scalar(total_stmt)) or 0)
            agg_rows = (await session.execute(agg_stmt)).all()
            if not agg_rows:
                return ConversationListPage(
                    items=(),
                    total=total,
                    limit=bounded_limit,
                    offset=bounded_offset,
                )

            conv_ids = [row.conversation_id for row in agg_rows]
            subquery_conditions = [
                session_messages.c.org_id == org_id,
                session_messages.c.user_id == user_id,
                session_messages.c.conversation_id.in_(conv_ids),
            ]
            if ticket_id is not None:
                subquery_conditions.append(session_messages.c.ticket_id == ticket_id)
            latest_ranked = (
                select(
                    session_messages.c.conversation_id.label("conversation_id"),
                    session_messages.c.content.label("content"),
                    session_messages.c.role.label("role"),
                    func.row_number()
                    .over(
                        partition_by=session_messages.c.conversation_id,
                        order_by=session_messages.c.message_order.desc(),
                    )
                    .label("rn"),
                )
                .where(*subquery_conditions)
                .subquery()
            )
            latest_rows = (
                await session.execute(
                    select(
                        latest_ranked.c.conversation_id,
                        latest_ranked.c.content,
                        latest_ranked.c.role,
                    ).where(latest_ranked.c.rn == 1)
                )
            ).all()

            first_ranked = (
                select(
                    session_messages.c.conversation_id.label("conversation_id"),
                    session_messages.c.content.label("content"),
                    func.row_number()
                    .over(
                        partition_by=session_messages.c.conversation_id,
                        order_by=(
                            case((session_messages.c.role == "human", 0), else_=1),
                            session_messages.c.message_order.asc(),
                        ),
                    )
                    .label("rn"),
                )
                .where(*subquery_conditions)
                .subquery()
            )
            first_rows = (
                await session.execute(
                    select(
                        first_ranked.c.conversation_id,
                        first_ranked.c.content,
                    ).where(first_ranked.c.rn == 1)
                )
            ).all()

        latest_by_conv = {row.conversation_id: (row.content, row.role) for row in latest_rows}
        first_by_conv = {row.conversation_id: row.content for row in first_rows}

        items: list[ConversationSummary] = []
        for row in agg_rows:
            conv_id = row.conversation_id
            resolved_conv, resolved_mode = resolve_scoped_conversation_channel(conv_id)
            raw_thread = (
                resolved_conv[len("copilot:") :]
                if resolved_mode == "copilot" and resolved_conv.startswith("copilot:")
                else resolved_conv
            )
            title_src = " ".join((first_by_conv.get(conv_id) or "").split())
            if not title_src:
                title = f"Chat {raw_thread[:8]}"
            elif len(title_src) > 48:
                title = f"{title_src[:45]}..."
            else:
                title = title_src

            last_content, last_role = latest_by_conv[conv_id]
            items.append(
                ConversationSummary(
                    conversation_id=resolved_conv,
                    thread_id=raw_thread,
                    mode=resolved_mode,
                    ticket_id=row.ticket_id,
                    title=title,
                    message_count=int(row.message_count),
                    last_message=last_content,
                    last_message_role=last_role,
                    created_at=row.created_at,
                    updated_at=row.updated_at,
                )
            )

        return ConversationListPage(
            items=tuple(items),
            total=total,
            limit=bounded_limit,
            offset=bounded_offset,
        )

    async def list_conversation_messages(
        self,
        *,
        org_id: UUID,
        user_id: UUID,
        conversation_id: str,
        mode: PersistedConversationChannel | None = None,
        ticket_id: UUID | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> ConversationMessagesPage | None:
        bounded_limit = max(1, min(int(limit), 200))
        bounded_offset = max(0, int(offset))
        try:
            scoped_conv_id, resolved_mode = resolve_scoped_conversation_channel(
                conversation_id.strip(),
                mode,
            )
        except ValueError:
            return None

        condition_list = [
            session_messages.c.org_id == org_id,
            session_messages.c.user_id == user_id,
            session_messages.c.conversation_id == scoped_conv_id,
        ]
        if ticket_id is not None:
            condition_list.append(session_messages.c.ticket_id == ticket_id)
        conditions = and_(*condition_list)
        total_stmt = select(func.count(session_messages.c.message_id)).where(conditions)
        msg_stmt = (
            select(
                session_messages.c.message_id,
                session_messages.c.role,
                session_messages.c.content,
                session_messages.c.message_order,
                session_messages.c.metadata_json,
                session_messages.c.created_at,
            )
            .where(conditions)
            .order_by(session_messages.c.message_order.asc())
            .limit(bounded_limit)
            .offset(bounded_offset)
        )

        async with self._session_factory() as session:
            total = int((await session.scalar(total_stmt)) or 0)
            if total == 0:
                return None
            rows = (await session.execute(msg_stmt)).all()

        raw_thread = (
            scoped_conv_id[len("copilot:") :]
            if resolved_mode == "copilot" and scoped_conv_id.startswith("copilot:")
            else scoped_conv_id
        )
        return ConversationMessagesPage(
            conversation_id=scoped_conv_id,
            thread_id=raw_thread,
            mode=resolved_mode,
            messages=tuple(
                PersistedSessionMessage(
                    message_id=row.message_id,
                    role=row.role,
                    content=row.content,
                    message_order=row.message_order,
                    metadata=(
                        dict(raw_meta)
                        if isinstance((raw_meta := getattr(row, "metadata_json", None)), dict)
                        else None
                    ),
                    created_at=row.created_at,
                )
                for row in rows
            ),
            total=total,
            limit=bounded_limit,
            offset=bounded_offset,
        )
