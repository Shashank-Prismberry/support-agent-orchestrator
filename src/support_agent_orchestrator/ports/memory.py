"""Application-owned port and errors for persistent session memory."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol, runtime_checkable
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.memory import (
    ConversationListPage,
    ConversationMessagesPage,
    PersistedConversationChannel,
    PersistedSessionMessage,
)

DEFAULT_SESSION_HISTORY_LIMIT = 20
MAX_SESSION_HISTORY_LIMIT = 100
# Derived from Settings.workflow_deadline_seconds (120.0s) + 30.0s operational buffer.
DEFAULT_EXECUTION_LEASE_SECONDS = 150.0
RecoveryStatus = Literal[
    "marked_failed",
    "checkpoint_available",
    "still_active",
    "not_recoverable",
]


@dataclass(frozen=True)
class ExecutionRecoveryResult:
    """Result of an atomic, advisory-locked abandoned execution recovery attempt."""

    outcome: RecoveryStatus
    execution_id: UUID
    lease_owner: str | None = None
    thread_id: str | None = None


@dataclass(frozen=True)
class ExecutionStateSnapshot:
    """Safe persisted execution projection for HITL decision recovery and correlation."""

    status: str
    scope: TrustedRequestScope
    lease_expired: bool
    assistant_response: str | None = None


class SessionMemoryError(RuntimeError):
    """Base error for session memory persistence and transition failures."""


class ExecutionTransitionError(SessionMemoryError):
    """Raised when an execution state transition fails or targets a missing/terminal row."""


class ExecutionInProgressError(SessionMemoryError):
    """Raised when an execution is currently owned by an active worker with an unexpired lease."""


class StaleLeaseError(ExecutionTransitionError):
    """Raised when a stale worker attempts to mutate an execution after losing ownership."""


class DuplicateAssistantResponseError(SessionMemoryError):
    """Raised when an execution attempts to persist a second assistant response."""


@runtime_checkable
class SessionMemoryRepository(Protocol):
    """Provider-independent boundary for tenant-scoped session memory persistence."""

    async def load_recent_messages(
        self,
        scope: TrustedRequestScope,
        *,
        limit: int = DEFAULT_SESSION_HISTORY_LIMIT,
        exclude_message_id: UUID | None = None,
    ) -> tuple[HumanMessage | AIMessage, ...]: ...

    async def complete_turn(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        content: str,
        lease_owner: str | None = None,
        ticket_id: UUID | None = None,
        metadata_json: dict[str, Any] | None = None,
    ) -> None: ...

    async def mark_running(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> str: ...

    async def mark_failed(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None: ...

    async def mark_cancelled(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None: ...

    async def mark_waiting_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str | None = None,
    ) -> None: ...

    async def claim_waiting_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> str: ...

    async def resolve_waiting_execution_scope(
        self,
        *,
        execution_id: UUID,
        org_id: UUID,
        conversation_id: str,
    ) -> TrustedRequestScope | None: ...

    async def inspect_execution_for_decision(
        self,
        *,
        execution_id: UUID,
        org_id: UUID,
        conversation_id: str,
    ) -> ExecutionStateSnapshot | None: ...

    async def reclaim_expired_execution_for_approval(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> str: ...

    async def renew_lease(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        lease_owner: str,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> None: ...

    async def recover_abandoned_execution(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
        has_checkpoint: bool,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
    ) -> ExecutionRecoveryResult: ...

    async def get_assistant_response(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> str | None: ...

    async def get_execution_status(
        self,
        *,
        execution_id: UUID,
        scope: TrustedRequestScope,
    ) -> str | None: ...

    async def load_messages_with_metadata(
        self,
        scope: TrustedRequestScope,
        *,
        limit: int = DEFAULT_SESSION_HISTORY_LIMIT,
        exclude_message_id: UUID | None = None,
    ) -> tuple[PersistedSessionMessage, ...]: ...

    async def search_conversation_messages(
        self,
        scope: TrustedRequestScope,
        *,
        terms: Sequence[str],
        limit: int = DEFAULT_SESSION_HISTORY_LIMIT,
        before_message_order: int | None = None,
    ) -> tuple[PersistedSessionMessage, ...]: ...


@runtime_checkable
class ConversationHistoryRepository(Protocol):
    """Read-only tenant- and user-scoped history queries for persisted conversations."""

    async def list_conversations(
        self,
        *,
        org_id: UUID,
        user_id: UUID,
        mode: PersistedConversationChannel | None = None,
        ticket_id: UUID | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> ConversationListPage: ...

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
    ) -> ConversationMessagesPage | None: ...
