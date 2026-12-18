"""Application port and domain snapshot models for conversational pagination state."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
import hashlib
import json
from typing import Any, Protocol, runtime_checkable

from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.context import TrustedUserContext

DEFAULT_PAGINATION_STATE_TTL_SECONDS = 3600
_TICKET_SCOPE_PERMS = ("ticket.read:org", "ticket.read:assigned", "ticket.read:own")


def compute_caller_ticket_scope_hash(user_context: TrustedUserContext) -> str:
    """Compute canonical RBAC scope fingerprint matching Backend/MCP cursor scope validation."""
    raw_perms = [str(p) for p in (user_context.permissions or ())]
    if "*" in raw_perms:
        perms = ["*"]
    else:
        allowed = set(_TICKET_SCOPE_PERMS)
        perms = sorted({p for p in raw_perms if p in allowed})
    is_staff = "*" in raw_perms or "ticket.read:org" in raw_perms
    scope_tag = "org" if is_staff else "own"
    payload = {
        "o": str(user_context.org_id),
        "u": str(user_context.id),
        "c": "" if is_staff or not user_context.customer_id else str(user_context.customer_id),
        "p": perms,
        "x": [scope_tag],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ConversationPaginationState:
    """Tenant-, user-, and conversation-scoped active pagination snapshot."""

    resource_type: str
    tool_name: str
    scope_hash: str
    applied_filters: dict[str, Any] = field(default_factory=dict)
    sort_order: str = "created_at_desc"
    page_size: int = 10
    total_count: int | None = None
    returned_count: int = 0
    range_start: int = 0
    range_end: int = 0
    has_next: bool = False
    has_previous: bool = False
    next_cursor: str | None = None
    previous_cursor: str | None = None
    displayed_items: list[dict[str, Any]] = field(default_factory=list)
    updated_at: datetime | None = None
    expires_at: datetime | None = None


@runtime_checkable
class PaginationStateRepository(Protocol):
    """Port for persisting and invalidating conversation-scoped pagination cursors."""

    async def get_state(
        self,
        scope: TrustedRequestScope,
        *,
        expected_scope_hash: str | None = None,
    ) -> ConversationPaginationState | None: ...

    async def upsert_state(
        self,
        scope: TrustedRequestScope,
        state: ConversationPaginationState,
        *,
        ttl_seconds: int = DEFAULT_PAGINATION_STATE_TTL_SECONDS,
    ) -> None: ...

    async def clear_state(self, scope: TrustedRequestScope) -> None: ...
