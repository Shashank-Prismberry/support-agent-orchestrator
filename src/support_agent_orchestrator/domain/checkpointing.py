"""Domain contracts for deterministic LangGraph thread identity and scope isolation."""

from __future__ import annotations

import json
from uuid import UUID, uuid5

from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.context import ConversationChannel

# Fixed namespace UUID for deriving opaque, scope-isolated LangGraph thread IDs.
_THREAD_ID_NAMESPACE = UUID("6f3e9b1e-4b7d-4e3a-9c5b-2a1d8f7e6c40")


class ThreadScopeMismatchError(ValueError):
    """Raised when a caller-supplied thread_id does not match the trusted scope."""


def resolve_scoped_conversation_channel(
    conversation_id: str,
    conversation_channel: ConversationChannel | None = None,
) -> tuple[str, ConversationChannel]:
    """Normalize conversation ID and channel while preventing cross-channel mixing."""
    if conversation_channel not in (None, "customer", "copilot"):
        raise ValueError("conversation_channel must be 'customer' or 'copilot'")

    is_copilot_prefixed = conversation_id.startswith("copilot:")
    if conversation_channel == "customer":
        if is_copilot_prefixed:
            raise ValueError("Customer channel cannot target a copilot conversation scope")
        return conversation_id, "customer"

    if conversation_channel == "copilot":
        scoped = conversation_id if is_copilot_prefixed else f"copilot:{conversation_id}"
        return scoped, "copilot"

    return conversation_id, ("copilot" if is_copilot_prefixed else "customer")


def derive_thread_id(
    scope: TrustedRequestScope,
    *,
    channel: ConversationChannel = "customer",
) -> str:
    """Derive a deterministic, opaque LangGraph thread_id from a trusted request scope.

    Distinct organizations, users, conversations, and conversation channels (customer vs
    private copilot) always map to distinct thread IDs.
    """
    if not isinstance(scope, TrustedRequestScope):
        raise TypeError("derive_thread_id requires a TrustedRequestScope")
    if channel not in ("customer", "copilot"):
        raise ValueError("channel must be 'customer' or 'copilot'")

    parts = [str(scope.org_id), str(scope.user_id), scope.conversation_id]
    if channel == "copilot":
        parts = ["copilot", *parts]

    canonical = json.dumps(
        parts,
        ensure_ascii=True,
        separators=(",", ":"),
    )
    return str(uuid5(_THREAD_ID_NAMESPACE, canonical))


def validate_thread_id_for_scope(
    thread_id: str,
    scope: TrustedRequestScope,
    *,
    channel: ConversationChannel = "customer",
) -> str:
    """Verify that thread_id matches the deterministic ID for the trusted scope."""
    if not isinstance(thread_id, str) or not thread_id.strip():
        raise ThreadScopeMismatchError("A non-empty thread_id is required")
    expected = derive_thread_id(scope, channel=channel)
    if thread_id != expected:
        raise ThreadScopeMismatchError(
            "The supplied thread_id does not match the authenticated conversation scope"
        )
    return thread_id
