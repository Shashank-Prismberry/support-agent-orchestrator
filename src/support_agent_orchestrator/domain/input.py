"""Internal graph-input construction for authenticated application boundaries.

This module validates internal contracts only. A future API/worker boundary must
authenticate the Backend-issued token and resolve ``/auth/me`` before it calls
``create_internal_graph_input``. Validation cannot itself prove authentication
provenance.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from langchain_core.messages import AnyMessage
from pydantic import ValidationError

from support_agent_orchestrator.domain.account_memory import AccountPreference
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.state import AgentState, sanitize_messages


class InvalidInternalGraphInputError(ValueError):
    """Raised when an internal caller supplies malformed graph input."""


_CONSTRUCTION_TOKEN = object()


@dataclass(frozen=True, init=False)
class InternalGraphInput:
    """Canonical input accepted by the internal orchestration graph wrapper."""

    user_context: TrustedUserContext
    messages: tuple[AnyMessage, ...]
    account_preferences: tuple[AccountPreference, ...]
    thread_id: str | None
    conversation_channel: ConversationChannel
    ticket_id: str | None

    def __init__(self, *args: object, **kwargs: object) -> None:
        raise TypeError("InternalGraphInput must be created by create_internal_graph_input")

    @classmethod
    def _from_factory(
        cls,
        token: object,
        *,
        user_context: TrustedUserContext,
        messages: tuple[AnyMessage, ...],
        account_preferences: tuple[AccountPreference, ...] = (),
        thread_id: str | None = None,
        conversation_channel: ConversationChannel = "customer",
        ticket_id: str | None = None,
    ) -> "InternalGraphInput":
        if token is not _CONSTRUCTION_TOKEN:
            raise TypeError("InternalGraphInput must be created by create_internal_graph_input")
        instance = object.__new__(cls)
        object.__setattr__(instance, "user_context", user_context)
        object.__setattr__(instance, "messages", messages)
        object.__setattr__(instance, "account_preferences", account_preferences)
        object.__setattr__(instance, "thread_id", thread_id)
        object.__setattr__(instance, "conversation_channel", conversation_channel)
        object.__setattr__(instance, "ticket_id", ticket_id)
        return instance

    def to_state(self) -> AgentState:
        """Revalidate and sanitize before every graph invocation."""

        return {
            "messages": sanitize_messages(self.messages),
            "user_context": validate_internal_user_context(self.user_context),
            "active_agent": None,
            "approval_status": "not_required",
        }


def create_internal_graph_input(
    *,
    user_context: TrustedUserContext,
    messages: Sequence[AnyMessage],
    account_preferences: Sequence[AccountPreference] = (),
    thread_id: str | None = None,
    conversation_channel: ConversationChannel = "customer",
    ticket_id: str | None = None,
) -> InternalGraphInput:
    """Build sanitized graph input for use after authenticated context resolution."""

    if thread_id is not None and (not isinstance(thread_id, str) or not thread_id.strip()):
        raise InvalidInternalGraphInputError("thread_id must be a non-empty string when provided")
    if conversation_channel not in ("customer", "copilot"):
        raise InvalidInternalGraphInputError("conversation_channel must be 'customer' or 'copilot'")
    if ticket_id is not None and (not isinstance(ticket_id, str) or not ticket_id.strip()):
        raise InvalidInternalGraphInputError("ticket_id must be a non-empty string when provided")

    validated_prefs = tuple(
        pref if isinstance(pref, AccountPreference) else _raise_invalid_preference()
        for pref in account_preferences
    )
    return InternalGraphInput._from_factory(
        _CONSTRUCTION_TOKEN,
        user_context=validate_internal_user_context(user_context),
        messages=tuple(sanitize_messages(messages)),
        account_preferences=validated_prefs,
        thread_id=thread_id,
        conversation_channel=conversation_channel,
        ticket_id=ticket_id.strip() if ticket_id is not None else None,
    )


def _raise_invalid_preference() -> AccountPreference:
    raise InvalidInternalGraphInputError("Account preferences must be validated AccountPreference")


def validate_internal_user_context(value: object) -> TrustedUserContext:
    """Revalidate a context instance without claiming it proves authentication."""

    if not isinstance(value, TrustedUserContext):
        raise InvalidInternalGraphInputError("A validated trusted user context is required")

    try:
        return TrustedUserContext.model_validate(dict(value.__dict__))
    except ValidationError:
        raise InvalidInternalGraphInputError(
            "A validated trusted user context is required"
        ) from None
