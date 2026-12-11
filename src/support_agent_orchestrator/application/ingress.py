"""Request-scoped authentication ingress for orchestration graph invocation.

This module owns the in-process part of the documented lifecycle:

    Authorization header -> raw Bearer token -> Backend ``/auth/me`` identity
    -> trusted context + ``InternalGraphInput`` -> request-scoped credential binding
    -> graph invocation -> guaranteed credential unbinding

It deliberately contains no HTTP transport, endpoint or status-code policy: the API
process owns those. The raw token never enters graph state, messages, prompts, logs or
exception messages; it is available only through the existing request-scoped ContextVar.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable
from uuid import UUID

from langchain_core.messages import AnyMessage
from pydantic import ValidationError

from support_agent_orchestrator.application.specialist_executor import request_auth_token
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.input import InternalGraphInput, create_internal_graph_input
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.ports.identity import IdentityResolver

if TYPE_CHECKING:
    from langgraph.checkpoint.base import BaseCheckpointSaver

    from support_agent_orchestrator.application.session_orchestration import (
        SessionTurnResult,
        SessionTurnStatusResult,
    )
    from support_agent_orchestrator.ports.memory import ExecutionRecoveryResult

BEARER_SCHEME = "bearer "
SAFE_IDENTITY_ERROR_MESSAGE = "The caller identity could not be resolved"
SAFE_CREDENTIAL_ERROR_MESSAGE = "A Bearer credential is required"

_AUTH_ME_REQUIRED_FIELDS: tuple[str, ...] = (
    "id",
    "email",
    "full_name",
    "org_id",
    "role",
    "permissions",
    "authorized_kb_tiers",
)


class AuthenticationRequiredError(RuntimeError):
    """Raised when a request carries no usable Bearer credential."""


class IdentityResolutionError(RuntimeError):
    """Raised when authoritative identity resolution cannot produce trusted context."""


class BackendUnavailableError(RuntimeError):
    """Raised when an upstream Backend service is unreachable, times out, or returns 5xx."""


@runtime_checkable
class RequestGraphInvoker(Protocol):
    """Minimal async graph contract required by the authenticated ingress boundary."""

    async def ainvoke(self, graph_input: InternalGraphInput) -> WorkflowResult: ...


@runtime_checkable
class SessionTurnOrchestrator(Protocol):
    """Async session-turn contract delegated to by AuthenticatedRequestService and workers."""

    async def handle_turn(
        self,
        *,
        user_context: TrustedUserContext,
        auth_token: str | None = None,
        conversation_id: str,
        request_id: str,
        message_text: str,
        conversation_channel: ConversationChannel = "customer",
        ticket_id: str | None = None,
        job_id: str | None = None,
    ) -> SessionTurnResult: ...

    async def recover_abandoned_turn(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        checkpointer: BaseCheckpointSaver | None = None,
        lease_ttl_seconds: float = ...,
        conversation_channel: ConversationChannel | None = None,
    ) -> ExecutionRecoveryResult: ...

    async def resume_recovered_turn(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        lease_owner: str,
        auth_token: str | None = None,
        resume_value: object = None,
        conversation_channel: ConversationChannel | None = None,
    ) -> SessionTurnResult: ...

    async def submit_refund_decision(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        decision: Literal["approved", "rejected"],
        auth_token: str | None = None,
        approval_token: str | None = None,
        conversation_channel: ConversationChannel | None = None,
    ) -> SessionTurnResult: ...

    async def get_turn_status(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        conversation_channel: ConversationChannel | None = None,
    ) -> SessionTurnStatusResult: ...


def extract_bearer_token(authorization: str | None) -> str:
    """Return the raw Bearer token from an ``Authorization`` header value, or fail closed."""
    if not isinstance(authorization, str):
        raise AuthenticationRequiredError(SAFE_CREDENTIAL_ERROR_MESSAGE)

    value = authorization.strip()
    if not value or not value.lower().startswith(BEARER_SCHEME):
        raise AuthenticationRequiredError(SAFE_CREDENTIAL_ERROR_MESSAGE)

    token = value[len(BEARER_SCHEME) :].strip()
    if not token or any(character.isspace() for character in token):
        raise AuthenticationRequiredError(SAFE_CREDENTIAL_ERROR_MESSAGE)
    return token


def identity_context_from_auth_me(payload: Mapping[str, object]) -> TrustedUserContext:
    """Build validated trusted context from a Backend ``GET /auth/me`` payload.

    Only the documented contract fields are read. The Backend currently also returns
    ``user_id`` (a duplicate of ``id``) which is intentionally ignored, because
    ``TrustedUserContext`` forbids extra fields. This mapping is the adapter-facing half
    of identity resolution; the HTTP client itself is not implemented here.
    """
    if not isinstance(payload, Mapping):
        raise IdentityResolutionError(SAFE_IDENTITY_ERROR_MESSAGE)

    if any(payload.get(field) is None for field in _AUTH_ME_REQUIRED_FIELDS):
        raise IdentityResolutionError(SAFE_IDENTITY_ERROR_MESSAGE)

    permissions = payload["permissions"]
    kb_tiers = payload["authorized_kb_tiers"]
    if not isinstance(permissions, (list, tuple)) or not isinstance(kb_tiers, (list, tuple)):
        raise IdentityResolutionError(SAFE_IDENTITY_ERROR_MESSAGE)

    try:
        return TrustedUserContext(
            id=payload["id"],
            email=payload["email"],
            full_name=payload["full_name"],
            org_id=payload["org_id"],
            customer_id=payload.get("customer_id"),
            role=payload["role"],
            permissions=tuple(permissions),
            authorized_kb_tiers=tuple(kb_tiers),
        )
    except (ValidationError, TypeError, ValueError):
        raise IdentityResolutionError(SAFE_IDENTITY_ERROR_MESSAGE) from None


class AuthenticatedRequestService:
    """Resolve identity, bind the request-scoped credential, and invoke the graph."""

    def __init__(
        self,
        *,
        identity_resolver: IdentityResolver,
        graph: RequestGraphInvoker,
        session_orchestrator: SessionTurnOrchestrator | None = None,
    ) -> None:
        self._identity_resolver = identity_resolver
        self._graph = graph
        self._session_orchestrator = session_orchestrator

    async def handle_session_turn(
        self,
        *,
        authorization: str | None,
        conversation_id: str,
        request_id: str,
        message_text: str,
    ) -> object:
        """Authenticate the caller and delegate one turn to SessionOrchestrationService."""
        if self._session_orchestrator is None:
            raise RuntimeError("SessionOrchestrationService is not configured on ingress")
        token = extract_bearer_token(authorization)
        user_context = await self._resolve_identity(token)
        return await self._session_orchestrator.handle_turn(
            user_context=user_context,
            auth_token=token,
            conversation_id=conversation_id,
            request_id=request_id,
            message_text=message_text,
        )

    async def submit_refund_decision(
        self,
        *,
        authorization: str | None,
        conversation_id: str,
        execution_id: UUID,
        decision: Literal["approved", "rejected"],
        approval_token: str | None = None,
    ) -> object:
        """Authenticate the caller and submit an HITL refund approval or rejection."""
        if self._session_orchestrator is None:
            raise RuntimeError("SessionOrchestrationService is not configured on ingress")
        token = extract_bearer_token(authorization)
        user_context = await self._resolve_identity(token)
        return await self._session_orchestrator.submit_refund_decision(
            user_context=user_context,
            conversation_id=conversation_id,
            execution_id=execution_id,
            decision=decision,
            auth_token=token,
            approval_token=approval_token,
        )

    async def get_execution_status(
        self,
        *,
        authorization: str | None,
        conversation_id: str,
        execution_id: UUID,
    ) -> object:
        """Authenticate caller and return scoped execution status."""
        if self._session_orchestrator is None:
            raise RuntimeError("SessionOrchestrationService is not configured on ingress")
        token = extract_bearer_token(authorization)
        user_context = await self._resolve_identity(token)
        return await self._session_orchestrator.get_turn_status(
            user_context=user_context,
            conversation_id=conversation_id,
            execution_id=execution_id,
        )

    async def handle(
        self,
        *,
        authorization: str | None,
        messages: Sequence[AnyMessage],
    ) -> WorkflowResult:
        """Authenticate the caller and execute one graph request with scoped credentials."""
        token = extract_bearer_token(authorization)
        user_context = await self._resolve_identity(token)
        graph_input = create_internal_graph_input(
            user_context=user_context,
            messages=list(messages),
        )

        with request_auth_token(token):
            return await self._graph.ainvoke(graph_input)

    async def _resolve_identity(self, token: str) -> TrustedUserContext:
        try:
            resolved = await self._identity_resolver.resolve(token)
        except (asyncio.CancelledError, BackendUnavailableError):
            raise
        except Exception:
            raise IdentityResolutionError(SAFE_IDENTITY_ERROR_MESSAGE) from None

        if not isinstance(resolved, TrustedUserContext):
            raise IdentityResolutionError(SAFE_IDENTITY_ERROR_MESSAGE)
        return resolved
