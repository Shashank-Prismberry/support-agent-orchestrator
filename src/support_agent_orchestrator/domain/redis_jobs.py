"""Domain models for v4.1 Redis Streams chat jobs and sequenced event envelopes."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping
from typing import Any, Final, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from support_agent_orchestrator.domain.context import (
    ConversationChannel,
    InvalidTrustedContextPayloadError,
    TrustedUserContext,
)

RedisEventType = Literal["status", "token", "tool_call", "hitl_required", "done", "error"]
TERMINAL_EVENT_TYPES: Final[frozenset[str]] = frozenset({"done", "error"})

_JWT_LIKE_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{16,}\b")


class CopilotAuthorizationError(PermissionError):
    """Raised when a caller requests copilot mode without staff permissions."""


class InvalidRedisJobError(ValueError):
    """Raised when a stream:chat_jobs payload violates the v4.1 job contract."""


class RedisJobPayload(BaseModel):
    """Validated v4.1 job consumed from Redis Stream `stream:chat_jobs`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: UUID
    thread_id: UUID
    ticket_id: UUID | None = None
    message: str = Field(min_length=1, max_length=4000)
    context: TrustedUserContext
    created_at: str = Field(min_length=1)
    mode: ConversationChannel | None = None

    @field_validator("message")
    @classmethod
    def _validate_message(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("Job message must be non-empty")
        return stripped

    @classmethod
    def from_stream_fields(cls, fields: Mapping[Any, Any]) -> RedisJobPayload:
        """Parse and validate a Redis Stream entry dictionary (`fields['payload']`)."""
        raw_payload: Any = None
        if "payload" in fields:
            raw_payload = fields["payload"]
        elif b"payload" in fields:
            raw_payload = fields[b"payload"]

        if isinstance(raw_payload, bytes):
            raw_payload = raw_payload.decode("utf-8")

        if isinstance(raw_payload, str):
            try:
                parsed = json.loads(raw_payload)
            except json.JSONDecodeError as exc:
                raise InvalidRedisJobError("Job payload is not valid JSON") from exc
        elif isinstance(raw_payload, Mapping):
            parsed = dict(raw_payload)
        else:
            raise InvalidRedisJobError("Stream entry missing JSON 'payload' field")

        if not isinstance(parsed, Mapping):
            raise InvalidRedisJobError("Decoded job payload must be a JSON object")

        if any(
            forbidden in parsed
            for forbidden in ("jwt", "jwt_token", "access_token", "session_token", "authorization")
        ):
            raise InvalidRedisJobError("Raw JWT fields are forbidden inside stream:chat_jobs")

        raw_context = parsed.get("context")
        if not isinstance(raw_context, Mapping):
            raise InvalidRedisJobError("Job payload missing trusted 'context' object")

        try:
            trusted_ctx = TrustedUserContext.from_v41_job_context(raw_context)
        except InvalidTrustedContextPayloadError as exc:
            raise InvalidRedisJobError(str(exc)) from exc

        raw_ticket = parsed.get("ticket_id")
        ticket_id = None if raw_ticket in (None, "") else raw_ticket

        try:
            return cls(
                job_id=parsed.get("job_id"),  # type: ignore[arg-type]
                thread_id=parsed.get("thread_id"),  # type: ignore[arg-type]
                ticket_id=ticket_id,  # type: ignore[arg-type]
                message=parsed.get("message"),  # type: ignore[arg-type]
                context=trusted_ctx,
                created_at=parsed.get("created_at"),  # type: ignore[arg-type]
                mode=parsed.get("mode"),  # type: ignore[arg-type]
            )
        except (ValidationError, TypeError, ValueError) as exc:
            raise InvalidRedisJobError("Job payload failed schema validation") from exc

    def resolve_conversation_channel(self) -> ConversationChannel:
        """Resolve customer vs private copilot mode using permissions (never role names)."""
        has_staff_copilot_perm = (
            self.context.has_permission("ticket.note:read")
            or self.context.has_permission("ticket.write:org")
            or self.context.has_permission("ticket.read:org")
        )
        if self.mode == "copilot":
            if not has_staff_copilot_perm:
                raise CopilotAuthorizationError(
                    "Caller lacks staff permissions required for copilot mode"
                )
            return "copilot"
        if self.mode == "customer":
            return "customer"
        if self.ticket_id is not None and has_staff_copilot_perm:
            return "copilot"
        return "customer"


class RedisChatEvent(BaseModel):
    """Sequenced event envelope written to `chat:history:{job_id}` & `chat:events:{job_id}`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    seq: int = Field(ge=1)
    type: RedisEventType
    data: dict[str, Any] = Field(default_factory=dict)

    @property
    def is_terminal(self) -> bool:
        return self.type in TERMINAL_EVENT_TYPES

    def to_json(self) -> str:
        """Serialize cleanly while rejecting accidental JWTs."""
        serialized = json.dumps(
            {"seq": self.seq, "type": self.type, "data": self.data},
            separators=(",", ":"),
        )
        if _JWT_LIKE_RE.search(serialized):
            raise ValueError("Outbound Redis event must never contain JWT-like credentials")
        return serialized
