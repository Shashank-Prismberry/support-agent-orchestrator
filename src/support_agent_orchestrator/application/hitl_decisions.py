"""Shared, deduplicated HITL decision coordinator for HTTP webhook and Redis Stream."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import TYPE_CHECKING, Any, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.ports.memory import (
    ExecutionInProgressError,
    ExecutionTransitionError,
)
from support_agent_orchestrator.ports.redis import RedisStreamTransport

if TYPE_CHECKING:
    from support_agent_orchestrator.application.ingress import SessionTurnOrchestrator
    from support_agent_orchestrator.application.worker import RedisChatJobProcessor

logger = logging.getLogger(__name__)

HITL_JOB_CTX_PREFIX = "hitl:job_ctx:"
HITL_DECISION_DONE_PREFIX = "hitl:decision:done:"
HITL_EXEC_DONE_PREFIX = "hitl:exec:done:"
HITL_DECISION_LOCK_PREFIX = "hitl:decision:lock:"
DEFAULT_HITL_DECISION_TTL_SECONDS = 86400
DEFAULT_HITL_LOCK_TTL_SECONDS = 120


class HitlDecisionValidationError(ValueError):
    """Raised when an inbound HITL decision payload fails schema or semantic validation."""


class HitlCorrelationError(RuntimeError):
    """Raised when decision identifiers do not match a waiting HITL execution."""


class HitlDecisionInProgressError(RuntimeError):
    """Raised when another worker or callback currently holds the decision claim."""


class HitlDecisionValidatePayload(BaseModel):
    """Non-mutating pre-dispatch HITL correlation validation payload."""

    model_config = ConfigDict(extra="ignore")

    decision: Literal["approved", "rejected"] = "approved"
    invoice_id: UUID
    amount: Decimal = Field(gt=Decimal("0"))
    org_id: UUID
    job_id: UUID | None = None
    execution_id: UUID | None = None
    thread_id: UUID | None = None
    mode: ConversationChannel | None = None


class HitlDecisionPayload(BaseModel):
    """Canonical Backend HITL decision payload delivered via HTTP webhook or Redis Stream."""

    model_config = ConfigDict(extra="ignore")

    decision_id: UUID
    decision: Literal["approved", "rejected"]
    invoice_id: UUID
    amount: Decimal = Field(gt=Decimal("0"))
    org_id: UUID
    approver_id: UUID
    approval_token: str | None = Field(default=None, max_length=512)
    reason: str | None = Field(default=None, max_length=1000)
    idempotency_key: str | None = Field(default=None, max_length=256)
    job_id: UUID | None = None
    execution_id: UUID
    thread_id: UUID
    mode: ConversationChannel | None = None
    decided_at: str | None = None
    expires_at: int | None = None

    @model_validator(mode="after")
    def _validate_decision_token(self) -> HitlDecisionPayload:
        if self.decision == "approved":
            if not isinstance(self.approval_token, str) or not self.approval_token.strip():
                raise ValueError("approval_token is required when decision is 'approved'")
        return self


@dataclass(frozen=True)
class HitlDecisionOutcome:
    """Safe outcome returned to HTTP webhook and Redis Stream callers."""

    status: Literal["resumed", "duplicate"]
    decision_id: UUID
    execution_id: UUID
    decision: Literal["approved", "rejected"]


def parse_hitl_decision_stream_fields(fields: Mapping[Any, Any]) -> HitlDecisionPayload:
    """Parse and validate a `stream:hitl_decisions` entry payload."""
    raw_payload: Any = fields.get("payload") if "payload" in fields else fields.get(b"payload")
    if isinstance(raw_payload, bytes):
        raw_payload = raw_payload.decode("utf-8", errors="replace")
    if isinstance(raw_payload, str):
        try:
            decoded = json.loads(raw_payload)
        except json.JSONDecodeError as exc:
            raise HitlDecisionValidationError("Malformed HITL decision JSON payload") from exc
    elif isinstance(raw_payload, Mapping):
        decoded = dict(raw_payload)
    else:
        raise HitlDecisionValidationError("HITL decision stream entry missing payload")

    try:
        return HitlDecisionPayload.model_validate(decoded)
    except Exception as exc:
        raise HitlDecisionValidationError("Invalid HITL decision payload") from exc


def build_hitl_job_context_record(
    *,
    job_id: str,
    execution_id: str,
    thread_id: str,
    org_id: str,
    mode: ConversationChannel,
    invoice_id: str,
    amount: str,
) -> str:
    """Serialize non-secret job-to-execution HITL correlation metadata."""
    return json.dumps(
        {
            "job_id": job_id,
            "execution_id": execution_id,
            "thread_id": thread_id,
            "org_id": org_id,
            "mode": mode,
            "invoice_id": invoice_id,
            "amount": amount,
        },
        separators=(",", ":"),
    )


class HitlDecisionCoordinator:
    """Single shared HITL decision processor with durable cross-channel deduplication."""

    def __init__(
        self,
        *,
        transport: RedisStreamTransport,
        session_orchestrator: SessionTurnOrchestrator | None = None,
        job_processor: RedisChatJobProcessor | None = None,
        worker_id: str | None = None,
        lock_ttl_seconds: int = DEFAULT_HITL_LOCK_TTL_SECONDS,
        lock_renew_interval_seconds: float = 30.0,
        done_ttl_seconds: int = DEFAULT_HITL_DECISION_TTL_SECONDS,
        clock: Callable[[], float] = time.time,
        require_approval_expiry: bool = False,
    ) -> None:
        if session_orchestrator is None and job_processor is None:
            raise ValueError("Either session_orchestrator or job_processor must be provided.")
        self._transport = transport
        self._session_orchestrator = session_orchestrator
        self._job_processor = job_processor
        self._worker_id = worker_id or f"hitl-coord-{uuid4().hex[:8]}"
        self._lock_ttl_seconds = lock_ttl_seconds
        self._lock_renew_interval_seconds = min(
            lock_renew_interval_seconds,
            max(0.02, lock_ttl_seconds / 3.0),
        )
        self._done_ttl_seconds = done_ttl_seconds
        self._clock = clock
        self._require_approval_expiry = require_approval_expiry

    def _validate_approval_expiry(self, payload: HitlDecisionPayload) -> None:
        """Fail closed when an approved HITL decision has expired or lacks required expiry."""
        if payload.decision != "approved":
            return
        now = int(self._clock())
        has_expiry = False
        if payload.expires_at is not None:
            if isinstance(payload.expires_at, bool) or payload.expires_at <= 0:
                raise HitlDecisionValidationError("Invalid HITL approval expiry")
            if payload.expires_at <= now:
                raise HitlDecisionValidationError("HITL approval has expired")
            has_expiry = True

        if payload.approval_token:
            parts = payload.approval_token.strip().split(".")
            if len(parts) == 3 and parts[0].isdigit():
                token_expiry = int(parts[0])
                if token_expiry <= now:
                    raise HitlDecisionValidationError("HITL approval token has expired")
                has_expiry = True

        if not has_expiry and self._require_approval_expiry:
            raise HitlDecisionValidationError("HITL approval expiry is required")

    async def process_decision(self, payload: HitlDecisionPayload) -> HitlDecisionOutcome:
        """Validate correlation, deduplicate atomically, and resume paused execution once."""
        self._validate_approval_expiry(payload)
        decision_key = str(payload.decision_id)
        done_key = f"{HITL_DECISION_DONE_PREFIX}{decision_key}"
        exec_done_key = f"{HITL_EXEC_DONE_PREFIX}{payload.org_id}:{payload.execution_id}"
        lock_key = f"{HITL_DECISION_LOCK_PREFIX}{decision_key}"
        owner_token = f"{self._worker_id}:{uuid4().hex}"

        if await self._is_already_processed(
            done_key=done_key,
            exec_done_key=exec_done_key,
            job_id=payload.job_id,
        ):
            return HitlDecisionOutcome(
                status="duplicate",
                decision_id=payload.decision_id,
                execution_id=payload.execution_id,
                decision=payload.decision,
            )

        claimed = await self._transport.set_key_nx(
            lock_key,
            owner_token,
            ttl_seconds=self._lock_ttl_seconds,
        )
        if not claimed:
            if await self._is_already_processed(
                done_key=done_key,
                exec_done_key=exec_done_key,
                job_id=payload.job_id,
            ):
                return HitlDecisionOutcome(
                    status="duplicate",
                    decision_id=payload.decision_id,
                    execution_id=payload.execution_id,
                    decision=payload.decision,
                )
            raise HitlDecisionInProgressError("HITL decision is currently being processed")

        lease_lost = asyncio.Event()
        current_task = asyncio.current_task()
        heartbeat_task = asyncio.create_task(
            self._decision_heartbeat_loop(lock_key, owner_token, lease_lost, current_task)
        )
        try:
            # Double-check after acquiring lock to eliminate fast-race duplicates.
            if await self._is_already_processed(
                done_key=done_key,
                exec_done_key=exec_done_key,
                job_id=payload.job_id,
            ):
                return HitlDecisionOutcome(
                    status="duplicate",
                    decision_id=payload.decision_id,
                    execution_id=payload.execution_id,
                    decision=payload.decision,
                )

            effective_channel = await self._validate_job_correlation(payload)
            approver_context = TrustedUserContext(
                id=payload.approver_id,
                email="approver@internal.service",
                full_name="Authorized Approver",
                org_id=payload.org_id,
                customer_id=None,
                role="Approver",
                permissions=("refund.issue", "refund.approve"),
                authorized_kb_tiers=("public",),
            )
            approval_tok = (
                payload.approval_token.strip()
                if payload.decision == "approved" and payload.approval_token
                else None
            )

            try:
                if payload.job_id is not None and self._job_processor is not None:
                    await self._job_processor.resume_hitl_decision(
                        job_id=payload.job_id,
                        approver_context=approver_context,
                        conversation_id=str(payload.thread_id),
                        execution_id=payload.execution_id,
                        decision=payload.decision,
                        approval_token=approval_tok,
                        conversation_channel=effective_channel,
                    )
                elif self._session_orchestrator is not None:
                    await self._session_orchestrator.submit_refund_decision(
                        user_context=approver_context,
                        conversation_id=str(payload.thread_id),
                        execution_id=payload.execution_id,
                        decision=payload.decision,
                        approval_token=approval_tok,
                        conversation_channel=effective_channel,
                    )
                else:
                    raise RuntimeError("No HITL resume target configured")
            except ExecutionInProgressError as exc:
                raise HitlDecisionInProgressError(
                    "HITL execution is currently being resumed by an active worker"
                ) from exc
            except ExecutionTransitionError as exc:
                raise HitlCorrelationError(
                    "Execution is not awaiting HITL approval in the trusted scope"
                ) from exc

            done_record = json.dumps(
                {
                    "decision_id": decision_key,
                    "execution_id": str(payload.execution_id),
                    "decision": payload.decision,
                    "status": "completed",
                },
                separators=(",", ":"),
            )
            await self._transport.set_key(done_key, done_record, ttl_seconds=self._done_ttl_seconds)
            await self._transport.set_key(
                exec_done_key,
                done_record,
                ttl_seconds=self._done_ttl_seconds,
            )
            return HitlDecisionOutcome(
                status="resumed",
                decision_id=payload.decision_id,
                execution_id=payload.execution_id,
                decision=payload.decision,
            )
        except asyncio.CancelledError:
            if lease_lost.is_set():
                logger.warning("HITL decision lock lease lost (%s)", decision_key)
                raise HitlDecisionInProgressError(
                    "HITL decision lock lease was lost during processing"
                ) from None
            raise
        finally:
            heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat_task
            try:
                await self._transport.delete_key(lock_key, expected_value=owner_token)
            except Exception as exc:
                logger.warning("Failed releasing HITL decision lock (%s)", type(exc).__name__)

    async def _decision_heartbeat_loop(
        self,
        lock_key: str,
        owner_token: str,
        lease_lost: asyncio.Event,
        target_task: asyncio.Task[Any] | None,
    ) -> None:
        while True:
            await asyncio.sleep(self._lock_renew_interval_seconds)
            renewed = await self._transport.renew_key_lock(
                lock_key,
                owner_token,
                ttl_seconds=self._lock_ttl_seconds,
            )
            if not renewed:
                lease_lost.set()
                if target_task is not None and not target_task.done():
                    target_task.cancel()
                return

    async def _is_already_processed(
        self,
        *,
        done_key: str,
        exec_done_key: str,
        job_id: UUID | None,
    ) -> bool:
        if await self._transport.get_key(done_key) is not None:
            return True
        if await self._transport.get_key(exec_done_key) is not None:
            return True
        if job_id is not None and await self._transport.has_terminal_result(str(job_id)):
            return True
        return False

    async def validate_decision_correlation(
        self,
        payload: HitlDecisionValidatePayload | HitlDecisionPayload,
    ) -> ConversationChannel | None:
        """Verify HITL decision correlation without acquiring locks or mutating state."""
        return await self._validate_job_correlation(payload)

    async def _validate_job_correlation(
        self,
        payload: HitlDecisionValidatePayload | HitlDecisionPayload,
    ) -> ConversationChannel | None:
        if payload.job_id is None:
            return payload.mode

        raw_ctx = await self._transport.get_key(f"{HITL_JOB_CTX_PREFIX}{payload.job_id}")
        if raw_ctx is None:
            raise HitlCorrelationError("Unknown or expired HITL job correlation")

        try:
            job_ctx = json.loads(raw_ctx)
        except json.JSONDecodeError as exc:
            raise HitlCorrelationError("Corrupted HITL job correlation metadata") from exc

        if not isinstance(job_ctx, Mapping):
            raise HitlCorrelationError("Invalid HITL job correlation metadata")

        if job_ctx.get("org_id") != str(payload.org_id):
            raise HitlCorrelationError("Organization mismatch for HITL decision")
        if payload.execution_id is not None and job_ctx.get("execution_id") != str(
            payload.execution_id
        ):
            raise HitlCorrelationError("Execution mismatch for HITL decision")
        if payload.thread_id is not None and job_ctx.get("thread_id") != str(payload.thread_id):
            raise HitlCorrelationError("Thread mismatch for HITL decision")

        stored_invoice = job_ctx.get("invoice_id")
        if stored_invoice and stored_invoice != str(payload.invoice_id):
            raise HitlCorrelationError("Invoice mismatch for HITL decision")

        raw_amount = job_ctx.get("amount")
        if not isinstance(raw_amount, str) or not raw_amount.strip():
            raise HitlCorrelationError("Missing stored amount in HITL job correlation")
        try:
            stored_amount = Decimal(raw_amount.strip())
        except InvalidOperation as exc:
            raise HitlCorrelationError("Malformed stored amount in HITL job correlation") from exc
        if not stored_amount.is_finite() or stored_amount != payload.amount:
            raise HitlCorrelationError("Amount mismatch for HITL decision")

        stored_mode = job_ctx.get("mode")
        if payload.mode is not None and stored_mode is not None and stored_mode != payload.mode:
            raise HitlCorrelationError("Conversation mode mismatch for HITL decision")

        effective = payload.mode or stored_mode
        if effective in ("customer", "copilot"):
            return effective  # type: ignore[return-value]
        return None
