"""Pydantic HTTP request/response schemas and Contract v3.0 error envelope."""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class ErrorBody(BaseModel):
    """Standardized error detail matching docs/CONTRACTS.md §3.A."""

    code: str
    message: str
    details: Any = None


class ErrorEnvelope(BaseModel):
    """Top-level error envelope matching docs/CONTRACTS.md §3.A."""

    error: ErrorBody


class HealthResponse(BaseModel):
    """Liveness or readiness probe response."""

    status: str


class SessionTurnRequest(BaseModel):
    """Inbound customer message submission for a conversation turn."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(min_length=1, max_length=200)
    request_id: str = Field(min_length=1, max_length=200)
    message: str = Field(min_length=1, max_length=4000)


class PendingApprovalSummary(BaseModel):
    """Non-sensitive pending refund approval metadata."""

    model_config = ConfigDict(extra="forbid")

    invoice_id: str
    amount: str
    reason: str
    idempotency_key: str


class SessionTurnResponse(BaseModel):
    """Safe customer-facing outcome for a session turn or approval decision."""

    model_config = ConfigDict(extra="forbid")

    outcome: str
    execution_id: UUID | None = None
    response_text: str | None = None
    disposition: str | None = None
    pending_approval: PendingApprovalSummary | None = None


class RefundDecisionRequest(BaseModel):
    """Authorized human decision for a pending HITL refund approval."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: str = Field(min_length=1, max_length=200)
    decision: Literal["approved", "rejected"]
    approval_token: str | None = Field(default=None, min_length=1, max_length=512)


class ExecutionStatusResponse(BaseModel):
    """Scoped execution status without internal checkpoints or lease tokens."""

    model_config = ConfigDict(extra="forbid")

    execution_id: UUID
    status: str
    response_text: str | None = None


class InternalHitlDecisionResponse(BaseModel):
    """Safe response returned to Backend for HMAC-authenticated HITL decision callbacks."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["resumed", "duplicate"]
    decision_id: UUID
    execution_id: UUID
    decision: Literal["approved", "rejected"]
