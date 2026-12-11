"""Domain contracts for AGT-3.1 Human-in-the-Loop (HITL) refund approval."""

from __future__ import annotations

from decimal import Decimal
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

REFUND_APPROVAL_THRESHOLD = Decimal("100.00")


class PendingRefundApproval(BaseModel):
    """Non-sensitive pending refund approval metadata safe for checkpoints and UI."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    invoice_id: UUID
    amount: Decimal
    reason: str = Field(min_length=3, max_length=500)
    idempotency_key: str = Field(min_length=8, max_length=200)

    @field_validator("amount")
    @classmethod
    def _validate_amount(cls, value: Decimal) -> Decimal:
        if not value.is_finite() or value <= REFUND_APPROVAL_THRESHOLD:
            raise ValueError("Pending approval amount must be finite and greater than $100.00")
        return value.quantize(Decimal("0.01"))


class RefundApprovalDecision(BaseModel):
    """Trusted human decision submitted to resume an interrupted refund workflow."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: Literal["approved", "rejected"]
    approver_user_id: UUID | None = None
