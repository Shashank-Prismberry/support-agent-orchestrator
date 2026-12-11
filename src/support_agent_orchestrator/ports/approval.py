"""Application-owned port for Backend HITL refund approval token issuance."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol, runtime_checkable
from uuid import UUID


@dataclass(frozen=True)
class ApprovedRefundToken:
    """Backend-issued single-use approval token (never persisted in checkpoints or logs)."""

    invoice_id: UUID
    amount: Decimal
    approval_token: str
    expires_at: int


@runtime_checkable
class RefundApprovalClient(Protocol):
    """Port for requesting an Org_Admin approval token from Backend."""

    async def approve_refund(
        self,
        *,
        invoice_id: UUID,
        amount: Decimal,
        auth_token: str,
    ) -> ApprovedRefundToken: ...
