"""Production HTTP adapters for Backend /auth/me and /invoices/{id}/approve-refund."""

from __future__ import annotations

import logging
from decimal import Decimal
from uuid import UUID

import httpx

from support_agent_orchestrator.application.ingress import (
    AuthenticationRequiredError,
    BackendUnavailableError,
    IdentityResolutionError,
    identity_context_from_auth_me,
)
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.ports.approval import ApprovedRefundToken, RefundApprovalClient
from support_agent_orchestrator.ports.identity import IdentityResolver

logger = logging.getLogger(__name__)


class BackendAuthorizationError(RuntimeError):
    """Raised when Backend denies permission (403 FORBIDDEN)."""


class BackendNotFoundError(RuntimeError):
    """Raised when a Backend resource is missing or cross-tenant (404 NOT_FOUND)."""


class BackendValidationError(ValueError):
    """Raised when Backend rejects request parameters (400/422)."""


def create_backend_http_client(settings: Settings) -> httpx.AsyncClient:
    """Create a pooled async HTTP client configured for Backend REST APIs."""
    return httpx.AsyncClient(
        base_url=settings.backend_base_url,
        timeout=httpx.Timeout(settings.backend_timeout_seconds),
    )


def _normalize_token(token: str) -> str:
    if not isinstance(token, str) or not token.strip():
        raise AuthenticationRequiredError("A Bearer credential is required")
    raw = token.strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw or any(ch.isspace() for ch in raw):
        raise AuthenticationRequiredError("A Bearer credential is required")
    return raw


class HttpIdentityResolver(IdentityResolver):
    """Resolve authoritative TrustedUserContext via Backend GET /auth/me."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._client = http_client

    async def resolve(self, access_token: str) -> TrustedUserContext:
        raw_token = _normalize_token(access_token)
        try:
            response = await self._client.get(
                "/auth/me",
                headers={"Authorization": f"Bearer {raw_token}"},
            )
        except httpx.TimeoutException as exc:
            logger.warning("Backend /auth/me request timed out (%s)", type(exc).__name__)
            raise BackendUnavailableError("Identity service timed out") from None
        except httpx.HTTPError as exc:
            logger.warning("Backend /auth/me transport failure (%s)", type(exc).__name__)
            raise BackendUnavailableError("Identity service is unavailable") from None

        if response.status_code == 401:
            raise AuthenticationRequiredError("Invalid or expired authentication token")
        if response.status_code == 403:
            raise IdentityResolutionError("The caller identity is not permitted")
        if response.status_code >= 500:
            raise BackendUnavailableError("Identity service returned a server error")
        if response.status_code != 200:
            raise IdentityResolutionError("The caller identity could not be resolved")

        try:
            payload = response.json()
        except ValueError:
            raise IdentityResolutionError("Identity service returned invalid JSON") from None
        return identity_context_from_auth_me(payload)


class HttpRefundApprovalClient(RefundApprovalClient):
    """Request single-use HITL refund approval tokens via Backend /approve-refund."""

    def __init__(self, http_client: httpx.AsyncClient) -> None:
        self._client = http_client

    async def approve_refund(
        self,
        *,
        invoice_id: UUID,
        amount: Decimal,
        auth_token: str,
    ) -> ApprovedRefundToken:
        raw_token = _normalize_token(auth_token)
        quantized = amount.quantize(Decimal("0.01"))
        try:
            response = await self._client.post(
                f"/invoices/{invoice_id}/approve-refund",
                json={"amount": f"{quantized}"},
                headers={"Authorization": f"Bearer {raw_token}"},
            )
        except httpx.TimeoutException as exc:
            logger.warning("Backend approve-refund timed out (%s)", type(exc).__name__)
            raise BackendUnavailableError("Approval service timed out") from None
        except httpx.HTTPError as exc:
            logger.warning("Backend approve-refund transport failure (%s)", type(exc).__name__)
            raise BackendUnavailableError("Approval service is unavailable") from None

        if response.status_code == 401:
            raise AuthenticationRequiredError("Invalid or expired authentication token")
        if response.status_code == 403:
            raise BackendAuthorizationError("Caller is not authorized to approve refunds")
        if response.status_code == 404:
            raise BackendNotFoundError("Invoice not found")
        if response.status_code in (400, 422):
            raise BackendValidationError("Refund approval request was rejected by Backend")
        if response.status_code >= 500:
            raise BackendUnavailableError("Approval service returned a server error")
        if response.status_code != 200:
            raise BackendUnavailableError("Unexpected response from approval service")

        try:
            payload = response.json()
            token_str = payload["approval_token"]
            expires_at = int(payload["expires_at"])
            resp_invoice_id = UUID(str(payload["invoice_id"]))
            resp_amount = Decimal(str(payload["amount"])).quantize(Decimal("0.01"))
        except (KeyError, TypeError, ValueError):
            raise BackendUnavailableError("Approval service returned malformed payload") from None

        if not isinstance(token_str, str) or not token_str.strip():
            raise BackendUnavailableError("Approval service returned empty approval_token")
        if resp_invoice_id != invoice_id or resp_amount != quantized:
            raise BackendValidationError("Approval response did not match requested invoice/amount")

        return ApprovedRefundToken(
            invoice_id=resp_invoice_id,
            amount=resp_amount,
            approval_token=token_str.strip(),
            expires_at=expires_at,
        )
