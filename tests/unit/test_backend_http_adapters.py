"""Unit tests for HttpIdentityResolver, HttpRefundApprovalClient, and Backend settings."""

from __future__ import annotations

from decimal import Decimal
from uuid import UUID

import httpx
import pytest

from support_agent_orchestrator.application.ingress import (
    AuthenticationRequiredError,
    IdentityResolutionError,
)
from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.infrastructure.adapters.backend_client import (
    BackendAuthorizationError,
    BackendNotFoundError,
    BackendUnavailableError,
    BackendValidationError,
    HttpIdentityResolver,
    HttpRefundApprovalClient,
)

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
ALICE_ID = UUID("aaaaaaa1-1111-1111-1111-111111111111")
INVOICE_ID = UUID("769a2504-7c6c-5950-88f9-6382cfeafd12")


def _auth_me_payload() -> dict[str, object]:
    return {
        "id": str(ALICE_ID),
        "user_id": str(ALICE_ID),
        "email": "alice@orga.com",
        "full_name": "Alice Admin",
        "org_id": str(ORG_A),
        "customer_id": None,
        "role": "Org_Admin",
        "permissions": ["*"],
        "authorized_kb_tiers": ["public", "internal_staff", "admin_only"],
    }


def test_settings_validates_backend_base_url() -> None:
    s = Settings(
        database_url="postgresql+asyncpg://u:p@localhost:5433/orchestrator_db",
        backend_base_url="http://localhost:8000/api/v1/",
    )
    assert s.backend_base_url == "http://localhost:8000/api/v1"

    with pytest.raises(ValueError, match="BACKEND_BASE_URL"):
        Settings(
            database_url="postgresql+asyncpg://u:p@localhost:5433/orchestrator_db",
            backend_base_url="ftp://invalid",
        )


async def test_http_identity_resolver_success_and_error_mapping() -> None:
    seen_headers: list[str] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        seen_headers.append(request.headers["Authorization"])
        if request.headers["Authorization"] == "Bearer valid-jwt":
            return httpx.Response(200, json=_auth_me_payload())
        if request.headers["Authorization"] == "Bearer expired-jwt":
            return httpx.Response(401, json={"detail": "Expired"})
        if request.headers["Authorization"] == "Bearer forbidden-jwt":
            return httpx.Response(403, json={"detail": "Forbidden"})
        if request.headers["Authorization"] == "Bearer timeout-jwt":
            raise httpx.ReadTimeout("timed out")
        return httpx.Response(503, json={"detail": "Down"})

    async with httpx.AsyncClient(
        base_url="http://backend.test/api/v1",
        transport=httpx.MockTransport(_handler),
    ) as client:
        resolver = HttpIdentityResolver(client)

        ctx = await resolver.resolve("valid-jwt")
        assert ctx.id == ALICE_ID
        assert ctx.org_id == ORG_A
        assert ctx.role == "Org_Admin"
        assert seen_headers[0] == "Bearer valid-jwt"

        with pytest.raises(AuthenticationRequiredError):
            await resolver.resolve("")
        with pytest.raises(AuthenticationRequiredError):
            await resolver.resolve("expired-jwt")
        with pytest.raises(IdentityResolutionError):
            await resolver.resolve("forbidden-jwt")
        with pytest.raises(BackendUnavailableError):
            await resolver.resolve("timeout-jwt")
        with pytest.raises(BackendUnavailableError):
            await resolver.resolve("server-err-jwt")


async def test_http_refund_approval_client_success_and_error_mapping() -> None:
    def _handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == f"/api/v1/invoices/{INVOICE_ID}/approve-refund"
        auth = request.headers["Authorization"]
        if auth == "Bearer alice-jwt":
            return httpx.Response(
                200,
                json={
                    "invoice_id": str(INVOICE_ID),
                    "amount": "250.00",
                    "approval_token": "1893456000.aaaaaaa1.hmacsig",
                    "expires_at": 1893456000,
                },
            )
        if auth == "Bearer charlie-jwt":
            return httpx.Response(403, json={"detail": "Forbidden"})
        if auth == "Bearer dave-jwt":
            return httpx.Response(404, json={"detail": "Invoice not found"})
        if auth == "Bearer bad-amt-jwt":
            return httpx.Response(400, json={"detail": "Exceeds balance"})
        if auth == "Bearer expired-jwt":
            return httpx.Response(401, json={"detail": "Unauthorized"})
        if auth == "Bearer mismatch-jwt":
            return httpx.Response(
                200,
                json={
                    "invoice_id": str(INVOICE_ID),
                    "amount": "100.00",
                    "approval_token": "tok",
                    "expires_at": 1893456000,
                },
            )
        raise httpx.ConnectError("unreachable")

    async with httpx.AsyncClient(
        base_url="http://backend.test/api/v1",
        transport=httpx.MockTransport(_handler),
    ) as client:
        approval_client = HttpRefundApprovalClient(client)

        tok = await approval_client.approve_refund(
            invoice_id=INVOICE_ID,
            amount=Decimal("250"),
            auth_token="alice-jwt",
        )
        assert tok.invoice_id == INVOICE_ID
        assert tok.amount == Decimal("250.00")
        assert tok.approval_token == "1893456000.aaaaaaa1.hmacsig"

        with pytest.raises(BackendAuthorizationError):
            await approval_client.approve_refund(
                invoice_id=INVOICE_ID, amount=Decimal("250.00"), auth_token="charlie-jwt"
            )
        with pytest.raises(BackendNotFoundError):
            await approval_client.approve_refund(
                invoice_id=INVOICE_ID, amount=Decimal("250.00"), auth_token="dave-jwt"
            )
        with pytest.raises(BackendValidationError):
            await approval_client.approve_refund(
                invoice_id=INVOICE_ID, amount=Decimal("250.00"), auth_token="bad-amt-jwt"
            )
        with pytest.raises(AuthenticationRequiredError):
            await approval_client.approve_refund(
                invoice_id=INVOICE_ID, amount=Decimal("250.00"), auth_token="expired-jwt"
            )
        with pytest.raises(BackendValidationError):
            await approval_client.approve_refund(
                invoice_id=INVOICE_ID, amount=Decimal("250.00"), auth_token="mismatch-jwt"
            )
        with pytest.raises(BackendUnavailableError):
            await approval_client.approve_refund(
                invoice_id=INVOICE_ID, amount=Decimal("250.00"), auth_token="down-jwt"
            )
