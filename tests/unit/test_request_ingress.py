"""Request-scoped authentication ingress tests (no live Backend calls).

The HTTP transport and the Backend ``/auth/me`` client are not implemented in this
repository; these tests exercise the in-process lifecycle and the payload mapping that
the adapter boundary depends on, using deterministic fakes only.
"""

from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

import pytest
from langchain_core.messages import HumanMessage

from support_agent_orchestrator.application.ingress import (
    AuthenticatedRequestService,
    AuthenticationRequiredError,
    IdentityResolutionError,
    extract_bearer_token,
    identity_context_from_auth_me,
)
from support_agent_orchestrator.application.specialist_executor import get_request_auth_token
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.ports.identity import IdentityResolver

AUTH_ME_PAYLOAD: dict[str, Any] = {
    "id": "aaaaaaa1-1111-1111-1111-111111111111",
    "user_id": "aaaaaaa1-1111-1111-1111-111111111111",
    "email": "alice@orga.com",
    "full_name": "Alice Admin",
    "org_id": "11111111-1111-1111-1111-111111111111",
    "customer_id": None,
    "role": "Org_Admin",
    "permissions": ["*"],
    "authorized_kb_tiers": ["public", "internal_staff", "admin_only"],
}


class _FakeIdentityResolver:
    def __init__(self, *, context: Any = None, exc: BaseException | None = None) -> None:
        self.tokens: list[str] = []
        self._context = context
        self._exc = exc

    async def resolve(self, access_token: str) -> Any:
        self.tokens.append(access_token)
        if self._exc is not None:
            raise self._exc
        return self._context


class _FakeGraph:
    def __init__(self, *, exc: BaseException | None = None, hang: bool = False) -> None:
        self.inputs: list[Any] = []
        self.tokens: list[str | None] = []
        self._exc = exc
        self._hang = hang

    async def ainvoke(self, graph_input: Any) -> Any:
        self.inputs.append(graph_input)
        self.tokens.append(get_request_auth_token())
        if self._hang:
            await asyncio.Event().wait()
        if self._exc is not None:
            raise self._exc
        return WorkflowResult(state=graph_input.to_state(), disposition="conversational")


def _context() -> TrustedUserContext:
    return identity_context_from_auth_me(AUTH_ME_PAYLOAD)


def _service(
    *,
    resolver: _FakeIdentityResolver | None = None,
    graph: _FakeGraph | None = None,
) -> AuthenticatedRequestService:
    return AuthenticatedRequestService(
        identity_resolver=resolver or _FakeIdentityResolver(context=_context()),
        graph=graph or _FakeGraph(),
    )


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("Bearer abc.def.ghi", "abc.def.ghi"),
        ("bearer   abc.def.ghi  ", "abc.def.ghi"),
        ("  Bearer abc", "abc"),
    ],
)
def test_extract_bearer_token_accepts_usable_headers(header: str, expected: str) -> None:
    assert extract_bearer_token(header) == expected


@pytest.mark.parametrize(
    "header",
    [None, "", "   ", "Basic abc", "Bearer", "Bearer ", "Bearer a b", "Token abc"],
)
def test_extract_bearer_token_fails_closed(header: str | None) -> None:
    with pytest.raises(AuthenticationRequiredError):
        extract_bearer_token(header)


async def test_successful_request_binds_then_clears_the_credential() -> None:
    context = _context()
    resolver = _FakeIdentityResolver(context=context)
    graph = _FakeGraph()
    service = _service(resolver=resolver, graph=graph)

    result = await service.handle(
        authorization="Bearer jwt-alice",
        messages=[HumanMessage(content="Check my ticket")],
    )

    assert isinstance(result, WorkflowResult)
    assert resolver.tokens == ["jwt-alice"]
    assert graph.tokens == ["jwt-alice"]
    assert get_request_auth_token() is None

    state = graph.inputs[0].to_state()
    assert state["user_context"] == context
    assert "jwt-alice" not in str(state)


async def test_credential_is_cleared_when_the_graph_fails() -> None:
    graph = _FakeGraph(exc=RuntimeError("graph exploded"))
    service = _service(graph=graph)

    with pytest.raises(RuntimeError, match="graph exploded"):
        await service.handle(
            authorization="Bearer jwt-alice",
            messages=[HumanMessage(content="Check my ticket")],
        )

    assert get_request_auth_token() is None


async def test_credential_is_cleared_when_the_request_is_cancelled() -> None:
    graph = _FakeGraph(hang=True)
    service = _service(graph=graph)

    invocation = asyncio.create_task(
        service.handle(
            authorization="Bearer jwt-cancel",
            messages=[HumanMessage(content="Check my ticket")],
        )
    )
    for _ in range(200):
        if graph.tokens:
            break
        await asyncio.sleep(0)
    assert graph.tokens == ["jwt-cancel"]

    invocation.cancel()
    with pytest.raises(asyncio.CancelledError):
        await invocation

    assert get_request_auth_token() is None


async def test_identity_rejection_fails_closed_without_invoking_the_graph() -> None:
    resolver = _FakeIdentityResolver(exc=RuntimeError("backend 401 secret-xyz"))
    graph = _FakeGraph()
    service = _service(resolver=resolver, graph=graph)

    with pytest.raises(IdentityResolutionError) as exc_info:
        await service.handle(
            authorization="Bearer jwt-bob",
            messages=[HumanMessage(content="Check my ticket")],
        )

    assert graph.inputs == []
    assert "secret-xyz" not in str(exc_info.value)
    assert get_request_auth_token() is None


async def test_non_context_resolution_result_is_rejected() -> None:
    resolver = _FakeIdentityResolver(context={"id": "not-a-trusted-context"})
    graph = _FakeGraph()
    service = _service(resolver=resolver, graph=graph)

    with pytest.raises(IdentityResolutionError):
        await service.handle(
            authorization="Bearer jwt-bob",
            messages=[HumanMessage(content="Check my ticket")],
        )

    assert graph.inputs == []


async def test_missing_credential_never_reaches_identity_resolution() -> None:
    resolver = _FakeIdentityResolver(context=_context())
    service = _service(resolver=resolver)

    with pytest.raises(AuthenticationRequiredError):
        await service.handle(authorization=None, messages=[HumanMessage(content="Hi")])

    assert resolver.tokens == []


async def test_concurrent_requests_keep_credentials_isolated() -> None:
    graph = _FakeGraph()
    service = _service(graph=graph)

    await asyncio.gather(
        *[
            service.handle(
                authorization=f"Bearer jwt-{index}",
                messages=[HumanMessage(content=f"request {index}")],
            )
            for index in range(3)
        ]
    )

    assert sorted(token for token in graph.tokens if token is not None) == [
        "jwt-0",
        "jwt-1",
        "jwt-2",
    ]
    assert get_request_auth_token() is None


def test_fake_resolver_satisfies_the_identity_port() -> None:
    assert isinstance(_FakeIdentityResolver(context=_context()), IdentityResolver)


def test_identity_mapping_ignores_the_duplicate_user_id_field() -> None:
    context = identity_context_from_auth_me(AUTH_ME_PAYLOAD)

    assert context.id == UUID("aaaaaaa1-1111-1111-1111-111111111111")
    assert context.org_id == UUID("11111111-1111-1111-1111-111111111111")
    assert context.email == "alice@orga.com"
    assert context.full_name == "Alice Admin"
    assert context.role == "Org_Admin"
    assert context.customer_id is None
    assert context.permissions == ("*",)
    assert context.authorized_kb_tiers == ("public", "internal_staff", "admin_only")


@pytest.mark.parametrize(
    "missing",
    [
        "id",
        "email",
        "full_name",
        "org_id",
        "role",
        "permissions",
        "authorized_kb_tiers",
    ],
)
def test_identity_mapping_requires_every_contract_field(missing: str) -> None:
    payload = {key: value for key, value in AUTH_ME_PAYLOAD.items() if key != missing}

    with pytest.raises(IdentityResolutionError):
        identity_context_from_auth_me(payload)


@pytest.mark.parametrize(
    "override",
    [
        {"id": "not-a-uuid"},
        {"org_id": "not-a-uuid"},
        {"permissions": "ticket.read:org"},
        {"authorized_kb_tiers": None},
        {"email": 42},
    ],
)
def test_identity_mapping_rejects_invalid_payloads(override: dict[str, Any]) -> None:
    payload = {**AUTH_ME_PAYLOAD, **override}

    with pytest.raises(IdentityResolutionError):
        identity_context_from_auth_me(payload)
