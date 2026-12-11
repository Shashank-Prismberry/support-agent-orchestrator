"""MCP and routing error-boundary tests.

Verifies that the application layer depends on application-owned error contracts, that
adapters translate transport failures into them, and that unexpected programming errors
stay contained and observable without leaking provider detail.
"""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID

import pytest

from support_agent_orchestrator.application.specialist_executor import (
    SpecialistTaskDispatcher,
)
from support_agent_orchestrator.application.supervisor import (
    SupervisorRoutingError as ApplicationSupervisorRoutingError,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.infrastructure.adapters.mcp_client import ProductionMCPClient
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import MockMCPClient
from support_agent_orchestrator.infrastructure.adapters.supervisor_router import (
    LangChainSupervisorRouter,
)
from support_agent_orchestrator.ports.execution import SpecialistTaskRequest
from support_agent_orchestrator.ports.mcp import (
    MCPClientError,
    MCPConnectionError,
    MCPProtocolError,
    MCPToolClient,
    MCPToolNotFoundError,
)
from support_agent_orchestrator.ports.routing import (
    RoutingInput,
    RoutingMessage,
    SupervisorRoutingError,
)


class _ExplodingTransport:
    """MCP transport double that fails while a tool call is in flight."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    async def __aenter__(self) -> _ExplodingTransport:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        return None

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> Any:
        raise self._exc


class _FailingToolClient:
    """MCP tool client double raising an arbitrary exception from call_tool."""

    def __init__(self, exc: BaseException) -> None:
        self._exc = exc

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> Any:
        raise self._exc


class _FailingRouterModel:
    """Chat-model double whose structured routing always fails."""

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FailingRouterModel:
        return self

    async def ainvoke(self, messages: Any, config: Any = None, **kwargs: Any) -> Any:
        raise RuntimeError("routing provider failure zdump-marker")


def _sample_user_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=UUID("11111111-1111-1111-1111-111111111111"),
        org_id=UUID("22222222-2222-2222-2222-222222222222"),
        customer_id=UUID("33333333-3333-3333-3333-333333333333"),
        role="customer",
        permissions=("ticket.read:own",),
        authorized_kb_tiers=("public",),
    )


def _task_request(*, user_context: TrustedUserContext | None = None) -> SpecialistTaskRequest:
    return SpecialistTaskRequest(
        task_id="task_1",
        specialist="triage",
        objective="Retrieve the ticket",
        expected_outputs=("Ticket",),
        user_context=user_context,
    )


def test_mcp_errors_are_owned_by_the_application_port() -> None:
    for error_type in (
        MCPClientError,
        MCPConnectionError,
        MCPToolNotFoundError,
        MCPProtocolError,
    ):
        assert error_type.__module__ == "support_agent_orchestrator.ports.mcp"

    assert issubclass(MCPConnectionError, MCPClientError)
    assert issubclass(MCPToolNotFoundError, MCPClientError)
    assert issubclass(MCPProtocolError, MCPClientError)
    assert MCPConnectionError("down").code == "MCP_UNAVAILABLE"
    assert MCPToolNotFoundError("missing").code == "NOT_FOUND"
    assert MCPProtocolError("bad").code == "MCP_PROTOCOL_ERROR"


def test_production_client_satisfies_the_mcp_tool_client_port() -> None:
    assert isinstance(ProductionMCPClient(client=MockMCPClient()), MCPToolClient)


async def test_unconnected_client_fails_with_application_owned_error() -> None:
    client = ProductionMCPClient(client=MockMCPClient())

    with pytest.raises(MCPConnectionError) as exc_info:
        await client.call_tool(
            "get_ticket_details",
            {"ticket_id": "TCK-1"},
            user_context=_sample_user_context(),
        )

    assert exc_info.value.code == "MCP_UNAVAILABLE"


async def test_missing_user_context_fails_closed() -> None:
    async with ProductionMCPClient(client=MockMCPClient()) as client:
        with pytest.raises(MCPClientError) as exc_info:
            await client.call_tool(
                "get_ticket_details",
                {"ticket_id": "TCK-1"},
                user_context=None,  # type: ignore[arg-type]
            )

    assert exc_info.value.code == "UNAUTHORIZED"


async def test_transport_failure_is_translated_without_leaking_details() -> None:
    secret = "gsk_transport_secret_marker"
    client = ProductionMCPClient(client=_ExplodingTransport(RuntimeError(secret)))
    await client.connect()

    with pytest.raises(MCPProtocolError) as exc_info:
        await client.call_tool(
            "get_ticket_details",
            {"ticket_id": "TCK-1"},
            user_context=_sample_user_context(),
        )

    assert exc_info.value.code == "MCP_PROTOCOL_ERROR"
    assert secret not in str(exc_info.value)
    assert secret not in repr(exc_info.value.details)


async def test_unknown_tool_is_rejected_after_discovery() -> None:
    async with ProductionMCPClient(client=MockMCPClient()) as client:
        await client.discover_tools()
        with pytest.raises(MCPToolNotFoundError) as exc_info:
            await client.call_tool(
                "delete_everything",
                {},
                user_context=_sample_user_context(),
            )

    assert exc_info.value.code == "NOT_FOUND"


async def test_dispatcher_preserves_application_error_codes() -> None:
    dispatcher = SpecialistTaskDispatcher(
        mcp_client=_FailingToolClient(MCPConnectionError("MCP transport is unavailable"))
    )

    result = await dispatcher.execute_tool_decision(
        _task_request(user_context=_sample_user_context()),
        "get_ticket_details",
        {"ticket_id": "TCK-1"},
    )

    assert result.status == "failed"
    assert result.safe_error_code == "MCP_UNAVAILABLE"
    assert result.evidence == ()


async def test_unexpected_failure_is_contained_and_logged(caplog: pytest.LogCaptureFixture) -> None:
    dispatcher = SpecialistTaskDispatcher(
        mcp_client=_FailingToolClient(ZeroDivisionError("boom-marker"))
    )

    with caplog.at_level(logging.WARNING):
        result = await dispatcher.execute_tool_decision(
            _task_request(user_context=_sample_user_context()),
            "get_ticket_details",
            {"ticket_id": "TCK-1"},
        )

    assert result.status == "failed"
    assert result.safe_error_code == "PROVIDER_FAILURE"
    assert "boom-marker" not in result.summary
    assert "ZeroDivisionError" in caplog.text


def test_supervisor_routing_error_is_owned_by_the_routing_port() -> None:
    assert ApplicationSupervisorRoutingError is SupervisorRoutingError
    assert SupervisorRoutingError.__module__ == "support_agent_orchestrator.ports.routing"


async def test_router_adapter_raises_the_port_error_without_provider_detail() -> None:
    router = LangChainSupervisorRouter(chat_model=_FailingRouterModel())  # type: ignore[arg-type]

    with pytest.raises(SupervisorRoutingError) as exc_info:
        await router.route(
            RoutingInput(messages=(RoutingMessage(role="human", content="Check my ticket"),))
        )

    assert "zdump-marker" not in str(exc_info.value)
