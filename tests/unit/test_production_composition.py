"""Focused unit tests for the production composition root and MCP lifecycle."""

from typing import Any
from unittest.mock import MagicMock

import pytest

from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.graph.production import (
    build_production_orchestration_graph,
    production_orchestration_lifespan,
)
from support_agent_orchestrator.graph.workflow import OrchestrationGraph
from support_agent_orchestrator.infrastructure.adapters.llm import ChatModelFactory
from support_agent_orchestrator.infrastructure.adapters.mcp_client import MCPConnectionError

pytestmark = pytest.mark.asyncio


class _FakeStructuredModel:
    def __init__(self, response: Any = None) -> None:
        self._response = response

    async def ainvoke(self, messages: Any) -> Any:
        return self._response


class _FakeChatModel:
    def __init__(self) -> None:
        self.structured_calls: int = 0

    def with_structured_output(self, schema: Any, **kwargs: Any) -> _FakeStructuredModel:
        self.structured_calls += 1
        return _FakeStructuredModel()


class _FakeMCPClient:
    def __init__(
        self,
        *,
        connect_exc: BaseException | None = None,
        close_exc: BaseException | None = None,
    ) -> None:
        self.enter_count = 0
        self.exit_count = 0
        self.discover_count = 0
        self._connect_exc = connect_exc
        self._close_exc = close_exc

    async def __aenter__(self) -> "_FakeMCPClient":
        self.enter_count += 1
        if self._connect_exc is not None:
            raise self._connect_exc
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.exit_count += 1
        if self._close_exc is not None:
            raise self._close_exc

    async def discover_tools(self) -> list[Any]:
        self.discover_count += 1
        return []


async def test_build_production_graph_reuses_single_model_factory() -> None:
    """build_production_orchestration_graph creates one shared model via ChatModelFactory."""
    fake_model = _FakeChatModel()
    factory = MagicMock(spec=ChatModelFactory)
    factory.create_chat_model.return_value = fake_model

    graph = build_production_orchestration_graph(
        model_factory=factory,
        mcp_client=_FakeMCPClient(),
    )
    assert isinstance(graph, OrchestrationGraph)
    factory.create_chat_model.assert_called_once()
    assert set(AgentState.__annotations__.keys()) == {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }


async def test_production_lifespan_opens_reuses_and_closes_mcp_client() -> None:
    """production_orchestration_lifespan opens MCP on enter and closes it on exit."""
    fake_model = _FakeChatModel()
    mcp = _FakeMCPClient()

    async with production_orchestration_lifespan(
        chat_model=fake_model,  # type: ignore[arg-type]
        mcp_client=mcp,  # type: ignore[arg-type]
        enable_checkpointing=False,
    ) as graph:
        assert isinstance(graph, OrchestrationGraph)
        assert mcp.enter_count == 1
        assert mcp.discover_count == 1
        assert mcp.exit_count == 0

    assert mcp.enter_count == 1
    assert mcp.exit_count == 1

    # Repeated startup/shutdown works cleanly
    async with production_orchestration_lifespan(
        chat_model=fake_model,  # type: ignore[arg-type]
        mcp_client=mcp,  # type: ignore[arg-type]
        enable_checkpointing=False,
    ):
        assert mcp.enter_count == 2
    assert mcp.exit_count == 2


async def test_production_lifespan_propagates_startup_and_shutdown_errors() -> None:
    """Startup and shutdown failures propagate clearly without being swallowed."""
    failing_start = _FakeMCPClient(connect_exc=MCPConnectionError("cannot connect"))
    with pytest.raises(MCPConnectionError, match="cannot connect"):
        async with production_orchestration_lifespan(
            chat_model=_FakeChatModel(),  # type: ignore[arg-type]
            mcp_client=failing_start,  # type: ignore[arg-type]
            enable_checkpointing=False,
        ):
            pass

    failing_close = _FakeMCPClient(close_exc=RuntimeError("close failed"))
    with pytest.raises(RuntimeError, match="close failed"):
        async with production_orchestration_lifespan(
            chat_model=_FakeChatModel(),  # type: ignore[arg-type]
            mcp_client=failing_close,  # type: ignore[arg-type]
            enable_checkpointing=False,
        ):
            pass
    assert failing_close.exit_count == 1


async def test_build_production_request_service_wires_session_orchestration() -> None:
    """build_production_request_service wires Postgres acceptance, memory repo, and ingress."""
    from uuid import UUID

    from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
    from support_agent_orchestrator.application.ingress import AuthenticatedRequestService
    from support_agent_orchestrator.application.session_orchestration import (
        SessionOrchestrationService,
        SessionTurnResult,
    )
    from support_agent_orchestrator.domain.context import TrustedUserContext
    from support_agent_orchestrator.graph.production import build_production_request_service
    from support_agent_orchestrator.infrastructure.memory import PostgresSessionMemoryRepository

    class _FakeIdentityResolver:
        async def resolve(self, token: str) -> TrustedUserContext:
            return TrustedUserContext(
                id=UUID("bbbbbbb1-1111-1111-1111-111111111111"),
                email="bob@orga.com",
                full_name="Bob Agent",
                org_id=UUID("11111111-1111-1111-1111-111111111111"),
                customer_id=None,
                role="Support_Agent",
                permissions=("ticket.read:org",),
                authorized_kb_tiers=("public",),
            )

    class _FakeGraph:
        async def ainvoke(self, graph_input: object) -> object:
            raise AssertionError("Not called directly")

    svc = build_production_request_service(
        identity_resolver=_FakeIdentityResolver(),
        graph=_FakeGraph(),  # type: ignore[arg-type]
        session_factory=object(),  # type: ignore[arg-type]
    )
    assert isinstance(svc, AuthenticatedRequestService)
    assert isinstance(svc._session_orchestrator, SessionOrchestrationService)
    assert isinstance(svc._session_orchestrator._memory, PostgresSessionMemoryRepository)
    assert isinstance(svc._session_orchestrator._context_assembler, ContextAssemblyService)
    assert svc._session_orchestrator._context_assembler._memory is svc._session_orchestrator._memory
    assert isinstance(svc._session_orchestrator._context_assembler, ContextAssemblyService)
    assert (
        svc._session_orchestrator._context_assembler._memory is svc._session_orchestrator._memory
    )

    recorded: list[tuple[str, str, str]] = []

    async def _fake_handle_turn(
        *,
        user_context: TrustedUserContext,
        auth_token: str,
        conversation_id: str,
        request_id: str,
        message_text: str,
    ) -> SessionTurnResult:
        recorded.append((conversation_id, request_id, message_text))
        return SessionTurnResult(outcome="executed", response_text="OK")

    svc._session_orchestrator.handle_turn = _fake_handle_turn  # type: ignore[method-assign]
    res = await svc.handle_session_turn(
        authorization="Bearer synthetic-jwt",
        conversation_id="conv-1",
        request_id="req-1",
        message_text="Hello",
    )
    assert isinstance(res, SessionTurnResult)
    assert res.outcome == "executed"
    assert recorded == [("conv-1", "req-1", "Hello")]
