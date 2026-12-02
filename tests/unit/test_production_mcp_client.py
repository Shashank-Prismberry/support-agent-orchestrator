"""Unit and stdio smoke tests for ProductionMCPClient."""

import asyncio
import logging
from pathlib import Path
from typing import Any, get_type_hints

import pytest

from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.infrastructure.adapters.mcp_client import (
    MCPClientConfig,
    MCPClientError,
    MCPConnectionError,
    MCPProtocolError,
    MCPToolNotFoundError,
    ProductionMCPClient,
)
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import (
    CANONICAL_TOOL_NAMES,
    MockMCPClient,
)

pytestmark = pytest.mark.asyncio


class RecordingFakeMCPClient(MockMCPClient):
    """Test double that records per-call metadata and arguments without storing tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.recorded_calls: list[dict[str, Any]] = []
        self.entered = False
        self.exited = False
        self.fail_on_connect = False
        self.fail_on_call = False

    async def __aenter__(self) -> "RecordingFakeMCPClient":
        if self.fail_on_connect:
            raise ConnectionError("Simulated stdio spawn failure")
        self.entered = True
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.exited = True

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> Any:
        if self.fail_on_call:
            raise TimeoutError("Simulated transport timeout")
        self.recorded_calls.append({"name": name, "arguments": arguments, "meta": meta})
        return await super().call_tool(name, arguments, meta=meta)


async def test_connection_initialization_and_clean_shutdown():
    """Verify connection initialization and clean shutdown via async context manager."""
    fake = RecordingFakeMCPClient()
    async with ProductionMCPClient(client=fake) as client:
        assert fake.entered is True
        assert fake.exited is False
        tools = await client.discover_tools()
        assert len(tools) == 6
    assert fake.exited is True


async def test_tool_discovery_validates_all_six_canonical_tools():
    """Verify discovery of all six canonical tools and clean schemas."""
    fake = RecordingFakeMCPClient()
    async with ProductionMCPClient(client=fake) as client:
        tools = await client.discover_tools()
        names = {t.name for t in tools}
        assert names == set(CANONICAL_TOOL_NAMES)
        for t in tools:
            props = t.input_schema.get("properties", {})
            for forbidden in (
                "session_token",
                "user_context",
                "auth_token",
                "authorization",
                "ctx",
            ):
                assert forbidden not in props


async def test_invoke_all_six_canonical_tools_with_meta_forwarding():
    """Verify all six canonical tools invoke cleanly and forward Bearer JWT in _meta."""
    fake = RecordingFakeMCPClient()
    token = "fake-jwt-alice-999"

    async with ProductionMCPClient(client=fake) as client:
        await client.discover_tools()

        res1 = await client.call_tool(
            "get_ticket_details", {"ticket_id": "TCK-1"}, auth_token=token
        )
        assert res1.success is True

        res2 = await client.call_tool("search_tickets", {"query": "billing"}, auth_token=token)
        assert res2.success is True

        res3 = await client.call_tool(
            "create_ticket",
            {"title": "Login issue", "description": "Cannot log into dashboard"},
            auth_token=token,
        )
        assert res3.success is True

        res4 = await client.call_tool(
            "update_ticket_status",
            {"ticket_id": "TCK-1", "status": "resolved"},
            auth_token=token,
        )
        assert res4.success is True

        res5 = await client.call_tool(
            "add_internal_note",
            {"ticket_id": "TCK-1", "note": "Investigating"},
            auth_token=token,
        )
        assert res5.success is True

        res6 = await client.call_tool(
            "issue_refund",
            {
                "invoice_id": "inv-1",
                "amount": "25.00",
                "reason": "Duplicate charge",
                "idempotency_key": "idemp-12345678",
            },
            auth_token=token,
        )
        assert res6.success is True

    assert len(fake.recorded_calls) == 6
    for call in fake.recorded_calls:
        assert call["meta"] == {"authorization": f"Bearer {token}"}
        assert "session_token" not in (call["arguments"] or {})
        assert "auth_token" not in (call["arguments"] or {})


async def test_no_jwt_in_arguments_results_logs_or_exceptions(caplog):
    """Verify raw JWTs are stripped from args and never appear in results, logs, or exceptions."""
    fake = RecordingFakeMCPClient()
    secret_jwt = "eyJhbGciOiJIUzI1NiJ9.secret_payload.secret_sig_12345"

    with caplog.at_level(logging.DEBUG):
        async with ProductionMCPClient(client=fake) as client:
            res = await client.call_tool(
                "get_ticket_details",
                {
                    "ticket_id": "NOT_FOUND",
                    "session_token": secret_jwt,
                    "user_context": {"role": "Org_Admin"},
                    "org_id": "evil-org",
                },
                auth_token=secret_jwt,
            )
            assert res.success is False
            assert res.error["code"] == "NOT_FOUND"

            # Verify untrusted fields were stripped before reaching MCP
            recorded_args = fake.recorded_calls[0]["arguments"]
            assert "session_token" not in recorded_args
            assert "user_context" not in recorded_args
            assert "org_id" not in recorded_args

            # Verify transport exception never leaks JWT
            fake.fail_on_call = True
            with pytest.raises(MCPProtocolError) as exc_info:
                await client.call_tool(
                    "get_ticket_details", {"ticket_id": "TCK-1"}, auth_token=secret_jwt
                )
            assert secret_jwt not in str(exc_info.value)

    assert secret_jwt not in str(res)
    assert secret_jwt not in caplog.text


async def test_concurrent_calls_preserve_per_call_token_isolation():
    """Verify concurrent calls with distinct tokens preserve exact per-call isolation."""
    fake = RecordingFakeMCPClient()
    tokens = {
        "TCK-A": "fake-jwt-alice",
        "TCK-B": "fake-jwt-bob",
        "TCK-C": "fake-jwt-charlie",
    }

    async with ProductionMCPClient(client=fake) as client:

        async def run_one(tid: str, tok: str):
            await asyncio.sleep(0.01)
            return await client.call_tool("get_ticket_details", {"ticket_id": tid}, auth_token=tok)

        results = await asyncio.gather(*(run_one(tid, tok) for tid, tok in tokens.items()))

    assert all(r.success for r in results)
    recorded_by_tid = {
        c["arguments"]["ticket_id"]: c["meta"]["authorization"] for c in fake.recorded_calls
    }
    assert recorded_by_tid == {
        "TCK-A": "Bearer fake-jwt-alice",
        "TCK-B": "Bearer fake-jwt-bob",
        "TCK-C": "Bearer fake-jwt-charlie",
    }


async def test_connection_and_unknown_tool_failures():
    """Verify connection failures, missing auth token, and unknown tool handling."""
    failing_fake = RecordingFakeMCPClient()
    failing_fake.fail_on_connect = True
    client = ProductionMCPClient(client=failing_fake)
    with pytest.raises(MCPConnectionError):
        await client.connect()

    fake = RecordingFakeMCPClient()
    async with ProductionMCPClient(client=fake) as connected_client:
        await connected_client.discover_tools()
        with pytest.raises(MCPToolNotFoundError):
            await connected_client.call_tool("unknown_tool", {}, auth_token="fake-jwt")
        with pytest.raises(MCPClientError) as exc_info:
            await connected_client.call_tool(
                "get_ticket_details", {"ticket_id": "TCK-1"}, auth_token=""
            )
        assert exc_info.value.code == "UNAUTHORIZED"


async def test_public_agent_state_remains_four_fields():
    """Verify public AgentState still has exactly four fields."""
    hints = get_type_hints(AgentState)
    assert set(hints.keys()) == {"messages", "user_context", "active_agent", "approval_status"}
    assert len(hints) == 4


async def test_real_stdio_smoke_against_mcp_server():
    """Smoke test connecting ProductionMCPClient over stdio to the actual mcp-server."""
    mcp_dir = Path(__file__).resolve().parents[3] / "mcp-server"
    mcp_python = mcp_dir / ".venv" / "bin" / "python"
    mcp_server_py = mcp_dir / "server.py"

    if not mcp_python.exists() or not mcp_server_py.exists():
        pytest.skip("mcp-server .venv or server.py not available in this environment")

    config = MCPClientConfig(
        command=str(mcp_python),
        args=(str(mcp_server_py),),
        cwd=str(mcp_dir),
        timeout_seconds=10.0,
    )
    async with ProductionMCPClient(config) as client:
        tools = await client.discover_tools()
        names = {t.name for t in tools}
        assert set(CANONICAL_TOOL_NAMES).issubset(names)

        # Invalid fake token: proves stdio roundtrip + _meta forwarding + auth rejection
        res = await client.call_tool(
            "get_ticket_details",
            {"ticket_id": "TCK-1"},
            auth_token="invalid.fake.jwt",
        )
        assert res.success is False
        assert res.is_error is True
        assert res.error is not None
        assert res.error["code"] == "UNAUTHORIZED"
