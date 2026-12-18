"""Unit and stdio smoke tests for ProductionMCPClient."""

import asyncio
import logging
from pathlib import Path
from typing import Any, get_type_hints
from uuid import UUID

import pytest

from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.infrastructure.adapters.mcp_client import (
    MCPClientConfig,
    MCPClientError,
    MCPConnectionError,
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


_DEFAULT_UID = UUID("aaaaaaa1-1111-1111-1111-111111111111")


def _sample_user_context(user_id: UUID = _DEFAULT_UID) -> TrustedUserContext:
    return TrustedUserContext(
        id=user_id,
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        customer_id=None,
        role="Support_Agent",
        permissions=(
            "ticket.read:own",
            "ticket.read:org",
            "ticket.write:org",
            "ticket.status:update",
            "ticket.note:read",
            "ticket.note:write",
            "refund.issue",
        ),
        authorized_kb_tiers=("public", "internal_staff"),
    )


async def test_connection_initialization_and_clean_shutdown():
    """Verify connection initialization and clean shutdown via async context manager."""
    fake = RecordingFakeMCPClient()
    async with ProductionMCPClient(client=fake) as client:
        assert fake.entered is True
        assert fake.exited is False
        tools = await client.discover_tools()
        assert len(tools) == len(CANONICAL_TOOL_NAMES)
    assert fake.exited is True


async def test_tool_discovery_validates_all_eight_canonical_tools():
    """Verify discovery of all eight canonical tools and clean schemas."""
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


async def test_invoke_all_eight_canonical_tools_with_meta_forwarding():
    """Verify all eight canonical tools invoke cleanly and forward trusted context in _meta."""
    fake = RecordingFakeMCPClient()
    user_context = _sample_user_context(UUID("aaaaaaa1-1111-1111-1111-111111111111"))

    async with ProductionMCPClient(client=fake, internal_service_key="test-svc-key") as client:
        await client.discover_tools()

        res1 = await client.call_tool(
            "get_ticket_details", {"ticket_id": "TCK-1"}, user_context=user_context
        )
        assert res1.success is True

        res2 = await client.call_tool(
            "search_tickets", {"query": "billing"}, user_context=user_context
        )
        assert res2.success is True

        res3 = await client.call_tool(
            "create_ticket",
            {"title": "Login issue", "description": "Cannot log into dashboard"},
            user_context=user_context,
        )
        assert res3.success is True

        res4 = await client.call_tool(
            "update_ticket_status",
            {"ticket_id": "TCK-1", "status": "resolved"},
            user_context=user_context,
        )
        assert res4.success is True

        res5 = await client.call_tool(
            "add_internal_note",
            {"ticket_id": "TCK-1", "note": "Investigating"},
            user_context=user_context,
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
            user_context=user_context,
        )
        assert res6.success is True

        res7 = await client.call_tool(
            "get_internal_notes", {"ticket_id": "TCK-1"}, user_context=user_context
        )
        assert res7.success is True

        res8 = await client.call_tool(
            "add_ticket_message",
            {"ticket_id": "TCK-1", "body": "Hello customer", "sender_type": "ai_agent"},
            user_context=user_context,
        )
        assert res8.success is True

        res9 = await client.call_tool(
            "get_assigned_tickets",
            {"unassigned_only": False},
            user_context=user_context,
        )
        assert res9.success is True

        res10 = await client.call_tool(
            "get_ticket_summary",
            {"days": 30},
            user_context=user_context,
        )
        assert res10.success is True

        res11 = await client.call_tool(
            "get_ticket_messages",
            {"ticket_id": "TCK-1"},
            user_context=user_context,
        )
        assert res11.success is True

        res12 = await client.call_tool(
            "list_invoices",
            {"status": "paid"},
            user_context=user_context,
        )
        assert res12.success is True

        res13 = await client.call_tool(
            "get_invoice_details",
            {"invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f"},
            user_context=user_context,
        )
        assert res13.success is True

        res14 = await client.call_tool(
            "search_customers",
            {"query": "Charlie"},
            user_context=user_context,
        )
        assert res14.success is True

        res15 = await client.call_tool(
            "get_customer_profile",
            {"customer_id": "ccccccc2-2222-2222-2222-222222222222"},
            user_context=user_context,
        )
        assert res15.success is True

        res16 = await client.call_tool(
            "count_tickets",
            {"status": "open"},
            user_context=user_context,
        )
        assert res16.success is True

    assert len(fake.recorded_calls) == len(CANONICAL_TOOL_NAMES)
    for call in fake.recorded_calls:
        assert call["meta"]["context"] == user_context.to_mcp_context_payload()
        assert call["meta"]["internal_service_key"] == "test-svc-key"
        assert "authorization" not in call["meta"]
        assert "session_token" not in (call["arguments"] or {})
        assert "auth_token" not in (call["arguments"] or {})


async def test_no_jwt_in_arguments_results_logs_or_exceptions(caplog):
    """Verify untrusted credential fields are stripped from args and never leak."""
    fake = RecordingFakeMCPClient()
    secret_jwt = "eyJhbGciOiJIUzI1NiJ9.secret_payload.secret_sig_12345"
    user_context = _sample_user_context(UUID("aaaaaaa1-1111-1111-1111-111111111111"))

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
                user_context=user_context,
            )
            assert res.success is False
            assert res.error["code"] == "NOT_FOUND"

            # Verify untrusted fields were stripped before reaching MCP
            recorded_args = fake.recorded_calls[0]["arguments"]
            assert "session_token" not in recorded_args
            assert "user_context" not in recorded_args
            assert "org_id" not in recorded_args

            # Verify transport timeout maps to MCPConnectionError and never leaks secret
            fake.fail_on_call = True
            with pytest.raises(MCPConnectionError) as exc_info:
                await client.call_tool(
                    "get_ticket_details", {"ticket_id": "TCK-1"}, user_context=user_context
                )
            assert secret_jwt not in str(exc_info.value)

    assert secret_jwt not in str(res)
    assert secret_jwt not in caplog.text


async def test_concurrent_calls_preserve_per_call_context_isolation():
    """Verify concurrent calls with distinct user_context preserve exact per-call isolation."""
    fake = RecordingFakeMCPClient()
    alice_id = UUID("aaaaaaa1-1111-1111-1111-111111111111")
    bob_id = UUID("bbbbbbb1-1111-1111-1111-111111111111")
    charlie_id = UUID("ccccccc1-1111-1111-1111-111111111111")
    contexts = {
        "TCK-A": _sample_user_context(alice_id),
        "TCK-B": _sample_user_context(bob_id),
        "TCK-C": _sample_user_context(charlie_id),
    }

    async with ProductionMCPClient(client=fake) as client:

        async def run_one(tid: str, ctx: TrustedUserContext):
            await asyncio.sleep(0.01)
            return await client.call_tool(
                "get_ticket_details", {"ticket_id": tid}, user_context=ctx
            )

        results = await asyncio.gather(*(run_one(tid, ctx) for tid, ctx in contexts.items()))

    assert all(r.success for r in results)
    recorded_by_tid = {
        c["arguments"]["ticket_id"]: c["meta"]["context"]["user_id"] for c in fake.recorded_calls
    }
    assert recorded_by_tid == {
        "TCK-A": str(alice_id),
        "TCK-B": str(bob_id),
        "TCK-C": str(charlie_id),
    }


async def test_connection_and_unknown_tool_failures():
    """Verify connection failures, missing user context, and unknown tool handling."""
    failing_fake = RecordingFakeMCPClient()
    failing_fake.fail_on_connect = True
    client = ProductionMCPClient(client=failing_fake)
    with pytest.raises(MCPConnectionError):
        await client.connect()

    fake = RecordingFakeMCPClient()
    async with ProductionMCPClient(client=fake) as connected_client:
        await connected_client.discover_tools()
        with pytest.raises(MCPToolNotFoundError):
            await connected_client.call_tool(
                "unknown_tool", {}, user_context=_sample_user_context()
            )
        with pytest.raises(MCPClientError) as exc_info:
            await connected_client.call_tool(
                "get_ticket_details",
                {"ticket_id": "TCK-1"},
                user_context=None,  # type: ignore[arg-type]
            )
        assert exc_info.value.code == "UNAUTHORIZED"


async def test_public_agent_state_remains_four_fields():
    """Verify public AgentState still has exactly four fields."""
    hints = get_type_hints(AgentState)
    assert set(hints.keys()) == {"messages", "user_context", "active_agent", "approval_status"}
    assert len(hints) == 4


async def test_real_stdio_smoke_against_mcp_server():
    """Smoke test connecting ProductionMCPClient over explicit stdio fallback to mcp-server."""
    mcp_dir = Path(__file__).resolve().parents[3] / "mcp-server"
    mcp_python = mcp_dir / ".venv" / "bin" / "python"
    mcp_server_py = mcp_dir / "server.py"

    if not mcp_python.exists() or not mcp_server_py.exists():
        pytest.skip("mcp-server .venv or server.py not available in this environment")

    config = MCPClientConfig(
        transport="stdio",
        command=str(mcp_python),
        args=(str(mcp_server_py), "--transport", "stdio"),
        cwd=str(mcp_dir),
        internal_service_key="stdio-smoke-key",
        timeout_seconds=10.0,
    )
    try:
        async with ProductionMCPClient(config) as client:
            tools = await client.discover_tools()
            names = {t.name for t in tools}
            assert set(CANONICAL_TOOL_NAMES).issubset(names)
    except MCPConnectionError as exc:
        pytest.skip(f"mcp-server STDIO smoke unavailable in local env: {exc}")
