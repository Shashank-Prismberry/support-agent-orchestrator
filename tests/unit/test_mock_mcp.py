"""Unit tests for MockMCPClient test double and contract invariants."""

import asyncio
import logging
from typing import get_type_hints

import pytest

from support_agent_orchestrator.domain.state import AgentState
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import (
    CANONICAL_TOOL_NAMES,
    MockMCPClient,
)

pytestmark = pytest.mark.asyncio

FAKE_AUTH_HEADERS = {
    "alice": {"authorization": "Bearer fake-token-alice-111"},
    "bob": {"authorization": "Bearer fake-token-bob-222"},
    "charlie": {"authorization": "Bearer fake-token-charlie-333"},
    "customer": {"authorization": "Bearer customer-token"},
    "forbidden": {"authorization": "Bearer forbidden-token"},
    "invalid": {"authorization": "Bearer invalid-token"},
    "unauthorized": {"authorization": "Bearer unauthorized-token"},
}


async def test_tool_discovery():
    """Verify discovery of all eight canonical tools (plus probes filtered by client)."""
    client = MockMCPClient()
    tools = await client.list_tools()

    business_tools = [t for t in tools if t.name in CANONICAL_TOOL_NAMES]
    assert len(business_tools) == len(CANONICAL_TOOL_NAMES)
    discovered_names = {tool.name for tool in business_tools}
    assert discovered_names == set(CANONICAL_TOOL_NAMES)

    for tool in business_tools:
        assert tool.name in CANONICAL_TOOL_NAMES
        assert tool.description
        assert isinstance(tool.parameters, dict)
        assert tool.parameters["type"] == "object"
        assert tool.parameters["additionalProperties"] is False
        assert tool.input_schema == tool.parameters


async def test_no_sensitive_arguments_in_model_visible_schemas():
    """Verify model-visible schemas strictly exclude credentials and identity arguments."""
    client = MockMCPClient()
    tools = await client.list_tools()

    forbidden_schema_keys = frozenset(
        {"session_token", "auth_token", "authorization", "user_context"}
    )

    for tool in tools:
        properties = tool.parameters.get("properties", {})
        for forbidden in forbidden_schema_keys:
            assert forbidden not in properties, (
                f"Tool '{tool.name}' exposes forbidden parameter '{forbidden}' in model schema"
            )


async def test_successful_invocations():
    """Verify successful deterministic invocation of all six canonical tools."""
    client = MockMCPClient()
    auth = FAKE_AUTH_HEADERS["alice"]

    # 1. get_ticket_details
    res = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "TCK-1001"},
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert res.structured_content["data"]["ticket_id"] == "TCK-1001"
    assert res.structured_content["data"]["status"] == "open"

    # 2. search_tickets
    res = await client.call_tool(
        "search_tickets",
        {"query": "billing", "status": "open", "limit": 5},
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert len(res.structured_content["data"]["items"]) == 1
    assert res.structured_content["data"]["page_size"] == 5

    # 2b. count_tickets
    res = await client.call_tool(
        "count_tickets",
        {"status": "open", "include_breakdown": True},
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert res.structured_content["data"]["total_count"] == 5

    # 3. create_ticket
    res = await client.call_tool(
        "create_ticket",
        {
            "title": "Need help with API key reset",
            "description": "User requested new API key following security rotation.",
            "category": "security",
            "priority": "high",
        },
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert res.structured_content["data"]["ticket_id"] == "TCK-9001"
    assert res.structured_content["data"]["category"] == "security"

    # 4. update_ticket_status
    res = await client.call_tool(
        "update_ticket_status",
        {
            "ticket_id": "TCK-1001",
            "status": "resolved",
            "reason": "Customer confirmed issue is resolved.",
        },
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert res.structured_content["data"]["new_status"] == "resolved"

    # 5. add_internal_note
    res = await client.call_tool(
        "add_internal_note",
        {
            "ticket_id": "TCK-1001",
            "note": "Verified customer subscription and invoice status in Stripe.",
        },
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert res.structured_content["data"]["note_id"] == "note-9901"

    # 6. issue_refund
    res = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "inv-8833",
            "amount": 49.99,
            "reason": "Billing dispute resolved in customer favor.",
            "idempotency_key": "idemp-refund-001",
        },
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert res.structured_content["data"]["amount"] == 49.99
    assert res.structured_content["data"]["status"] == "processed"

    # 7. get_assigned_tickets & expanded search_tickets
    res = await client.call_tool(
        "get_assigned_tickets",
        {"unassigned_only": True, "status": "open", "limit": 5},
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["success"] is True
    assert isinstance(res.structured_content["data"]["items"], list)

    res = await client.call_tool(
        "search_tickets",
        {"channel": "chat", "product_name": "Copilot"},
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["data"]["items"][0]["channel"] == "chat"

    # 8. get_ticket_summary
    res = await client.call_tool("get_ticket_summary", {"days": 30}, meta=auth)
    assert not res.is_error
    assert res.structured_content["data"]["total_tickets"] == 12

    # 9. get_ticket_messages
    res = await client.call_tool("get_ticket_messages", {"ticket_id": "TCK-1001"}, meta=auth)
    assert not res.is_error
    assert len(res.structured_content["data"]["items"]) == 1

    # 10. list_invoices & get_invoice_details
    res = await client.call_tool("list_invoices", {"status": "paid"}, meta=auth)
    assert not res.is_error
    assert len(res.structured_content["data"]["items"]) == 1

    res = await client.call_tool(
        "get_invoice_details",
        {"invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f"},
        meta=auth,
    )
    assert not res.is_error
    assert res.structured_content["data"]["refund_eligible"] is True

    # 11. search_customers & get_customer_profile
    res = await client.call_tool("search_customers", {"query": "Charlie"}, meta=auth)
    assert not res.is_error
    assert len(res.structured_content["data"]["items"]) == 1

    res = await client.call_tool("get_customer_profile", {}, meta=auth)
    assert not res.is_error
    assert res.structured_content["data"]["full_name"] == "Charlie Lean"


async def test_tool_argument_validation():
    """Verify strict deterministic argument validation across tools."""
    client = MockMCPClient()
    auth = FAKE_AUTH_HEADERS["alice"]

    # Missing required argument
    res = await client.call_tool("get_ticket_details", {}, meta=auth)
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"
    assert "ticket_id" in res.structured_content["error"]["message"]

    # Negative integer ticket ID
    res = await client.call_tool("get_ticket_details", {"ticket_id": "-5"}, meta=auth)
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"

    # Short title for create_ticket
    res = await client.call_tool(
        "create_ticket",
        {"title": "ab", "description": "Valid description length"},
        meta=auth,
    )
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"

    # Short description for create_ticket
    res = await client.call_tool(
        "create_ticket",
        {"title": "Valid title", "description": "shrt"},
        meta=auth,
    )
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"

    # Invalid status enum
    res = await client.call_tool(
        "update_ticket_status",
        {"ticket_id": "TCK-1001", "status": "unknown_status"},
        meta=auth,
    )
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"

    # Empty note
    res = await client.call_tool(
        "add_internal_note",
        {"ticket_id": "TCK-1001", "note": "   "},
        meta=auth,
    )
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"

    # Non-positive refund amount
    res = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "inv-101",
            "amount": -10.0,
            "reason": "Test refund",
            "idempotency_key": "idemp-00123",
        },
        meta=auth,
    )
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"

    # Short idempotency key
    res = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "inv-101",
            "amount": 50.0,
            "reason": "Test refund",
            "idempotency_key": "short",
        },
        meta=auth,
    )
    assert res.is_error
    assert res.structured_content["error"]["code"] == "VALIDATION_ERROR"


async def test_error_unauthorized():
    """Verify UNAUTHORIZED errors when metadata is missing, malformed, or invalid."""
    client = MockMCPClient()

    # Missing meta entirely
    res1 = await client.call_tool("get_ticket_details", {"ticket_id": "TCK-1001"})
    assert res1.is_error
    assert res1.structured_content["error"]["code"] == "UNAUTHORIZED"

    # Empty meta
    res2 = await client.call_tool("get_ticket_details", {"ticket_id": "TCK-1001"}, meta={})
    assert res2.is_error
    assert res2.structured_content["error"]["code"] == "UNAUTHORIZED"

    # Non-Bearer scheme
    res3 = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "TCK-1001"},
        meta={"authorization": "Basic dXNlcjpwYXNz"},
    )
    assert res3.is_error
    assert res3.structured_content["error"]["code"] == "UNAUTHORIZED"

    # Invalid token string
    res4 = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "TCK-1001"},
        meta=FAKE_AUTH_HEADERS["invalid"],
    )
    assert res4.is_error
    assert res4.structured_content["error"]["code"] == "UNAUTHORIZED"


async def test_error_forbidden():
    """Verify FORBIDDEN errors for blocked tokens and role/permission violations."""
    client = MockMCPClient()

    # Explicitly forbidden token
    res1 = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "TCK-1001"},
        meta=FAKE_AUTH_HEADERS["forbidden"],
    )
    assert res1.is_error
    assert res1.structured_content["error"]["code"] == "FORBIDDEN"

    # Customer token attempting staff-only internal note
    res2 = await client.call_tool(
        "add_internal_note",
        {"ticket_id": "TCK-1001", "note": "Internal note"},
        meta=FAKE_AUTH_HEADERS["customer"],
    )
    assert res2.is_error
    assert res2.structured_content["error"]["code"] == "FORBIDDEN"
    assert "ticket.note:write" in str(res2.structured_content["error"])

    # Customer token attempting refund
    res3 = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "inv-101",
            "amount": 25.0,
            "reason": "Dispute",
            "idempotency_key": "idemp-00123",
        },
        meta=FAKE_AUTH_HEADERS["customer"],
    )
    assert res3.is_error
    assert res3.structured_content["error"]["code"] == "FORBIDDEN"
    assert "refund.issue" in str(res3.structured_content["error"])


async def test_error_not_found():
    """Verify NOT_FOUND errors for unknown tools and missing resources."""
    client = MockMCPClient()
    auth = FAKE_AUTH_HEADERS["alice"]

    # Unknown tool name
    res1 = await client.call_tool("non_existent_tool", {}, meta=auth)
    assert res1.is_error
    assert res1.structured_content["error"]["code"] == "NOT_FOUND"

    # Non-existent ticket ID
    res2 = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "NOT_FOUND"},
        meta=auth,
    )
    assert res2.is_error
    assert res2.structured_content["error"]["code"] == "NOT_FOUND"

    # Non-existent invoice ID
    res3 = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "NOT_FOUND",
            "amount": 20.0,
            "reason": "Test",
            "idempotency_key": "idemp-12345",
        },
        meta=auth,
    )
    assert res3.is_error
    assert res3.structured_content["error"]["code"] == "NOT_FOUND"


async def test_error_requires_approval():
    """Verify REQUIRES_APPROVAL error for refunds exceeding the $100.00 threshold."""
    client = MockMCPClient()
    auth = FAKE_AUTH_HEADERS["alice"]

    # Amount > 100.00 without approval token
    res1 = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "inv-8822",
            "amount": 250.00,
            "reason": "Major service downtime credit",
            "idempotency_key": "idemp-large-refund",
        },
        meta=auth,
    )
    assert res1.is_error
    assert res1.structured_content["error"]["code"] == "REQUIRES_APPROVAL"
    assert res1.structured_content["error"]["details"]["threshold"] == 100.0

    # With approval token, high-value refund succeeds
    res2 = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "inv-8822",
            "amount": 250.00,
            "reason": "Major service downtime credit",
            "idempotency_key": "idemp-large-refund",
            "approval_token": "admin-approval-tok-999",
        },
        meta=auth,
    )
    assert not res2.is_error
    assert res2.structured_content["success"] is True
    assert res2.structured_content["data"]["amount"] == 250.00


async def test_error_backend_unavailable():
    """Verify BACKEND_UNAVAILABLE deterministic error handling."""
    client = MockMCPClient()
    auth = FAKE_AUTH_HEADERS["alice"]

    # Triggered by ticket_id sentinel
    res1 = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "BACKEND_UNAVAILABLE"},
        meta=auth,
    )
    assert res1.is_error
    assert res1.structured_content["error"]["code"] == "BACKEND_UNAVAILABLE"
    assert res1.structured_content["error"]["details"]["retry_after"] == 5

    # Triggered by invoice_id sentinel
    res2 = await client.call_tool(
        "issue_refund",
        {
            "invoice_id": "BACKEND_UNAVAILABLE",
            "amount": 50.0,
            "reason": "Service disruption refund",
            "idempotency_key": "idemp-11223344",
        },
        meta=auth,
    )
    assert res2.is_error
    assert res2.structured_content["error"]["code"] == "BACKEND_UNAVAILABLE"


async def test_per_request_metadata_propagation_and_isolation():
    """Verify per-call metadata isolation with no shared mutable client state."""
    client = MockMCPClient()

    # Ensure client has no mutable token instance attributes
    assert not hasattr(client, "active_token")
    assert not hasattr(client, "_token")
    assert not hasattr(client, "session_token")

    # Call 1: Alice succeeds
    res1 = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "TCK-1001"},
        meta=FAKE_AUTH_HEADERS["alice"],
    )
    assert not res1.is_error

    # Call 2: Without meta fails (no residue from Call 1)
    res2 = await client.call_tool("get_ticket_details", {"ticket_id": "TCK-1001"})
    assert res2.is_error
    assert res2.structured_content["error"]["code"] == "UNAUTHORIZED"

    # Call 3: Bob succeeds
    res3 = await client.call_tool(
        "get_ticket_details",
        {"ticket_id": "TCK-1001"},
        meta=FAKE_AUTH_HEADERS["bob"],
    )
    assert not res3.is_error


async def test_concurrent_calls_three_different_tokens():
    """Verify concurrent execution of multiple tools with distinct fake tokens."""
    client = MockMCPClient()

    callers = [
        ("TCK-AAA", FAKE_AUTH_HEADERS["alice"]),
        ("TCK-BBB", FAKE_AUTH_HEADERS["bob"]),
        ("TCK-CCC", FAKE_AUTH_HEADERS["charlie"]),
    ]

    async def execute_caller(ticket_id: str, auth_meta: dict[str, str]):
        await asyncio.sleep(0.01)  # Interleave execution
        return await client.call_tool(
            "get_ticket_details",
            {"ticket_id": ticket_id},
            meta=auth_meta,
        )

    results = await asyncio.gather(*(execute_caller(tid, meta) for tid, meta in callers))

    assert len(results) == 3
    for idx, res in enumerate(results):
        assert not res.is_error
        expected_tid = callers[idx][0]
        assert res.structured_content["data"]["ticket_id"] == expected_tid


async def test_zero_token_leakage_in_results_or_logs(caplog):
    """Verify that sensitive fake tokens never appear in results, errors, or logs."""
    client = MockMCPClient()
    secret_token = "SUPER_SECRET_LEAK_CHECK_TOKEN_XYZ_98765"
    meta = {"authorization": f"Bearer {secret_token}"}

    with caplog.at_level(logging.DEBUG):
        # Successful call
        res_success = await client.call_tool(
            "get_ticket_details",
            {"ticket_id": "TCK-1001"},
            meta=meta,
        )
        assert not res_success.is_error

        # Error call
        res_error = await client.call_tool(
            "get_ticket_details",
            {"ticket_id": "NOT_FOUND"},
            meta=meta,
        )
        assert res_error.is_error

    # Assert secret token does not appear in success result
    assert secret_token not in str(res_success.structured_content)
    assert secret_token not in str(res_success.content)

    # Assert secret token does not appear in error result
    assert secret_token not in str(res_error.structured_content)
    assert secret_token not in str(res_error.content)

    # Assert secret token does not appear anywhere in logs
    assert secret_token not in caplog.text


async def test_async_context_manager():
    """Verify MockMCPClient supports the standard async context manager interface."""
    async with MockMCPClient() as client:
        tools = await client.list_tools()
    assert {t.name for t in tools if t.name in CANONICAL_TOOL_NAMES} == set(CANONICAL_TOOL_NAMES)


async def test_public_agent_state_exactly_four_fields():
    """Assert the public AgentState contract still has exactly the four required fields."""
    hints = get_type_hints(AgentState)
    expected_fields = {
        "messages",
        "user_context",
        "active_agent",
        "approval_status",
    }
    assert set(hints.keys()) == expected_fields, (
        f"AgentState fields mutated! Expected {expected_fields}, got {set(hints.keys())}"
    )
    assert len(hints) == 4, f"AgentState must have exactly 4 fields, got {len(hints)}"


async def test_live_mcp_schema_parity():
    """Verify mock tool names, arg names, required/optional status, and types match live MCP."""
    client = MockMCPClient()
    tools = {t.name: t for t in await client.list_tools() if t.name in CANONICAL_TOOL_NAMES}

    expected_arg_names = {
        "get_ticket_details": {"ticket_id"},
        "search_tickets": {
            "query",
            "status",
            "priority",
            "category",
            "sort_order",
            "cursor",
            "page_size",
            "limit",
            "offset",
            "include_total",
            "customer_id",
            "assigned_to_me",
            "assigned_agent_id",
            "unassigned_only",
            "channel",
            "product_name",
            "created_after",
            "created_before",
        },
        "count_tickets": {
            "query",
            "status",
            "priority",
            "category",
            "customer_id",
            "assigned_to_me",
            "assigned_agent_id",
            "unassigned_only",
            "channel",
            "product_name",
            "created_after",
            "created_before",
            "include_breakdown",
        },
        "get_assigned_tickets": {
            "agent_id",
            "unassigned_only",
            "status",
            "priority",
            "category",
            "sort_order",
            "cursor",
            "page_size",
            "limit",
            "offset",
            "include_total",
        },
        "get_ticket_summary": {
            "days",
            "status",
            "category",
            "priority",
            "channel",
            "assigned_to_me",
            "assigned_agent_id",
        },
        "create_ticket": {
            "title",
            "subject",
            "description",
            "category",
            "priority",
            "customer_id",
            "channel",
            "product_name",
            "invoice_id",
            "idempotency_key",
        },
        "update_ticket_status": {"ticket_id", "status", "resolution", "idempotency_key"},
        "get_ticket_messages": {
            "ticket_id",
            "sort_order",
            "cursor",
            "page_size",
            "limit",
            "offset",
            "include_total",
        },
        "get_internal_notes": {
            "ticket_id",
            "sort_order",
            "cursor",
            "page_size",
            "limit",
            "offset",
            "include_total",
        },
        "add_internal_note": {"ticket_id", "note", "idempotency_key"},
        "add_ticket_message": {"ticket_id", "body", "sender_type", "idempotency_key"},
        "list_invoices": {
            "customer_id",
            "ticket_id",
            "status",
            "product_name",
            "sort_order",
            "cursor",
            "page_size",
            "limit",
            "offset",
            "include_total",
        },
        "get_invoice_details": {"invoice_id"},
        "issue_refund": {
            "invoice_id",
            "amount",
            "reason",
            "idempotency_key",
            "approval_token",
        },
        "search_customers": {
            "query",
            "sort_order",
            "cursor",
            "page_size",
            "limit",
            "offset",
            "include_total",
        },
        "get_customer_profile": {"customer_id"},
    }
    expected_required = {
        "get_ticket_details": ["ticket_id"],
        "search_tickets": [],
        "count_tickets": [],
        "get_assigned_tickets": [],
        "get_ticket_summary": [],
        "create_ticket": [],
        "update_ticket_status": ["ticket_id", "status"],
        "get_ticket_messages": ["ticket_id"],
        "get_internal_notes": ["ticket_id"],
        "add_internal_note": ["ticket_id", "note"],
        "add_ticket_message": ["ticket_id", "body"],
        "list_invoices": [],
        "get_invoice_details": ["invoice_id"],
        "issue_refund": ["invoice_id", "amount", "reason", "idempotency_key"],
        "search_customers": [],
        "get_customer_profile": [],
    }

    assert set(tools.keys()) == set(expected_arg_names.keys())

    for name, expected_props in expected_arg_names.items():
        schema = tools[name].parameters
        assert set(schema["properties"].keys()) == expected_props, f"Arg mismatch for {name}"
        assert schema["required"] == expected_required[name], f"Required mismatch for {name}"
        for forbidden in ("session_token", "user_context", "auth_token", "authorization", "ctx"):
            assert forbidden not in schema["properties"], f"{forbidden} leaked into {name}"

    # Verify union types matching live FastMCP schemas
    for tid_tool in (
        "get_ticket_details",
        "update_ticket_status",
        "get_ticket_messages",
        "get_internal_notes",
        "add_internal_note",
        "add_ticket_message",
    ):
        tid_types = {
            t["type"] for t in tools[tid_tool].parameters["properties"]["ticket_id"]["anyOf"]
        }
        assert tid_types == {"string", "integer"}

    amount_types = {
        t["type"] for t in tools["issue_refund"].parameters["properties"]["amount"]["anyOf"]
    }
    assert amount_types == {"string", "number"}

    # Verify create_ticket.description is optional with default "" and invoice_id is present
    desc_prop = tools["create_ticket"].parameters["properties"]["description"]
    assert desc_prop["default"] == ""
    assert "invoice_id" in tools["create_ticket"].parameters["properties"]

    # Verify issue_refund.approval_token is optional nullable with default None
    approval_prop = tools["issue_refund"].parameters["properties"]["approval_token"]
    assert approval_prop["default"] is None


async def test_refund_approval_token_credential_boundary():
    """Verify refunds > $100.00 are blocked without a verified approval_token."""
    client = MockMCPClient()
    auth = FAKE_AUTH_HEADERS["alice"]

    # Missing or pending approval_token is rejected with REQUIRES_APPROVAL
    for bad_token in (None, "", "pending", "REQUIRES_APPROVAL"):
        args = {
            "invoice_id": "inv-8822",
            "amount": "150.00",
            "reason": "High-value refund",
            "idempotency_key": "idemp-boundary-test",
        }
        if bad_token is not None:
            args["approval_token"] = bad_token

        res = await client.call_tool("issue_refund", args, meta=auth)
        assert res.is_error
        assert res.structured_content["error"]["code"] == "REQUIRES_APPROVAL"
