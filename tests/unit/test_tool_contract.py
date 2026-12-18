"""Canonical MCP tool contract tests against the production-owned definitions."""

from __future__ import annotations

import pytest

from support_agent_orchestrator.application.specialist_executor import (
    SPECIALIST_TOOL_ALLOWLISTS,
    _validate_tool_arguments,
)
from support_agent_orchestrator.domain.tool_contract import (
    CANONICAL_TOOL_DEFINITIONS,
    CANONICAL_TOOL_NAMES,
)
from support_agent_orchestrator.infrastructure.adapters.mcp_client import ProductionMCPClient
from support_agent_orchestrator.infrastructure.adapters.mock_mcp import MockMCPClient

# `docs/CONTRACTS.md` v4.1 §7 authoritative inputs.
CONTRACT_REQUIRED_ARGUMENTS: dict[str, list[str]] = {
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
CONTRACT_ARGUMENTS: dict[str, set[str]] = {
    "get_ticket_details": {"ticket_id"},
    "search_tickets": {"query", "status", "limit"},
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
        "limit",
        "offset",
    },
    "get_ticket_summary": {
        "days",
        "category",
        "priority",
        "channel",
        "assigned_to_me",
        "assigned_agent_id",
    },
    "create_ticket": {
        "title",
        "description",
        "category",
        "priority",
        "customer_id",
        "idempotency_key",
    },
    "update_ticket_status": {"ticket_id", "status", "idempotency_key"},
    "get_ticket_messages": {"ticket_id", "limit", "offset"},
    "get_internal_notes": {"ticket_id", "limit", "offset"},
    "add_internal_note": {"ticket_id", "note", "idempotency_key"},
    "add_ticket_message": {"ticket_id", "body", "sender_type", "idempotency_key"},
    "list_invoices": {"customer_id", "ticket_id", "status", "product_name", "limit", "offset"},
    "get_invoice_details": {"invoice_id"},
    "issue_refund": {"invoice_id", "amount", "reason", "idempotency_key", "approval_token"},
    "search_customers": {"query", "limit", "offset"},
    "get_customer_profile": {"customer_id"},
}
# Implementation extensions present in the shipped MCP server.
EXTENSION_ARGUMENTS: dict[str, set[str]] = {
    "search_tickets": {
        "priority",
        "category",
        "sort_order",
        "cursor",
        "page_size",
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
    "get_assigned_tickets": {"sort_order", "cursor", "page_size", "include_total"},
    "get_ticket_summary": {"status"},
    "get_ticket_messages": {"sort_order", "cursor", "page_size", "include_total"},
    "get_internal_notes": {"sort_order", "cursor", "page_size", "include_total"},
    "list_invoices": {"sort_order", "cursor", "page_size", "include_total"},
    "search_customers": {"sort_order", "cursor", "page_size", "include_total"},
    "create_ticket": {"subject", "channel", "product_name", "invoice_id"},
    "update_ticket_status": {"resolution"},
}
FORBIDDEN_MODEL_VISIBLE_FIELDS = frozenset(
    {
        "session_token",
        "user_context",
        "auth_token",
        "authorization",
        "ctx",
        "context",
        "caller_context",
        "internal_service_key",
    }
)

VALID_ARGUMENTS = [
    ("get_ticket_details", {"ticket_id": "769a2504-7c6c-5950-88f9-6382cfeafd12"}),
    ("search_tickets", {"query": "invoice", "status": "open", "limit": 10, "channel": "web"}),
    ("count_tickets", {"status": "open", "include_breakdown": True}),
    ("get_assigned_tickets", {"unassigned_only": True, "status": "open", "limit": 5}),
    ("get_ticket_summary", {"days": 30, "category": "billing", "assigned_to_me": True}),
    (
        "create_ticket",
        {
            "title": "Cannot download invoice",
            "description": "Download returns HTTP 403",
            "category": "billing",
            "priority": "high",
            "idempotency_key": "job-1:create-1",
        },
    ),
    (
        "update_ticket_status",
        {"ticket_id": "TCK-1", "status": "resolved", "idempotency_key": "job-1:st-1"},
    ),
    ("get_ticket_messages", {"ticket_id": "TCK-1", "limit": 20, "offset": 0}),
    ("get_internal_notes", {"ticket_id": "TCK-1", "limit": 20, "offset": 0}),
    ("add_internal_note", {"ticket_id": "TCK-1", "note": "Verified with billing team"}),
    (
        "add_ticket_message",
        {"ticket_id": "TCK-1", "body": "Working on this.", "sender_type": "ai_agent"},
    ),
    ("list_invoices", {"status": "paid", "limit": 10, "offset": 0}),
    ("get_invoice_details", {"invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f"}),
    (
        "issue_refund",
        {
            "invoice_id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
            "amount": "50.00",
            "reason": "Duplicate charge",
            "idempotency_key": "idem-12345678",
        },
    ),
    ("search_customers", {"query": "Charlie", "limit": 10, "offset": 0}),
    ("get_customer_profile", {"customer_id": "ccccccc2-2222-2222-2222-222222222222"}),
]

INVALID_ARGUMENTS = [
    ("get_ticket_details", {}),
    ("get_ticket_details", {"ticket_id": "TCK-1", "user_id": "attacker"}),
    ("get_ticket_details", {"ticket_id": "TCK-1", "approval_token": "fabricated"}),
    ("get_ticket_details", {"ticket_id": "TCK-1", "unexpected_field": 1}),
    ("get_ticket_details", {"ticket_id": True}),
    ("search_tickets", {"query": "invoice", "priority": "critical"}),
    ("search_tickets", {"channel": "carrier_pigeon"}),
    ("search_tickets", {"limit": "ten"}),
    ("get_assigned_tickets", {"status": "invalid"}),
    ("get_ticket_summary", {"days": "thirty"}),
    ("get_ticket_messages", {}),
    ("create_ticket", {"title": "Login issue", "category": 5}),
    ("list_invoices", {"status": "canceled"}),
    ("get_invoice_details", {}),
    ("issue_refund", {"invoice_id": "inv-1"}),
    ("search_customers", {"limit": "ten"}),
    ("get_customer_profile", {"customer_id": 123}),
    ("delete_everything", {}),
]


def test_tool_names_match_the_shared_contract() -> None:
    assert CANONICAL_TOOL_NAMES == (
        "get_ticket_details",
        "search_tickets",
        "count_tickets",
        "get_assigned_tickets",
        "get_ticket_summary",
        "create_ticket",
        "update_ticket_status",
        "get_ticket_messages",
        "get_internal_notes",
        "add_internal_note",
        "add_ticket_message",
        "list_invoices",
        "get_invoice_details",
        "issue_refund",
        "search_customers",
        "get_customer_profile",
    )


def test_definitions_are_well_formed_and_keyed_by_name() -> None:
    for name, definition in CANONICAL_TOOL_DEFINITIONS.items():
        assert definition.name == name
        assert definition.parameters["type"] == "object"
        assert definition.parameters["additionalProperties"] is False
        assert definition.input_schema is definition.parameters


@pytest.mark.parametrize("tool_name", sorted(CONTRACT_REQUIRED_ARGUMENTS))
def test_required_arguments_match_the_shared_contract(tool_name: str) -> None:
    parameters = CANONICAL_TOOL_DEFINITIONS[tool_name].parameters

    assert parameters["required"] == CONTRACT_REQUIRED_ARGUMENTS[tool_name]


@pytest.mark.parametrize("tool_name", sorted(CONTRACT_ARGUMENTS))
def test_argument_surface_is_contract_plus_documented_extensions(tool_name: str) -> None:
    properties = set(CANONICAL_TOOL_DEFINITIONS[tool_name].parameters["properties"])

    assert CONTRACT_ARGUMENTS[tool_name] <= properties
    assert properties == CONTRACT_ARGUMENTS[tool_name] | EXTENSION_ARGUMENTS.get(tool_name, set())


def test_no_identity_or_credential_field_is_model_visible() -> None:
    for definition in CANONICAL_TOOL_DEFINITIONS.values():
        properties = set(definition.parameters["properties"])

        assert FORBIDDEN_MODEL_VISIBLE_FIELDS.isdisjoint(properties), definition.name


def test_specialist_allowlists_reference_only_canonical_tools() -> None:
    canonical = set(CANONICAL_TOOL_NAMES)

    for specialist, allowlist in SPECIALIST_TOOL_ALLOWLISTS.items():
        assert allowlist <= canonical, specialist


async def test_mock_and_production_discovery_share_the_production_contract() -> None:
    mock = MockMCPClient()

    expected_canonical = {
        name: definition.parameters for name, definition in CANONICAL_TOOL_DEFINITIONS.items()
    }
    raw_discovered = {tool.name: tool.parameters for tool in await mock.list_tools()}
    assert set(expected_canonical) <= set(raw_discovered)

    async with ProductionMCPClient(client=mock) as client:
        schemas = await client.discover_tools()

    # Non-business probes exposed by mock.list_tools() are filtered from LLM-facing discovery.
    assert {schema.name: schema.input_schema for schema in schemas} == expected_canonical


def test_application_module_imports_the_production_contract() -> None:
    """Specialist validation is driven by domain definitions, not the test double."""
    import support_agent_orchestrator.application.specialist_executor as executor

    assert executor.CANONICAL_TOOL_DEFINITIONS is CANONICAL_TOOL_DEFINITIONS


@pytest.mark.parametrize(("tool_name", "arguments"), VALID_ARGUMENTS)
def test_valid_contract_arguments_are_accepted(tool_name: str, arguments: dict) -> None:
    assert _validate_tool_arguments(tool_name, arguments) is None


@pytest.mark.parametrize(("tool_name", "arguments"), INVALID_ARGUMENTS)
def test_invalid_tool_arguments_are_rejected(tool_name: str, arguments: dict) -> None:
    error = _validate_tool_arguments(tool_name, arguments)

    assert error is not None
    assert error.strip()


def test_forbidden_argument_message_names_only_the_field() -> None:
    error = _validate_tool_arguments(
        "issue_refund",
        {
            "invoice_id": "inv-1",
            "amount": "10.00",
            "reason": "Test",
            "idempotency_key": "idem-12345678",
            "approval_token": "secret-token-value",
        },
    )

    assert error is not None
    assert "approval_token" in error
    assert "secret-token-value" not in error
