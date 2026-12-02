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

# `docs/CONTRACTS.md` §6 authoritative inputs.
CONTRACT_REQUIRED_ARGUMENTS: dict[str, list[str]] = {
    "get_ticket_details": ["ticket_id"],
    "search_tickets": [],
    "create_ticket": [],
    "update_ticket_status": ["ticket_id", "status"],
    "add_internal_note": ["ticket_id", "note"],
    "issue_refund": ["invoice_id", "amount", "reason", "idempotency_key"],
}
CONTRACT_ARGUMENTS: dict[str, set[str]] = {
    "get_ticket_details": {"ticket_id"},
    "search_tickets": {"query", "status", "limit"},
    "create_ticket": {"title", "description", "category", "priority", "customer_id"},
    "update_ticket_status": {"ticket_id", "status"},
    "add_internal_note": {"ticket_id", "note"},
    "issue_refund": {"invoice_id", "amount", "reason", "idempotency_key", "approval_token"},
}
# Implementation extensions present in the shipped MCP server but absent from the
# shared contract text. They are documented in the audit report and are not promoted
# into the shared contract by this repository.
EXTENSION_ARGUMENTS: dict[str, set[str]] = {
    "search_tickets": {"priority", "category", "offset"},
    "create_ticket": {"subject", "channel", "product_name", "invoice_id"},
    "update_ticket_status": {"reason"},
}
FORBIDDEN_MODEL_VISIBLE_FIELDS = frozenset(
    {"session_token", "user_context", "auth_token", "authorization", "ctx"}
)

VALID_ARGUMENTS = [
    ("get_ticket_details", {"ticket_id": "769a2504-7c6c-5950-88f9-6382cfeafd12"}),
    ("search_tickets", {"query": "invoice", "status": "open", "limit": 10}),
    (
        "create_ticket",
        {
            "title": "Cannot download invoice",
            "description": "Download returns HTTP 403",
            "category": "billing",
            "priority": "high",
        },
    ),
    ("update_ticket_status", {"ticket_id": "TCK-1", "status": "resolved"}),
    ("add_internal_note", {"ticket_id": "TCK-1", "note": "Verified with billing team"}),
    (
        "issue_refund",
        {
            "invoice_id": "inv-1",
            "amount": "50.00",
            "reason": "Duplicate charge",
            "idempotency_key": "idem-12345678",
        },
    ),
]

INVALID_ARGUMENTS = [
    ("get_ticket_details", {}),
    ("get_ticket_details", {"ticket_id": "TCK-1", "user_id": "attacker"}),
    ("get_ticket_details", {"ticket_id": "TCK-1", "approval_token": "fabricated"}),
    ("get_ticket_details", {"ticket_id": "TCK-1", "unexpected_field": 1}),
    ("get_ticket_details", {"ticket_id": True}),
    ("search_tickets", {"query": "invoice", "priority": "critical"}),
    ("search_tickets", {"limit": "ten"}),
    ("create_ticket", {"title": "Login issue", "category": 5}),
    ("issue_refund", {"invoice_id": "inv-1"}),
    ("delete_everything", {}),
]


def test_tool_names_match_the_shared_contract() -> None:
    assert CANONICAL_TOOL_NAMES == (
        "get_ticket_details",
        "search_tickets",
        "create_ticket",
        "update_ticket_status",
        "add_internal_note",
        "issue_refund",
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

    discovered = {tool.name: tool.parameters for tool in await mock.list_tools()}
    assert discovered == {
        name: definition.parameters for name, definition in CANONICAL_TOOL_DEFINITIONS.items()
    }

    async with ProductionMCPClient(client=mock) as client:
        schemas = await client.discover_tools()

    assert {schema.name: schema.input_schema for schema in schemas} == discovered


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
