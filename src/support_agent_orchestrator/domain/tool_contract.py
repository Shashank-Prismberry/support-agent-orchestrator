"""Production-owned canonical contract for the six Contract v3.0 MCP tools.

This module is the single production definition of the application-facing MCP tool
surface. Capability adapters, the specialist dispatcher and test doubles all consume
it, so tool names and argument schemas are never duplicated across layers.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Final


@dataclass(frozen=True)
class CanonicalToolDefinition:
    """Immutable model-visible tool definition matching FastMCP tool schema."""

    name: str
    description: str
    parameters: dict[str, Any]

    @property
    def input_schema(self) -> dict[str, Any]:
        """Alias for MCP specification compatibility."""
        return self.parameters


CANONICAL_TOOL_NAMES: Final[tuple[str, ...]] = (
    "get_ticket_details",
    "search_tickets",
    "create_ticket",
    "update_ticket_status",
    "add_internal_note",
    "issue_refund",
)


def _build_canonical_schemas() -> dict[str, CanonicalToolDefinition]:
    """Construct explicit, clean model-visible schemas for the six canonical tools.

    CRITICAL SECURITY INVARIANT:
    Model-visible schemas must NEVER include authentication or identity fields:
    - No `session_token`
    - No `auth_token`
    - No `authorization`
    - No `user_context`
    """
    return {
        "get_ticket_details": CanonicalToolDefinition(
            name="get_ticket_details",
            description="Retrieve complete ticket details by ticket ID.",
            parameters={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "anyOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Ticket unique identifier (UUID).",
                    },
                },
                "required": ["ticket_id"],
                "additionalProperties": False,
            },
        ),
        "search_tickets": CanonicalToolDefinition(
            name="search_tickets",
            description="Search tickets within caller scope.",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search term matched against title and description.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["open", "in_progress", "resolved", "closed"],
                        "description": "Optional ticket status filter.",
                    },
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Optional priority filter.",
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional category filter.",
                    },
                    "limit": {
                        "type": "integer",
                        "default": 10,
                        "minimum": 1,
                        "maximum": 50,
                        "description": "Max results to return (default: 10).",
                    },
                    "offset": {
                        "type": "integer",
                        "default": 0,
                        "minimum": 0,
                        "description": "Pagination offset.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "create_ticket": CanonicalToolDefinition(
            name="create_ticket",
            description="Create a new support ticket.",
            parameters={
                "type": "object",
                "properties": {
                    "title": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Ticket title / headline.",
                    },
                    "subject": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Ticket subject alias.",
                    },
                    "description": {
                        "type": "string",
                        "default": "",
                        "minLength": 5,
                        "description": "Detailed explanation of the issue.",
                    },
                    "category": {
                        "type": "string",
                        "default": "general",
                        "enum": [
                            "billing",
                            "technical",
                            "account",
                            "general",
                            "product",
                            "security",
                        ],
                        "description": "Issue category.",
                    },
                    "priority": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": "medium",
                        "description": "Urgency: 'low', 'medium', 'high', 'urgent'.",
                    },
                    "customer_id": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Target customer UUID (staff only).",
                    },
                    "channel": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": "web",
                        "description": "Intake channel: 'web', 'chat', 'email', 'phone'.",
                    },
                    "product_name": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional product name context.",
                    },
                    "invoice_id": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Deprecated compatibility field.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "update_ticket_status": CanonicalToolDefinition(
            name="update_ticket_status",
            description="Update status of an existing ticket.",
            parameters={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "anyOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Target ticket UUID.",
                    },
                    "status": {
                        "type": "string",
                        "enum": ["open", "in_progress", "resolved", "closed"],
                        "description": "New status ('open', 'in_progress', 'resolved', 'closed').",
                    },
                    "reason": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional resolution/transition explanation.",
                    },
                },
                "required": ["ticket_id", "status"],
                "additionalProperties": False,
            },
        ),
        "add_internal_note": CanonicalToolDefinition(
            name="add_internal_note",
            description="Add a staff-only internal note to a ticket.",
            parameters={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "anyOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Target ticket UUID.",
                    },
                    "note": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 10000,
                        "description": "Internal staff-only note text.",
                    },
                },
                "required": ["ticket_id", "note"],
                "additionalProperties": False,
            },
        ),
        "issue_refund": CanonicalToolDefinition(
            name="issue_refund",
            description="Execute customer invoice refund.",
            parameters={
                "type": "object",
                "properties": {
                    "invoice_id": {
                        "type": "string",
                        "description": "Invoice UUID to refund.",
                    },
                    "amount": {
                        "anyOf": [{"type": "string"}, {"type": "number"}],
                        "description": "Amount to refund (e.g. '250.00').",
                    },
                    "reason": {
                        "type": "string",
                        "minLength": 3,
                        "description": "Business justification for refund.",
                    },
                    "idempotency_key": {
                        "type": "string",
                        "minLength": 8,
                        "description": "Globally unique idempotency key.",
                    },
                    "approval_token": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Admin approval token (required if amount > 100.00).",
                    },
                },
                "required": ["invoice_id", "amount", "reason", "idempotency_key"],
                "additionalProperties": False,
            },
        ),
    }


CANONICAL_TOOL_DEFINITIONS: Final[Mapping[str, CanonicalToolDefinition]] = MappingProxyType(
    _build_canonical_schemas()
)
