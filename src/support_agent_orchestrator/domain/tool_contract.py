"""Production-owned canonical contract for the Contract v4.1 MCP tools.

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

MUTATING_IDEMPOTENT_TOOL_NAMES: Final[frozenset[str]] = frozenset(
    {
        "create_ticket",
        "update_ticket_status",
        "add_internal_note",
        "add_ticket_message",
    }
)

_IDEMPOTENCY_KEY_PROPERTY: Final[dict[str, Any]] = {
    "anyOf": [{"type": "string"}, {"type": "null"}],
    "default": None,
    "description": "Optional idempotency key for safe retries.",
}

_CURSOR_PROPERTY: Final[dict[str, Any]] = {
    "anyOf": [{"type": "string"}, {"type": "null"}],
    "default": None,
    "description": "Opaque keyset pagination cursor returned by a previous page.",
}

_INCLUDE_TOTAL_PROPERTY: Final[dict[str, Any]] = {
    "anyOf": [{"type": "boolean"}, {"type": "null"}],
    "default": True,
    "description": "Include bounded total_count metadata.",
}


def _page_size_property(*, default: int = 10, maximum: int = 50) -> dict[str, Any]:
    return {
        "anyOf": [
            {"type": "integer", "minimum": 1, "maximum": maximum},
            {"type": "null"},
        ],
        "default": default,
        "description": f"Items per page (default: {default}, max: {maximum}).",
    }


def _sort_order_property(*, enum: list[str], default: str) -> dict[str, Any]:
    return {
        "anyOf": [
            {"type": "string", "enum": enum},
            {"type": "null"},
        ],
        "default": default,
        "description": f"Deterministic sort order ({', '.join(enum)}).",
    }


def _build_canonical_schemas() -> dict[str, CanonicalToolDefinition]:
    """Construct explicit, clean model-visible schemas for all canonical MCP tools.

    CRITICAL SECURITY INVARIANT:
    Model-visible schemas must NEVER include authentication, identity, or service keys:
    - No `session_token` / `auth_token` / `authorization`
    - No `user_context` / `context` / `caller_context`
    - No `internal_service_key` / `x_internal_service_key`
    - No `user_id` / `org_id` / `tenant_id`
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
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Search term matched against title and description.",
                    },
                    "status": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["open", "in_progress", "resolved", "closed"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional ticket status filter.",
                    },
                    "priority": {
                        "anyOf": [
                            {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional priority filter.",
                    },
                    "category": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional category filter.",
                    },
                    "sort_order": _sort_order_property(
                        enum=[
                            "created_at_desc",
                            "created_at_asc",
                            "updated_at_desc",
                            "updated_at_asc",
                        ],
                        default="created_at_desc",
                    ),
                    "cursor": dict(_CURSOR_PROPERTY),
                    "page_size": _page_size_property(default=10, maximum=50),
                    "limit": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": 50},
                            {"type": "null"},
                        ],
                        "default": 10,
                        "description": "Alias for page_size (default: 10, max: 50).",
                    },
                    "offset": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}],
                        "default": 0,
                        "description": "Deprecated pagination offset (prefer keyset cursor).",
                    },
                    "include_total": dict(_INCLUDE_TOTAL_PROPERTY),
                    "customer_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Optional customer UUID filter (staff with ticket.read:org only)."
                        ),
                    },
                    "assigned_to_me": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": False,
                        "description": "If true, filter to caller's assigned tickets (staff only).",
                    },
                    "assigned_agent_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional assigned staff user UUID filter (staff only).",
                    },
                    "unassigned_only": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": False,
                        "description": "If true, return only unassigned tickets (staff only).",
                    },
                    "channel": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["web", "chat", "email", "phone"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional intake channel filter.",
                    },
                    "product_name": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional product name substring filter (case-insensitive).",
                    },
                    "created_after": {
                        "anyOf": [{"type": "string", "format": "date-time"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Optional ISO-8601 lower bound on ticket creation timestamp."
                        ),
                    },
                    "created_before": {
                        "anyOf": [{"type": "string", "format": "date-time"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Optional ISO-8601 upper bound on ticket creation timestamp."
                        ),
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "count_tickets": CanonicalToolDefinition(
            name="count_tickets",
            description=(
                "Execute an authorized ticket COUNT(*) query (with optional grouped "
                "breakdowns) matching caller scope without transferring row lists."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Search term matched against title and description.",
                    },
                    "status": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["open", "in_progress", "resolved", "closed"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional ticket status filter.",
                    },
                    "priority": {
                        "anyOf": [
                            {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional priority filter.",
                    },
                    "category": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional category filter.",
                    },
                    "customer_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Optional customer UUID filter (staff with ticket.read:org only)."
                        ),
                    },
                    "assigned_to_me": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": False,
                        "description": "If true, scope count to caller's assigned tickets (staff only).",
                    },
                    "assigned_agent_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional assigned staff user UUID filter (staff only).",
                    },
                    "unassigned_only": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": False,
                        "description": "If true, count only unassigned tickets (staff only).",
                    },
                    "channel": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["web", "chat", "email", "phone"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional intake channel filter.",
                    },
                    "product_name": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional product name substring filter (case-insensitive).",
                    },
                    "created_after": {
                        "anyOf": [{"type": "string", "format": "date-time"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Optional ISO-8601 lower bound on ticket creation timestamp."
                        ),
                    },
                    "created_before": {
                        "anyOf": [{"type": "string", "format": "date-time"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Optional ISO-8601 upper bound on ticket creation timestamp."
                        ),
                    },
                    "include_breakdown": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": False,
                        "description": (
                            "Include grouped status, priority, category, and channel counts."
                        ),
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "get_assigned_tickets": CanonicalToolDefinition(
            name="get_assigned_tickets",
            description=(
                "Retrieve tickets assigned to a staff agent or the unassigned "
                "organization queue."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "agent_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Target staff user UUID (defaults to caller when omitted and "
                            "unassigned_only is false)."
                        ),
                    },
                    "unassigned_only": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": False,
                        "description": (
                            "If true, overrides agent_id and returns unassigned tickets."
                        ),
                    },
                    "status": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["open", "in_progress", "resolved", "closed"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional ticket status filter.",
                    },
                    "priority": {
                        "anyOf": [
                            {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional priority filter.",
                    },
                    "category": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional category filter.",
                    },
                    "sort_order": _sort_order_property(
                        enum=[
                            "created_at_desc",
                            "created_at_asc",
                            "updated_at_desc",
                            "updated_at_asc",
                        ],
                        default="created_at_desc",
                    ),
                    "cursor": dict(_CURSOR_PROPERTY),
                    "page_size": _page_size_property(default=10, maximum=50),
                    "limit": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": 50},
                            {"type": "null"},
                        ],
                        "default": 10,
                        "description": "Alias for page_size (default: 10, max: 50).",
                    },
                    "offset": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}],
                        "default": 0,
                        "description": "Deprecated pagination offset (prefer keyset cursor).",
                    },
                    "include_total": dict(_INCLUDE_TOTAL_PROPERTY),
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "get_ticket_summary": CanonicalToolDefinition(
            name="get_ticket_summary",
            description=(
                "Retrieve organization queue counts, status/priority breakdowns, CSAT average, "
                "and live SLA timing metrics (staff-only)."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "days": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": 365},
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional rolling lookback window in days (1-365).",
                    },
                    "status": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["open", "in_progress", "resolved", "closed"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional ticket status filter.",
                    },
                    "category": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": [
                                    "billing",
                                    "technical",
                                    "account",
                                    "general",
                                    "product",
                                    "security",
                                ],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional category filter.",
                    },
                    "priority": {
                        "anyOf": [
                            {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional priority filter.",
                    },
                    "channel": {
                        "anyOf": [
                            {"type": "string", "enum": ["chat", "web", "email", "phone"]},
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional intake channel filter.",
                    },
                    "assigned_to_me": {
                        "anyOf": [{"type": "boolean"}, {"type": "null"}],
                        "default": False,
                        "description": "If true, scope metrics to caller's assigned tickets.",
                    },
                    "assigned_agent_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional staff user UUID filter.",
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "create_ticket": CanonicalToolDefinition(
            name="create_ticket",
            description="Create a support ticket strictly for unresolved issue escalation.",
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
                        "anyOf": [
                            {"type": "string", "enum": ["low", "medium", "high", "urgent"]},
                            {"type": "null"},
                        ],
                        "default": "medium",
                        "description": "Urgency: 'low', 'medium', 'high', 'urgent'.",
                    },
                    "customer_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": "Target customer UUID (staff only).",
                    },
                    "channel": {
                        "anyOf": [
                            {"type": "string", "enum": ["web", "chat", "email", "phone"]},
                            {"type": "null"},
                        ],
                        "default": "web",
                        "description": "Intake channel: 'web', 'chat', 'email', 'phone'.",
                    },
                    "product_name": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional product name context.",
                    },
                    "invoice_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": "Deprecated compatibility field.",
                    },
                    "idempotency_key": dict(_IDEMPOTENCY_KEY_PROPERTY),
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
                    "resolution": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional resolution/transition explanation.",
                    },
                    "idempotency_key": dict(_IDEMPOTENCY_KEY_PROPERTY),
                },
                "required": ["ticket_id", "status"],
                "additionalProperties": False,
            },
        ),
        "get_ticket_messages": CanonicalToolDefinition(
            name="get_ticket_messages",
            description="Retrieve public conversation messages for a support ticket.",
            parameters={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "anyOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Target ticket UUID.",
                    },
                    "sort_order": _sort_order_property(
                        enum=["created_at_asc", "created_at_desc"],
                        default="created_at_asc",
                    ),
                    "cursor": dict(_CURSOR_PROPERTY),
                    "page_size": _page_size_property(default=50, maximum=100),
                    "limit": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": 100},
                            {"type": "null"},
                        ],
                        "default": 50,
                        "description": "Alias for page_size (default: 50, max: 100).",
                    },
                    "offset": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}],
                        "default": 0,
                        "description": "Deprecated pagination offset (prefer keyset cursor).",
                    },
                    "include_total": dict(_INCLUDE_TOTAL_PROPERTY),
                },
                "required": ["ticket_id"],
                "additionalProperties": False,
            },
        ),
        "get_internal_notes": CanonicalToolDefinition(
            name="get_internal_notes",
            description="Retrieve staff-only internal notes for a ticket.",
            parameters={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "anyOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Target ticket UUID.",
                    },
                    "sort_order": _sort_order_property(
                        enum=["created_at_asc", "created_at_desc"],
                        default="created_at_asc",
                    ),
                    "cursor": dict(_CURSOR_PROPERTY),
                    "page_size": _page_size_property(default=50, maximum=100),
                    "limit": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": 100},
                            {"type": "null"},
                        ],
                        "default": 50,
                        "description": "Alias for page_size (default: 50, max: 100).",
                    },
                    "offset": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}],
                        "default": 0,
                        "description": "Deprecated pagination offset (prefer keyset cursor).",
                    },
                    "include_total": dict(_INCLUDE_TOTAL_PROPERTY),
                },
                "required": ["ticket_id"],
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
                    "idempotency_key": dict(_IDEMPOTENCY_KEY_PROPERTY),
                },
                "required": ["ticket_id", "note"],
                "additionalProperties": False,
            },
        ),
        "add_ticket_message": CanonicalToolDefinition(
            name="add_ticket_message",
            description="Post a public dialogue message to a customer support ticket.",
            parameters={
                "type": "object",
                "properties": {
                    "ticket_id": {
                        "anyOf": [{"type": "string"}, {"type": "integer"}],
                        "description": "Target ticket UUID.",
                    },
                    "body": {
                        "type": "string",
                        "minLength": 1,
                        "maxLength": 10000,
                        "description": "Public dialogue message body.",
                    },
                    "sender_type": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["customer", "support_agent", "ai_agent", "system"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": (
                            "Sender type: 'customer', 'support_agent', 'ai_agent', or 'system'."
                        ),
                    },
                    "idempotency_key": dict(_IDEMPOTENCY_KEY_PROPERTY),
                },
                "required": ["ticket_id", "body"],
                "additionalProperties": False,
            },
        ),
        "list_invoices": CanonicalToolDefinition(
            name="list_invoices",
            description="List billing or customer invoices within caller scope.",
            parameters={
                "type": "object",
                "properties": {
                    "customer_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional customer UUID filter (staff only).",
                    },
                    "ticket_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional ticket UUID filter.",
                    },
                    "status": {
                        "anyOf": [
                            {
                                "type": "string",
                                "enum": ["paid", "pending", "refunded", "partially_refunded"],
                            },
                            {"type": "null"},
                        ],
                        "default": None,
                        "description": "Optional invoice status filter.",
                    },
                    "product_name": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": "Optional product name substring filter.",
                    },
                    "sort_order": _sort_order_property(
                        enum=[
                            "created_at_desc",
                            "created_at_asc",
                            "amount_desc",
                            "amount_asc",
                        ],
                        default="created_at_desc",
                    ),
                    "cursor": dict(_CURSOR_PROPERTY),
                    "page_size": _page_size_property(default=10, maximum=50),
                    "limit": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": 50},
                            {"type": "null"},
                        ],
                        "default": 10,
                        "description": "Alias for page_size (default: 10, max: 50).",
                    },
                    "offset": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}],
                        "default": 0,
                        "description": "Deprecated pagination offset (prefer keyset cursor).",
                    },
                    "include_total": dict(_INCLUDE_TOTAL_PROPERTY),
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "get_invoice_details": CanonicalToolDefinition(
            name="get_invoice_details",
            description="Retrieve invoice details and remaining refundable balance.",
            parameters={
                "type": "object",
                "properties": {
                    "invoice_id": {
                        "type": "string",
                        "format": "uuid",
                        "description": "Invoice unique identifier (UUID).",
                    },
                },
                "required": ["invoice_id"],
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
                        "format": "uuid",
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
        "search_customers": CanonicalToolDefinition(
            name="search_customers",
            description="Search customer CRM profiles within caller organization (staff-only).",
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "anyOf": [{"type": "string"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Search string matched against customer full name, email, or phone."
                        ),
                    },
                    "sort_order": _sort_order_property(
                        enum=["created_at_desc", "created_at_asc", "name_asc"],
                        default="created_at_desc",
                    ),
                    "cursor": dict(_CURSOR_PROPERTY),
                    "page_size": _page_size_property(default=10, maximum=50),
                    "limit": {
                        "anyOf": [
                            {"type": "integer", "minimum": 1, "maximum": 50},
                            {"type": "null"},
                        ],
                        "default": 10,
                        "description": "Alias for page_size (default: 10, max: 50).",
                    },
                    "offset": {
                        "anyOf": [{"type": "integer", "minimum": 0}, {"type": "null"}],
                        "default": 0,
                        "description": "Deprecated pagination offset (prefer keyset cursor).",
                    },
                    "include_total": dict(_INCLUDE_TOTAL_PROPERTY),
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
        "get_customer_profile": CanonicalToolDefinition(
            name="get_customer_profile",
            description="Retrieve customer CRM profile details within caller scope.",
            parameters={
                "type": "object",
                "properties": {
                    "customer_id": {
                        "anyOf": [{"type": "string", "format": "uuid"}, {"type": "null"}],
                        "default": None,
                        "description": (
                            "Target customer UUID (required for staff; optional self-lookup "
                            "for customers)."
                        ),
                    },
                },
                "required": [],
                "additionalProperties": False,
            },
        ),
    }


CANONICAL_TOOL_DEFINITIONS: Final[Mapping[str, CanonicalToolDefinition]] = MappingProxyType(
    _build_canonical_schemas()
)
