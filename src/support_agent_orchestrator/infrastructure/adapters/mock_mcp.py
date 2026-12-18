"""Test-only Mock MCP Client double simulating FastMCP Client interface.

FOR TESTING AND DEVELOPMENT PURPOSES ONLY.
DO NOT USE AS A PRODUCTION MCP CONNECTION.

This double enables developing and testing the authenticated MCP infrastructure adapter
without requiring a live MCP server process or Backend services. Its tool schemas come
from the production-owned ``domain.tool_contract`` module; it does not own them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from typing import Any, Final

from support_agent_orchestrator.domain.tool_contract import (
    CANONICAL_TOOL_DEFINITIONS,
)
from support_agent_orchestrator.domain.tool_contract import (
    CANONICAL_TOOL_NAMES as CANONICAL_TOOL_NAMES,
)

VALID_TICKET_STATUSES: Final[frozenset[str]] = frozenset(
    {"open", "in_progress", "resolved", "closed"}
)
VALID_TICKET_PRIORITIES: Final[frozenset[str]] = frozenset({"low", "medium", "high", "urgent"})
VALID_TICKET_CATEGORIES: Final[frozenset[str]] = frozenset(
    {"billing", "technical", "account", "general", "product", "security"}
)
VALID_CHANNELS: Final[frozenset[str]] = frozenset({"web", "chat", "email", "phone"})


def success_response(data: Any) -> dict[str, Any]:
    """Create a standardized successful response envelope matching Contract v3.0."""
    return {
        "success": True,
        "data": data,
        "error": None,
    }


def error_response(code: str, message: str, details: Any = None) -> dict[str, Any]:
    """Create a standardized error response envelope matching Contract v3.0."""
    return {
        "success": False,
        "data": None,
        "error": {
            "code": code,
            "message": message,
            "details": details,
        },
    }


@dataclass
class MockCallToolResult:
    """Simulated CallToolResult mirroring FastMCP client output."""

    content: list[dict[str, Any]]
    structured_content: dict[str, Any]
    data: dict[str, Any]
    is_error: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


class MockMCPClient:
    """Deterministic, test-only MCP client double simulating FastMCP Client interface.

    FOR TESTING AND DEVELOPMENT PURPOSES ONLY.
    DO NOT USE AS A PRODUCTION MCP CONNECTION.

    Key Properties:
    - Stateless with respect to caller credentials (no shared mutable active_token).
    - Supports per-invocation `meta={"authorization": "Bearer <fake-token>"}`.
    - Zero credential storage in instance attributes, state, or returned results.
    - Deterministic execution of the 6 canonical tools and contract error responses.
    """

    def __init__(self, *, require_internal_service_key: str | None = None) -> None:
        self._tools = CANONICAL_TOOL_DEFINITIONS
        self._require_internal_service_key = require_internal_service_key
        self._idempotency_store: dict[str, dict[str, Any]] = {}

    async def __aenter__(self) -> MockMCPClient:
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        pass

    async def list_tools(self) -> list[Any]:
        """Discover tools exposed by the mock MCP server (including probes)."""
        from types import SimpleNamespace

        probe_tools = [
            SimpleNamespace(
                name=probe_name,
                description="Non-business health probe",
                parameters={"type": "object", "properties": {}, "additionalProperties": False},
            )
            for probe_name in ("check_health", "check_liveness", "check_readiness")
        ]
        return [*self._tools.values(), *probe_tools]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        raise_on_error: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> MockCallToolResult:
        """Invoke a tool deterministically with per-call v4.1 context/meta authentication."""
        args = arguments or {}

        # 1. Validate tool exists
        if name not in self._tools:
            return self._build_result(
                error_response(
                    "NOT_FOUND",
                    f"Tool '{name}' is not registered on the MCP server.",
                    details={"tool_name": name},
                ),
                is_error=True,
            )

        # 2. Extract and authenticate request-scoped v4.1 context or legacy token from meta
        auth_error = self._authenticate_meta(name, meta)
        if auth_error is not None:
            return self._build_result(auth_error, is_error=True)

        # 3. Check idempotency replay for mutating tools
        idemp_key = (
            str(args.get("idempotency_key")).strip()
            if args.get("idempotency_key")
            else (
                str(meta.get("idempotency_key")).strip()
                if isinstance(meta, dict) and meta.get("idempotency_key")
                else None
            )
        )
        cache_key = f"{name}:{idemp_key}" if idemp_key else None
        if cache_key and cache_key in self._idempotency_store:
            return self._build_result(self._idempotency_store[cache_key], is_error=False)

        # 4. Check for explicit error triggers passed in arguments
        explicit_error = self._check_explicit_error_triggers(args)
        if explicit_error is not None:
            return self._build_result(explicit_error, is_error=True)

        # 5. Dispatch to tool-specific deterministic handler
        handler = getattr(self, f"_handle_{name}", None)
        if handler is None:
            return self._build_result(
                error_response("INTERNAL_ERROR", f"Handler for tool '{name}' not implemented."),
                is_error=True,
            )

        response_envelope = handler(args, meta)
        is_error = not response_envelope.get("success", False)
        if (
            cache_key
            and not is_error
            and name
            in {
                "create_ticket",
                "update_ticket_status",
                "add_internal_note",
                "add_ticket_message",
                "issue_refund",
            }
        ):
            self._idempotency_store[cache_key] = response_envelope
        return self._build_result(response_envelope, is_error=is_error)

    def _authenticate_meta(
        self,
        tool_name: str,
        meta: dict[str, Any] | None,
    ) -> dict[str, Any] | None:
        """Verify request-scoped v4.1 context + service key (no credential persistence)."""
        if not meta or not isinstance(meta, dict):
            return error_response(
                "UNAUTHORIZED",
                "Authenticated v4.1 caller context or session token is required.",
                details={"error_type": "MissingMetadata"},
            )

        if self._require_internal_service_key is not None:
            if meta.get("internal_service_key") != self._require_internal_service_key:
                return error_response(
                    "UNAUTHORIZED",
                    "Invalid or missing internal service key.",
                    details={"error_type": "InvalidServiceKey"},
                )

        # Preferred v4.1 path: zero-JWT trusted context in meta["context"]
        ctx_payload = meta.get("context")
        if isinstance(ctx_payload, dict):
            perms = list(ctx_payload.get("permissions") or [])
            if "*" in perms:
                return None
            required_map = {
                "get_ticket_details": {"ticket.read:org", "ticket.read:own"},
                "search_tickets": {"ticket.read:org", "ticket.read:own"},
                "count_tickets": {"ticket.read:org", "ticket.read:own"},
                "get_assigned_tickets": {"ticket.read:org"},
                "get_ticket_summary": {"ticket.read:org"},
                "create_ticket": {"ticket.write:org", "ticket.write:own"},
                "update_ticket_status": {
                    "ticket.status:update",
                    "ticket.read:own",
                    "ticket.write:own",
                },
                "get_ticket_messages": {"ticket.read:org", "ticket.read:own"},
                "get_internal_notes": {"ticket.note:read"},
                "add_internal_note": {"ticket.note:write"},
                "add_ticket_message": {"ticket.write:org", "ticket.write:own"},
                "list_invoices": {"ticket.read:org", "refund.issue", "ticket.read:own"},
                "get_invoice_details": {"ticket.read:org", "refund.issue", "ticket.read:own"},
                "issue_refund": {"refund.issue"},
                "search_customers": {"ticket.read:org"},
                "get_customer_profile": {"ticket.read:org", "ticket.read:own"},
            }
            needed = required_map.get(tool_name, set())
            if needed and not needed.intersection(perms):
                return error_response(
                    "FORBIDDEN",
                    f"Permission denied for '{tool_name}'.",
                    details={"error_type": "PermissionDenied", "tool": tool_name},
                )
            return None

        raw_auth = meta.get("authorization") or meta.get("Authorization")
        if not raw_auth or not isinstance(raw_auth, str):
            return error_response(
                "UNAUTHORIZED",
                "A verified caller context via MCP _meta is required.",
                details={"error_type": "MissingAuthorizationHeader"},
            )

        token_str = raw_auth.strip()
        if not token_str.lower().startswith("bearer "):
            return error_response(
                "UNAUTHORIZED",
                "Invalid Authorization scheme: Bearer token is required.",
                details={"error_type": "InvalidScheme"},
            )

        raw_token = token_str[7:].strip()
        if not raw_token or raw_token in ("unauthorized-token", "invalid-token"):
            return error_response(
                "UNAUTHORIZED",
                "Session token is invalid or expired.",
                details={"error_type": "InvalidToken"},
            )

        if raw_token == "forbidden-token":
            return error_response(
                "FORBIDDEN",
                f"Permission denied for '{tool_name}'. Caller lacks required permissions.",
                details={"error_type": "Forbidden", "tool": tool_name},
            )

        # Role-based simulation: customer token lacks staff permissions
        if raw_token == "customer-token":
            if tool_name == "add_internal_note":
                return error_response(
                    "FORBIDDEN",
                    "Only staff with 'ticket.note:write' permission can add internal notes.",
                    details={
                        "error_type": "PermissionDenied",
                        "tool": tool_name,
                        "required_permissions": ["ticket.note:write"],
                    },
                )
            if tool_name == "issue_refund":
                return error_response(
                    "FORBIDDEN",
                    "Only users with 'refund.issue' permission can execute refunds.",
                    details={
                        "error_type": "PermissionDenied",
                        "tool": tool_name,
                        "required_permissions": ["refund.issue"],
                    },
                )

        return None

    def _check_explicit_error_triggers(
        self,
        args: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Check for explicit test-driven error triggers in arguments."""
        trigger = args.get("error_trigger")
        if trigger == "VALIDATION_ERROR":
            return error_response(
                "VALIDATION_ERROR",
                "Deterministic validation failure triggered by test argument.",
                details={"trigger": "VALIDATION_ERROR"},
            )
        if trigger == "BACKEND_UNAVAILABLE":
            return error_response(
                "BACKEND_UNAVAILABLE",
                "Backend service is temporarily unavailable (HTTP 503).",
                details={"service": "support_ai-backend", "retry_after": 5},
            )
        if trigger == "NOT_FOUND":
            return error_response(
                "NOT_FOUND",
                "Resource not found triggered by test argument.",
                details={"trigger": "NOT_FOUND"},
            )
        return None

    # -------------------------------------------------------------------------
    # Canonical Tool Handlers (Deterministic & Synthetic)
    # -------------------------------------------------------------------------

    def _handle_get_ticket_details(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        ticket_id = args.get("ticket_id")
        if not ticket_id or not str(ticket_id).strip():
            return error_response(
                "VALIDATION_ERROR",
                "Field 'ticket_id' is required.",
                details={"missing": ["ticket_id"]},
            )

        str_id = str(ticket_id).strip()

        # Check negative integer ID
        try:
            int_id = int(str_id)
            if int_id <= 0:
                return error_response("VALIDATION_ERROR", "Ticket ID must be greater than zero.")
        except ValueError:
            pass

        if str_id in ("NOT_FOUND", "non-existent", "99999"):
            return error_response(
                "NOT_FOUND",
                f"Ticket with ID '{str_id}' not found.",
                details={"ticket_id": str_id},
            )

        if str_id == "BACKEND_UNAVAILABLE":
            return error_response(
                "BACKEND_UNAVAILABLE",
                "Backend service is temporarily unavailable (HTTP 503).",
                details={"service": "support_ai-backend", "retry_after": 5},
            )

        return success_response(
            {
                "ticket_id": str_id,
                "title": "Cannot access subscription billing invoice",
                "description": "User reported 403 error when downloading PDF invoice.",
                "status": "open",
                "priority": "medium",
                "category": "billing",
                "customer_id": "cust-8821-ab",
                "channel": "web",
                "created_at": "2026-11-28T10:00:00Z",
                "updated_at": "2026-11-29T14:30:00Z",
                "notes": [
                    {
                        "id": "note-1",
                        "note": "Verified customer subscription active in Stripe.",
                        "created_at": "2026-11-28T10:15:00Z",
                    }
                ],
            }
        )

    def _handle_search_tickets(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        status = args.get("status")
        if status and status not in VALID_TICKET_STATUSES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid status '{status}'. Must be one of {sorted(VALID_TICKET_STATUSES)}.",
            )

        priority = args.get("priority")
        if priority and priority not in VALID_TICKET_PRIORITIES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid priority '{priority}'. Must be one of {sorted(VALID_TICKET_PRIORITIES)}.",
            )

        limit = args.get("page_size") if args.get("page_size") is not None else args.get("limit", 10)
        offset = args.get("offset", 0)

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 50:
            return error_response(
                "VALIDATION_ERROR", "Field 'limit' must be an integer between 1 and 50."
            )
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            return error_response(
                "VALIDATION_ERROR",
                "Field 'offset' must be a non-negative integer.",
            )

        query = args.get("query")
        category = args.get("category")
        channel = args.get("channel")
        if channel and str(channel).lower() not in VALID_CHANNELS:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid channel '{channel}'. Must be one of {sorted(VALID_CHANNELS)}.",
            )
        if args.get("unassigned_only") and (
            args.get("assigned_to_me") or args.get("assigned_agent_id")
        ):
            return error_response(
                "VALIDATION_ERROR",
                "Cannot combine 'unassigned_only' with 'assigned_to_me' or 'assigned_agent_id'.",
            )

        items = [
            {
                "id": "769a2504-7c6c-5950-88f9-6382cfeafd12",
                "ticket_id": "TCK-1001",
                "title": f"Matching query: {query}"
                if query
                else "Subscription billing invoice issue",
                "status": status or "open",
                "priority": priority or "medium",
                "category": category or "billing",
                "channel": str(channel).lower() if channel else "web",
                "product_name": args.get("product_name") or "AI Assistant Copilot",
                "created_at": "2026-11-30T16:00:00Z",
            }
        ]
        sort_order = str(args.get("sort_order") or "created_at_desc")
        return success_response(
            {
                "items": items,
                "total_count": 1 if args.get("include_total", True) else None,
                "page_size": limit,
                "returned_count": len(items),
                "has_next": False,
                "has_previous": bool(args.get("cursor")),
                "next_cursor": None,
                "previous_cursor": None,
                "applied_filters": {
                    "query": query,
                    "status": status,
                    "priority": priority,
                    "category": category,
                    "channel": str(channel).lower() if channel else None,
                },
                "sort_order": sort_order,
            }
        )

    def _handle_count_tickets(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        status = args.get("status")
        if status and status not in VALID_TICKET_STATUSES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid status '{status}'. Must be one of {sorted(VALID_TICKET_STATUSES)}.",
            )
        priority = args.get("priority")
        if priority and priority not in VALID_TICKET_PRIORITIES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid priority '{priority}'. Must be one of {sorted(VALID_TICKET_PRIORITIES)}.",
            )
        payload: dict[str, Any] = {
            "total_count": 12 if not status else 5,
            "partial": False,
            "applied_filters": {
                "query": args.get("query"),
                "status": status,
                "priority": priority,
                "category": args.get("category"),
            },
        }
        if args.get("include_breakdown"):
            payload["by_status"] = {"open": 5, "in_progress": 3, "resolved": 4}
            payload["by_priority"] = {"medium": 7, "high": 5}
            payload["by_category"] = {"billing": 6, "technical": 6}
            payload["by_channel"] = {"web": 6, "chat": 6}
        return success_response(payload)

    def _handle_get_assigned_tickets(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        status = args.get("status")
        if status and status not in VALID_TICKET_STATUSES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid status '{status}'. Must be one of {sorted(VALID_TICKET_STATUSES)}.",
            )
        priority = args.get("priority")
        if priority and priority not in VALID_TICKET_PRIORITIES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid priority '{priority}'. Must be one of {sorted(VALID_TICKET_PRIORITIES)}.",
            )
        limit = args.get("page_size") if args.get("page_size") is not None else args.get("limit", 10)
        offset = args.get("offset", 0)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 50:
            return error_response(
                "VALIDATION_ERROR", "Field 'limit' must be an integer between 1 and 50."
            )
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            return error_response(
                "VALIDATION_ERROR", "Field 'offset' must be a non-negative integer."
            )
        unassigned_only = bool(args.get("unassigned_only", False))
        agent_id = (
            None
            if unassigned_only
            else (args.get("agent_id") or "bbbbbbb1-1111-1111-1111-111111111111")
        )
        items = [
            {
                "id": "TCK-1001" if not unassigned_only else "TCK-1002",
                "ticket_id": "TCK-1001" if not unassigned_only else "TCK-1002",
                "assigned_agent_id": agent_id,
                "title": (
                    "Unassigned backlog ticket"
                    if unassigned_only
                    else "Assigned ticket for support agent"
                ),
                "status": status or "open",
                "priority": priority or "high",
                "category": (args.get("category") or "billing"),
                "created_at": "2026-11-30T16:00:00Z",
            }
        ]
        return success_response(
            {
                "items": items,
                "total_count": 1 if args.get("include_total", True) else None,
                "page_size": limit,
                "returned_count": len(items),
                "has_next": False,
                "has_previous": bool(args.get("cursor")),
                "next_cursor": None,
                "previous_cursor": None,
                "applied_filters": {"unassigned_only": unassigned_only, "status": status, "priority": priority},
                "sort_order": str(args.get("sort_order") or "created_at_desc"),
            }
        )

    def _handle_get_ticket_summary(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        days = args.get("days")
        if days is not None and (
            isinstance(days, bool) or not isinstance(days, int) or days < 1 or days > 365
        ):
            return error_response(
                "VALIDATION_ERROR", "'days' must be an integer between 1 and 365."
            )
        status = args.get("status")
        if status and str(status).lower() not in VALID_TICKET_STATUSES:
            return error_response("VALIDATION_ERROR", f"Invalid status '{status}'.")
        category = args.get("category")
        if category and str(category).lower() not in VALID_TICKET_CATEGORIES:
            return error_response("VALIDATION_ERROR", f"Invalid category '{category}'.")
        priority = args.get("priority")
        if priority and str(priority).lower() not in VALID_TICKET_PRIORITIES:
            return error_response("VALIDATION_ERROR", f"Invalid priority '{priority}'.")
        channel = args.get("channel")
        if channel and str(channel).lower() not in VALID_CHANNELS:
            return error_response("VALIDATION_ERROR", f"Invalid channel '{channel}'.")
        return success_response(
            {
                "org_id": "11111111-1111-1111-1111-111111111111",
                "filters": {
                    "days": days,
                    "status": str(status).lower() if status else None,
                    "category": str(category).lower() if category else None,
                    "priority": str(priority).lower() if priority else None,
                    "channel": str(channel).lower() if channel else None,
                    "assigned_agent_id": args.get("assigned_agent_id"),
                },
                "total_tickets": 12,
                "unassigned_count": 3,
                "by_status": {"open": 5, "in_progress": 3, "resolved": 4},
                "by_priority": {"medium": 7, "high": 5},
                "by_category": {"billing": 6, "technical": 6},
                "by_channel": {"web": 6, "chat": 6},
                "avg_csat_rating": "4.50",
                "avg_first_response_minutes": "15.00",
                "avg_resolution_minutes": "120.00",
            }
        )

    def _handle_create_ticket(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        title = (args.get("title") or args.get("subject") or "").strip()
        description = (args.get("description") or "").strip()

        if len(title) < 3:
            return error_response(
                "VALIDATION_ERROR",
                "Ticket title must be at least 3 characters.",
                details={"field": "title", "min_length": 3},
            )
        if len(description) < 5:
            return error_response(
                "VALIDATION_ERROR",
                "Ticket description must be at least 5 characters.",
                details={"field": "description", "min_length": 5},
            )

        category = args.get("category", "general")
        if category not in VALID_TICKET_CATEGORIES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid category '{category}'. Must be one of {sorted(VALID_TICKET_CATEGORIES)}.",
            )

        priority = args.get("priority", "medium")
        if priority not in VALID_TICKET_PRIORITIES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid priority '{priority}'. Must be one of {sorted(VALID_TICKET_PRIORITIES)}.",
            )

        channel = args.get("channel", "web")
        if channel not in VALID_CHANNELS:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid channel '{channel}'. Must be one of {sorted(VALID_CHANNELS)}.",
            )

        return success_response(
            {
                "ticket_id": "TCK-9001",
                "title": title,
                "description": description,
                "status": "open",
                "priority": priority,
                "category": category,
                "channel": channel,
                "customer_id": args.get("customer_id", "cust-auto"),
                "product_name": args.get("product_name"),
                "created_at": "2026-11-30T16:00:00Z",
            }
        )

    def _handle_update_ticket_status(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        ticket_id = args.get("ticket_id")
        if not ticket_id or not str(ticket_id).strip():
            return error_response(
                "VALIDATION_ERROR",
                "Field 'ticket_id' is required.",
                details={"missing": ["ticket_id"]},
            )

        status = args.get("status")
        if not status or status not in VALID_TICKET_STATUSES:
            return error_response(
                "VALIDATION_ERROR",
                f"Invalid status '{status}'. Must be one of {sorted(VALID_TICKET_STATUSES)}.",
            )

        str_id = str(ticket_id).strip()
        if str_id in ("NOT_FOUND", "non-existent", "99999"):
            return error_response(
                "NOT_FOUND",
                f"Ticket with ID '{str_id}' not found.",
                details={"ticket_id": str_id},
            )

        return success_response(
            {
                "ticket_id": str_id,
                "previous_status": "open",
                "new_status": status,
                "resolution": args.get("resolution") or "Status updated by specialist workflow.",
                "updated_at": "2026-11-30T16:05:00Z",
            }
        )

    def _handle_add_internal_note(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        ticket_id = args.get("ticket_id")
        if not ticket_id or not str(ticket_id).strip():
            return error_response(
                "VALIDATION_ERROR",
                "Field 'ticket_id' is required.",
                details={"missing": ["ticket_id"]},
            )

        note = args.get("note")
        if not note or not str(note).strip():
            return error_response(
                "VALIDATION_ERROR",
                "Field 'note' must not be empty.",
                details={"missing": ["note"]},
            )

        str_note = str(note).strip()
        if len(str_note) > 10000:
            return error_response(
                "VALIDATION_ERROR",
                "Note length cannot exceed 10000 characters.",
            )

        str_id = str(ticket_id).strip()
        if str_id in ("NOT_FOUND", "non-existent", "99999"):
            return error_response(
                "NOT_FOUND",
                f"Ticket with ID '{str_id}' not found.",
                details={"ticket_id": str_id},
            )

        return success_response(
            {
                "ticket_id": str_id,
                "note_id": "note-9901",
                "note": str_note,
                "created_at": "2026-11-30T16:10:00Z",
            }
        )

    def _handle_get_ticket_messages(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        ticket_id = args.get("ticket_id")
        if not ticket_id or not str(ticket_id).strip():
            return error_response("VALIDATION_ERROR", "Field 'ticket_id' is required.")
        str_id = str(ticket_id).strip()
        if str_id in ("NOT_FOUND", "non-existent", "99999"):
            return error_response("NOT_FOUND", f"Ticket with ID '{str_id}' not found.")
        page_size = args.get("page_size") if args.get("page_size") is not None else args.get("limit", 50)
        items = [
            {
                "id": "msg-1001",
                "org_id": "11111111-1111-1111-1111-111111111111",
                "ticket_id": str_id,
                "sender_type": "customer",
                "sender_id": "ccccccc1-1111-1111-1111-111111111111",
                "body": "Please check my recent subscription invoice.",
                "created_at": "2026-11-30T16:05:00Z",
            }
        ]
        return success_response(
            {
                "items": items,
                "total_count": 1 if args.get("include_total", True) else None,
                "page_size": int(page_size or 50),
                "returned_count": len(items),
                "has_next": False,
                "has_previous": bool(args.get("cursor")),
                "next_cursor": None,
                "previous_cursor": None,
                "applied_filters": {"ticket_id": str_id},
                "sort_order": str(args.get("sort_order") or "created_at_asc"),
            }
        )

    def _handle_get_internal_notes(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        ticket_id = args.get("ticket_id")
        if not ticket_id or not str(ticket_id).strip():
            return error_response("VALIDATION_ERROR", "Field 'ticket_id' is required.")
        str_id = str(ticket_id).strip()
        if str_id in ("NOT_FOUND", "non-existent", "99999"):
            return error_response("NOT_FOUND", f"Ticket with ID '{str_id}' not found.")
        page_size = args.get("page_size") if args.get("page_size") is not None else args.get("limit", 50)
        items = [
            {
                "id": "note-9901",
                "ticket_id": str_id,
                "author_id": "bbbbbbb1-1111-1111-1111-111111111111",
                "note": "Checked account billing logs.",
                "created_at": "2026-11-30T16:10:00Z",
            }
        ]
        return success_response(
            {
                "items": items,
                "total_count": 1 if args.get("include_total", True) else None,
                "page_size": int(page_size or 50),
                "returned_count": len(items),
                "has_next": False,
                "has_previous": bool(args.get("cursor")),
                "next_cursor": None,
                "previous_cursor": None,
                "applied_filters": {"ticket_id": str_id},
                "sort_order": str(args.get("sort_order") or "created_at_asc"),
            }
        )

    def _handle_add_ticket_message(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        ticket_id = args.get("ticket_id")
        body = args.get("body")
        if not ticket_id or not str(ticket_id).strip():
            return error_response("VALIDATION_ERROR", "Field 'ticket_id' is required.")
        if not body or not str(body).strip():
            return error_response("VALIDATION_ERROR", "Field 'body' is required.")
        str_id = str(ticket_id).strip()
        if str_id in ("NOT_FOUND", "non-existent", "99999"):
            return error_response("NOT_FOUND", f"Ticket with ID '{str_id}' not found.")
        sender_type = str(args.get("sender_type") or "ai_agent").strip().lower()
        return success_response(
            {
                "id": f"msg-{len(self._idempotency_store) + 1}",
                "ticket_id": str_id,
                "sender_type": sender_type,
                "body": str(body).strip(),
                "created_at": "2026-11-30T16:12:00Z",
            }
        )

    def _handle_issue_refund(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        invoice_id = args.get("invoice_id")
        if not invoice_id or not str(invoice_id).strip():
            return error_response(
                "VALIDATION_ERROR",
                "Field 'invoice_id' is required.",
                details={"missing": ["invoice_id"]},
            )

        amount_val = args.get("amount")
        if amount_val is None:
            return error_response(
                "VALIDATION_ERROR",
                "Field 'amount' is required.",
                details={"missing": ["amount"]},
            )

        try:
            amount_decimal = Decimal(str(amount_val))
            if amount_decimal <= Decimal("0"):
                return error_response(
                    "VALIDATION_ERROR", "Refund amount must be greater than zero."
                )
        except (InvalidOperation, TypeError):
            return error_response("VALIDATION_ERROR", f"Invalid refund amount '{amount_val}'.")

        reason = args.get("reason")
        if not reason or len(str(reason).strip()) < 3:
            return error_response(
                "VALIDATION_ERROR",
                "Reason must be at least 3 characters.",
                details={"field": "reason", "min_length": 3},
            )

        idempotency_key = args.get("idempotency_key")
        if not idempotency_key or len(str(idempotency_key).strip()) < 8:
            return error_response(
                "VALIDATION_ERROR",
                "Idempotency key must be at least 8 characters.",
                details={"field": "idempotency_key", "min_length": 8},
            )

        str_inv_id = str(invoice_id).strip()
        if str_inv_id in ("NOT_FOUND", "inv-not-found"):
            return error_response(
                "NOT_FOUND",
                f"Invoice '{str_inv_id}' not found.",
                details={"invoice_id": str_inv_id},
            )

        if str_inv_id == "BACKEND_UNAVAILABLE":
            return error_response(
                "BACKEND_UNAVAILABLE",
                "Backend service is temporarily unavailable (HTTP 503).",
                details={"service": "support_ai-backend", "retry_after": 5},
            )

        # High-value refunds (> $100.00) require approval
        approval_token = args.get("approval_token")
        if amount_decimal > Decimal("100.00"):
            if not approval_token or approval_token in (
                "pending",
                "REQUIRES_APPROVAL",
            ):
                return error_response(
                    "REQUIRES_APPROVAL",
                    "Refunds exceeding $100.00 require human-in-the-loop admin approval.",
                    details={
                        "amount": float(amount_decimal),
                        "threshold": 100.0,
                        "requires_approval": True,
                    },
                )

        return success_response(
            {
                "refund_id": "ref-5544-zz",
                "invoice_id": str_inv_id,
                "amount": float(amount_decimal),
                "currency": "USD",
                "status": "processed",
                "idempotency_key": str(idempotency_key),
                "processed_at": "2026-11-30T16:15:00Z",
            }
        )

    def _handle_list_invoices(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        status = args.get("status")
        if status and status not in {"paid", "pending", "refunded", "partially_refunded"}:
            return error_response("VALIDATION_ERROR", f"Invalid invoice status '{status}'.")
        limit = args.get("page_size") if args.get("page_size") is not None else args.get("limit", 10)
        items = [
            {
                "id": "3b62e5dd-bf14-5ab9-bb03-6abd9fe3395f",
                "org_id": "11111111-1111-1111-1111-111111111111",
                "customer_id": (
                    args.get("customer_id") or "ccccccc2-2222-2222-2222-222222222222"
                ),
                "ticket_id": args.get("ticket_id") or "769a2504-7c6c-5950-88f9-6382cfeafd12",
                "product_name": args.get("product_name") or "AI Assistant Copilot",
                "amount": "500.00",
                "currency": "USD",
                "status": status or "paid",
                "refunded_amount": "0.00",
                "remaining_balance": "500.00",
                "refund_eligible": True,
                "created_at": "2026-11-20T10:00:00Z",
                "updated_at": "2026-11-20T10:00:00Z",
            }
        ]
        return success_response(
            {
                "items": items,
                "total_count": 1 if args.get("include_total", True) else None,
                "page_size": int(limit or 10),
                "returned_count": len(items),
                "has_next": False,
                "has_previous": bool(args.get("cursor")),
                "next_cursor": None,
                "previous_cursor": None,
                "applied_filters": {"status": status},
                "sort_order": str(args.get("sort_order") or "created_at_desc"),
            }
        )

    def _handle_get_invoice_details(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        invoice_id = args.get("invoice_id")
        if not invoice_id or not str(invoice_id).strip():
            return error_response("VALIDATION_ERROR", "Field 'invoice_id' is required.")
        str_inv_id = str(invoice_id).strip()
        if str_inv_id in ("NOT_FOUND", "inv-not-found"):
            return error_response("NOT_FOUND", f"Invoice '{str_inv_id}' not found.")
        return success_response(
            {
                "id": str_inv_id,
                "org_id": "11111111-1111-1111-1111-111111111111",
                "customer_id": "ccccccc2-2222-2222-2222-222222222222",
                "ticket_id": "769a2504-7c6c-5950-88f9-6382cfeafd12",
                "product_name": "AI Assistant Copilot",
                "amount": "500.00",
                "currency": "USD",
                "status": "paid",
                "refunded_amount": "0.00",
                "remaining_balance": "500.00",
                "refund_eligible": True,
                "created_at": "2026-11-20T10:00:00Z",
                "updated_at": "2026-11-20T10:00:00Z",
            }
        )

    def _handle_search_customers(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        limit = args.get("page_size") if args.get("page_size") is not None else args.get("limit", 10)
        offset = args.get("offset", 0)
        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 or limit > 50:
            return error_response("VALIDATION_ERROR", "Field 'limit' must be 1-50.")
        if not isinstance(offset, int) or isinstance(offset, bool) or offset < 0:
            return error_response("VALIDATION_ERROR", "Field 'offset' must be >= 0.")
        query = args.get("query")
        items = [
            {
                "id": "ccccccc2-2222-2222-2222-222222222222",
                "org_id": "11111111-1111-1111-1111-111111111111",
                "user_id": "ccccccc1-1111-1111-1111-111111111111",
                "full_name": f"Charlie Lean ({query})" if query else "Charlie Lean",
                "email": "charlie@customer.com",
                "phone": "+1-555-0101",
                "age": 29,
                "gender": "non-binary",
                "metadata": {"tier": "enterprise", "region": "us-east"},
                "created_at": "2026-11-20T10:00:00Z",
                "updated_at": "2026-11-20T10:00:00Z",
            }
        ]
        return success_response(
            {
                "items": items,
                "total_count": 1 if args.get("include_total", True) else None,
                "page_size": limit,
                "returned_count": len(items),
                "has_next": False,
                "has_previous": bool(args.get("cursor")),
                "next_cursor": None,
                "previous_cursor": None,
                "applied_filters": {"query": query},
                "sort_order": str(args.get("sort_order") or "created_at_desc"),
            }
        )

    def _handle_get_customer_profile(
        self,
        args: dict[str, Any],
        _meta: dict[str, Any] | None,
    ) -> dict[str, Any]:
        cid = str(args.get("customer_id") or "ccccccc2-2222-2222-2222-222222222222").strip()
        if cid in ("NOT_FOUND", "cust-not-found"):
            return error_response("NOT_FOUND", f"Customer '{cid}' not found.")
        return success_response(
            {
                "id": cid,
                "org_id": "11111111-1111-1111-1111-111111111111",
                "user_id": "ccccccc1-1111-1111-1111-111111111111",
                "full_name": "Charlie Lean",
                "email": "charlie@customer.com",
                "phone": "+1-555-0101",
                "age": 29,
                "gender": "non-binary",
                "metadata": {"tier": "enterprise", "region": "us-east"},
                "created_at": "2026-11-20T10:00:00Z",
                "updated_at": "2026-11-20T10:00:00Z",
            }
        )

    def _build_result(
        self,
        response_envelope: dict[str, Any],
        is_error: bool = False,
    ) -> MockCallToolResult:
        """Construct a MockCallToolResult ensuring zero credential leakage."""
        serialized = json.dumps(response_envelope)
        content_block = {"type": "text", "text": serialized}
        return MockCallToolResult(
            content=[content_block],
            structured_content=response_envelope,
            data=response_envelope,
            is_error=is_error,
            meta={"io.modelcontextprotocol/mock": True},
        )
