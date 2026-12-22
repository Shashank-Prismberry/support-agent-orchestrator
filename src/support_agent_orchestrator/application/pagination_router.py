"""Deterministic pre-LLM query routing and conversational pagination state handler."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import re
from typing import Any
from urllib.parse import urlencode

from langchain_core.messages import AnyMessage

from support_agent_orchestrator.application.domain_classifier import HybridDomainClassifier
from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.ports.mcp import MCPClientError, MCPToolClient
from support_agent_orchestrator.ports.pagination import (
    ConversationPaginationState,
    PaginationStateRepository,
    compute_caller_ticket_scope_hash,
)

DEFAULT_ROUTER_PAGE_SIZE = 10
DEFAULT_ROUTER_MAX_PAGE_SIZE = 50

_ORDINAL_WORDS: dict[str, int] = {
    "first": 1,
    "second": 2,
    "third": 3,
    "fourth": 4,
    "fifth": 5,
    "sixth": 6,
    "seventh": 7,
    "eighth": 8,
    "ninth": 9,
    "tenth": 10,
    "eleventh": 11,
    "twelfth": 12,
    "thirteenth": 13,
    "fourteenth": 14,
    "fifteenth": 15,
    "sixteenth": 16,
    "seventeenth": 17,
    "eighteenth": 18,
    "nineteenth": 19,
    "twentieth": 20,
}

_OPEN_ORDINAL_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:open|show|view|get|display|inspect|pull\s+up)\s+"
    r"(?:details\s+(?:for|of)\s+)?(?:the\s+)?"
    r"(?P<ord>first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|"
    r"eleventh|twelfth|thirteenth|fourteenth|fifteenth|sixteenth|seventeenth|"
    r"eighteenth|nineteenth|twentieth|last|\d{1,2}(?:st|nd|rd|th)?)\s+"
    r"(?:ticket|item|one)(?:\s+details)?[\s?!.]*$"
)
_OPEN_HASH_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:open|show|view|get|inspect)\s+(?:ticket\s+)?#(?P<num>\d{1,2})[\s?!.]*$"
)
_SUMMARIZE_PAGE_RE = re.compile(
    r"(?i)^(?:please\s+)?summarize\s+(?:these|those|them|the\s+"
    r"(?:displayed|current|above|visible)(?:\s+page)?)(?:\s+tickets?)?[\s?!.]*$"
)
_NEXT_PAGE_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:(?:show|load|get)\s+)?(?:(?:the\s+)?next"
    r"(?:\s+(?:page|set|results?|(?P<size>\d{1,3})))?"
    r"|(?:show|load|give\s+me)?\s*more(?:\s+(?:tickets?|results?|records?))?)[\s?!.]*$"
)
_PREV_PAGE_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:(?:go\s+)?back(?:\s+(?:a\s+page|to\s+(?:the\s+)?previous(?:\s+page)?))?"
    r"|(?:show|load)?\s*(?:the\s+)?prev(?:ious)?(?:\s+(?:page|set|(?P<size>\d{1,3})))?)[\s?!.]*$"
)
_EXPORT_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:export|download)\s+(?:all\s+|my\s+|our\s+|the\s+)?"
    r"(?:(?:open|in[\s_-]?progress|resolved|closed|low|medium|high|urgent|critical|"
    r"billing|technical|account|general|product|security|unassigned)\s+)*tickets?"
    r"(?:\s+(?:as\s+|to\s+|in\s+)?(?P<fmt>csv|json))?[\s?!.]*$"
)
_COUNT_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:how\s+many|count(?:\s+of)?|what\s+is\s+the\s+(?:total\s+)?"
    r"(?:count|number)\s+of|total\s+(?:count|number)\s+of|number\s+of|tell\s+me\s+how\s+many)\b"
    r".*\btickets?\b"
)
_AGG_SUMMARY_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:summarize|give\s+(?:me\s+)?(?:a\s+)?summary\s+of|"
    r"what\s+is\s+the\s+summary\s+of|summary\s+of|breakdown\s+of|"
    r"ticket\s+(?:queue\s+)?summary(?:\s+for)?)\s+"
    r"(?:all\s+|our\s+|my\s+|the\s+)?"
    r"(?:(?:open|in[\s_-]?progress|resolved|closed|low|medium|high|urgent|critical|"
    r"billing|technical|account|general|product|security|unassigned|assigned)\s+)*tickets?"
    r"(?:\s+(?:from\s+|over\s+|in\s+)?(?:the\s+)?(?:last|past)\s+(?P<days>\d{1,3})\s+days?)?[\s?!.]*$"
)
_LIST_TICKETS_RE = re.compile(
    r"(?i)^(?:(?:please|can\s+you|could\s+you|would\s+you)\s+(?:please\s+)?)?(?:(?:show|list|get|find|display|view|fetch|pull\s+up)\s+"
    r"(?:me\s+|all\s+|only\s+|my\s+|our\s+|the\s+)?|(?:what\s+are|which\s+are)\s+(?:my\s+|our\s+|the\s+)?)"
    r"(?:(?:first|top|latest|newest|oldest|all|only|my|assigned|unassigned|"
    r"open|in[\s_-]?progress|resolved|closed|low|medium|high[\s-]?priority|high|urgent|critical|"
    r"billing|technical|account|general|product|security|chat|web|email|phone|\d{1,3})\s+)*"
    r"tickets?(?:\s+(?:assigned\s+to\s+me|from\s+(?:chat|web|email|phone)|"
    r"(?:oldest|newest|latest)\s+first))?[\s?!.]*$"
)
_DISQUALIFYING_COMPLEX_RE = re.compile(
    r"(?i)(?:\b(?:internal\s+notes?|notes?|messages?|invoice|refund|policy|policies|"
    r"how\s+(?:do|to|can)|why|create|update|close|resolve|add|post|draft|rewrite|translate|"
    r"charlie'?s|bob'?s|alice'?s)\b|[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})"
)
_EXPLICIT_SIZE_RE = re.compile(r"(?i)\b(?:next|first|top|show|limit|page\s+size)\s+(\d{1,3})\b")


@dataclass(frozen=True)
class PaginationRouterOutcome:
    """Fast-path deterministic response produced without invoking LLM planning/generation."""

    response_text: str
    tool_used: str | None = None
    structured_result: dict[str, Any] = field(default_factory=dict)
    citations: list[dict[str, Any]] = field(default_factory=list)


def _format_short_id(raw_id: Any) -> str:
    text = str(raw_id or "").strip()
    if not text:
        return ""
    if text.upper().startswith("TCK-"):
        return text
    return f"#{text[:8]}"


def _is_staff_user(user_context: TrustedUserContext) -> bool:
    return user_context.has_permission("ticket.read:org") or user_context.has_permission("*")


def _sanitize_ticket_item(item: Mapping[str, Any], *, include_customer: bool) -> dict[str, Any]:
    raw_id = str(item.get("id") or item.get("ticket_id") or "").strip()
    clean: dict[str, Any] = {
        "id": raw_id,
        "short_id": _format_short_id(raw_id),
        "title": str(item.get("title") or item.get("subject") or "Untitled Ticket").strip(),
        "status": str(item.get("status") or "open").strip(),
        "priority": str(item.get("priority") or "medium").strip(),
        "category": str(item.get("category") or "general").strip(),
        "channel": str(item.get("channel") or "web").strip(),
        "created_at": item.get("created_at"),
        "updated_at": item.get("updated_at"),
        "product_name": item.get("product_name"),
    }
    if include_customer:
        if item.get("customer_name"):
            clean["customer_name"] = str(item["customer_name"])
        if item.get("customer_email"):
            clean["customer_email"] = str(item["customer_email"])
        if item.get("customer_id"):
            clean["customer_id"] = str(item["customer_id"])
    return clean


def build_ticket_list_ui_result(
    *,
    tool_name: str,
    data: Mapping[str, Any],
    call_arguments: Mapping[str, Any] | None = None,
    user_context: TrustedUserContext,
    fast_path: bool = False,
) -> dict[str, Any]:
    """Build sanitized `ticket_list` structured UI payload from a ticket-list MCP response."""
    is_staff = _is_staff_user(user_context)
    raw_items = list(data.get("items") or [])
    clean_items = [_sanitize_ticket_item(item, include_customer=is_staff) for item in raw_items]
    total_count = data.get("total_count")
    has_next = bool(data.get("has_next"))
    has_previous = bool(data.get("has_previous"))
    next_cursor = data.get("next_cursor")
    previous_cursor = data.get("previous_cursor")
    returned_count = len(clean_items)
    args = call_arguments or {}
    raw_page_size = args.get("page_size") or args.get("limit") or data.get("page_size") or 10
    try:
        page_size = max(1, min(50, int(raw_page_size)))
    except (TypeError, ValueError):
        page_size = 10
    sort_order = str(args.get("sort_order") or "created_at_desc")
    applied_filters: dict[str, Any] = {}
    for key in (
        "query",
        "status",
        "priority",
        "category",
        "channel",
        "customer_id",
        "assigned_to_me",
        "assigned_agent_id",
        "unassigned_only",
    ):
        val = args.get(key)
        if val is not None and val is not False and val != "":
            applied_filters[key] = val
    if tool_name == "get_assigned_tickets" and not applied_filters.get("assigned_to_me"):
        applied_filters["assigned_to_me"] = True

    range_start = 1 if returned_count > 0 else 0
    range_end = returned_count
    citations = _build_ticket_citations(clean_items)
    return {
        "type": "ticket_list",
        "resource_type": "tickets",
        "tool_name": tool_name,
        "items": clean_items,
        "total_count": total_count,
        "page_size": page_size,
        "returned_count": returned_count,
        "range_start": range_start,
        "range_end": range_end,
        "has_next": has_next,
        "has_previous": has_previous,
        "next_cursor": next_cursor,
        "previous_cursor": previous_cursor,
        "applied_filters": applied_filters,
        "sort_order": sort_order,
        "is_staff_view": is_staff,
        "citations": citations,
        "fast_path": fast_path,
    }


def _build_ticket_citations(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    citations: list[dict[str, Any]] = []
    for item in items:
        raw_id = str(item.get("id") or item.get("ticket_id") or "").strip()
        if not raw_id:
            continue
        title = str(item.get("title") or item.get("subject") or "Ticket match").strip()
        citations.append(
            {
                "source_type": "ticket",
                "identifier": raw_id,
                "short_id": _format_short_id(raw_id),
                "summary": f"{_format_short_id(raw_id)}: {title}"[:500],
            }
        )
    return citations


def _parse_ticket_filters(
    text: str,
    *,
    is_staff: bool,
    base_filters: Mapping[str, Any] | None = None,
    base_sort: str = "created_at_desc",
    default_page_size: int = DEFAULT_ROUTER_PAGE_SIZE,
    max_page_size: int = DEFAULT_ROUTER_MAX_PAGE_SIZE,
) -> tuple[dict[str, Any], str, int]:
    lowered = text.lower()
    refine = bool(re.search(r"\bonly\b", lowered)) and isinstance(base_filters, Mapping)
    filters: dict[str, Any] = dict(base_filters) if refine and base_filters is not None else {}

    if re.search(r"\bin[\s_-]?progress\b", lowered):
        filters["status"] = "in_progress"
    elif re.search(r"\bresolved\b", lowered):
        filters["status"] = "resolved"
    elif re.search(r"\bclosed\b", lowered):
        filters["status"] = "closed"
    elif re.search(r"\bopen\b", lowered):
        filters["status"] = "open"

    if re.search(r"\b(?:urgent|critical)\b", lowered):
        filters["priority"] = "urgent"
    elif re.search(r"\bhigh(?:[\s-]?priority)?\b", lowered):
        filters["priority"] = "high"
    elif re.search(r"\bmedium(?:[\s-]?priority)?\b", lowered):
        filters["priority"] = "medium"
    elif re.search(r"\blow(?:[\s-]?priority)?\b", lowered):
        filters["priority"] = "low"

    for category in ("billing", "technical", "account", "general", "product", "security"):
        if re.search(rf"\b{category}\b", lowered):
            filters["category"] = category
            break

    for channel in ("chat", "web", "email", "phone"):
        if re.search(rf"\bfrom\s+{channel}\b|\b{channel}\s+tickets?\b", lowered):
            filters["channel"] = channel
            break

    if is_staff:
        if re.search(r"\bassigned\s+to\s+me\b|\bmy\s+assigned\b", lowered):
            filters["assigned_to_me"] = True
            filters.pop("unassigned_only", None)
        elif re.search(r"\bunassigned\b", lowered):
            filters["unassigned_only"] = True
            filters.pop("assigned_to_me", None)

    sort_order = base_sort if refine else "created_at_desc"
    if re.search(r"\b(?:oldest|earliest|oldest\s+first|ascending)\b", lowered):
        sort_order = "created_at_asc"
    elif re.search(r"\b(?:latest|newest|most\s+recent|descending)\b", lowered):
        sort_order = "created_at_desc"

    page_size = default_page_size
    size_match = _EXPLICIT_SIZE_RE.search(lowered)
    if size_match:
        page_size = max(1, min(max_page_size, int(size_match.group(1))))

    return {k: v for k, v in filters.items() if v is not None and v is not False}, sort_order, page_size


def _parse_ordinal(raw_ord: str, displayed_count: int) -> int | None:
    cleaned = raw_ord.strip().lower()
    if cleaned == "last":
        return displayed_count if displayed_count > 0 else None
    if cleaned in _ORDINAL_WORDS:
        return _ORDINAL_WORDS[cleaned]
    digits = re.sub(r"(?:st|nd|rd|th)$", "", cleaned)
    if digits.isdigit():
        return int(digits)
    return None


def _compute_next_range(
    *,
    direction: str | None,
    prev_state: ConversationPaginationState | None,
    returned_count: int,
    total_count: int | None,
) -> tuple[int, int]:
    if returned_count <= 0:
        return 0, 0
    if direction == "next" and prev_state is not None and prev_state.range_end > 0:
        start = prev_state.range_end + 1
        end = start + returned_count - 1
        return start, end
    if direction == "prev" and prev_state is not None and prev_state.range_start > 1:
        end = max(returned_count, prev_state.range_start - 1)
        start = max(1, end - returned_count + 1)
        return start, end
    if direction == "prev" and prev_state is not None:
        return 1, returned_count
    if total_count == 0:
        return 0, 0
    return 1, returned_count


def _format_ticket_list_prose(
    *,
    items: Sequence[Mapping[str, Any]],
    range_start: int,
    range_end: int,
    total_count: int | None,
    has_next: bool,
    applied_filters: Mapping[str, Any],
) -> str:
    if not items:
        if applied_filters:
            return "No matching tickets were found for those filters."
        return "No matching tickets were found."

    if total_count is None:
        header = f"Showing tickets {range_start}–{range_end} (exact total unavailable; more results {'exist' if has_next else 'may exist'}):"
    else:
        header = f"Showing tickets {range_start}–{range_end} of {total_count} matching tickets:"

    lines = [header]
    for idx, item in enumerate(items, start=1):
        line = (
            f"{idx}. [{item.get('short_id') or _format_short_id(item.get('id'))}] "
            f"{item.get('title')} — {item.get('status')} | {item.get('priority')}"
        )
        if item.get("customer_name"):
            line += f" | Customer: {item['customer_name']}"
        lines.append(line)

    if has_next:
        lines.append("Say \"next\", \"next 20\", or ask to \"open the third ticket\" to continue.")
    return "\n".join(lines)


def _format_breakdown(label: str, counts: Any) -> str | None:
    if not isinstance(counts, Mapping) or not counts:
        return None
    formatted = ", ".join(f"{k}: {v}" for k, v in counts.items())
    return f"- {label}: {formatted}"


class ConversationalPaginationRouter:
    """Fast deterministic router for ticket lists, counts, summaries, filters, and follow-ups."""

    def __init__(
        self,
        *,
        mcp_client: MCPToolClient,
        state_repo: PaginationStateRepository | None = None,
        default_page_size: int = DEFAULT_ROUTER_PAGE_SIZE,
        max_page_size: int = DEFAULT_ROUTER_MAX_PAGE_SIZE,
    ) -> None:
        self._mcp_client = mcp_client
        self._state_repo = state_repo
        self._default_page_size = default_page_size
        self._max_page_size = max_page_size
        self._classifier = HybridDomainClassifier()

    async def maybe_handle(
        self,
        *,
        scope: TrustedRequestScope,
        user_context: TrustedUserContext,
        message_text: str,
        conversation_channel: ConversationChannel = "customer",
        conversation_context: Sequence[AnyMessage] = (),
        ticket_id: str | None = None,
    ) -> PaginationRouterOutcome | None:
        text = (message_text or "").strip()
        if not text:
            return None

        scope_hash = compute_caller_ticket_scope_hash(user_context)
        scope_changed = False
        active_state: ConversationPaginationState | None = None
        if self._state_repo is not None:
            raw_state = await self._state_repo.get_state(scope, expected_scope_hash=None)
            if raw_state is not None:
                if raw_state.scope_hash != scope_hash:
                    await self._state_repo.clear_state(scope)
                    scope_changed = True
                else:
                    active_state = raw_state

        # Always preserve domain restriction, injection, and out-of-scope guardrails first.
        guard = self._classifier.pre_classify(
            raw_message=text,
            user_context=user_context,
            channel=conversation_channel,
            conversation_context=conversation_context,
            active_ticket_id=ticket_id,
            has_active_pagination=active_state is not None,
        )
        if guard.outcome == "refuse" or guard.classification == "MIXED_INTENT":
            return None

        if scope_changed and (
            _NEXT_PAGE_RE.match(text)
            or _PREV_PAGE_RE.match(text)
            or _OPEN_ORDINAL_RE.match(text)
            or _OPEN_HASH_RE.match(text)
            or _SUMMARIZE_PAGE_RE.match(text)
        ):
            return PaginationRouterOutcome(
                response_text=(
                    "Your previous ticket list expired or is no longer accessible under your current "
                    "permissions. Ask me to show your tickets again to start a fresh list."
                ),
                structured_result={
                    "type": "ticket_notice",
                    "reason": "scope_changed",
                    "fast_path": True,
                },
            )

        if guard.outcome == "clarify":
            return None

        if not (
            user_context.has_permission("ticket.read:org")
            or user_context.has_permission("ticket.read:own")
            or user_context.has_permission("*")
        ):
            return None

        is_staff = _is_staff_user(user_context)

        # 1. Ordinal record resolution ("open the third ticket", "open #2")
        ordinal_match = _OPEN_ORDINAL_RE.match(text) or _OPEN_HASH_RE.match(text)
        if ordinal_match:
            raw_ord = ordinal_match.groupdict().get("ord") or ordinal_match.groupdict().get("num") or ""
            return await self._handle_open_ordinal(
                scope=scope,
                user_context=user_context,
                active_state=active_state,
                raw_ordinal=raw_ord,
                is_staff=is_staff,
            )

        # 2. Current-page summary ("summarize these tickets")
        if _SUMMARIZE_PAGE_RE.match(text):
            return self._handle_summarize_current_page(active_state=active_state)

        # 3. Conversational pagination navigation ("next", "next 10", "show more", "previous", "go back")
        next_match = _NEXT_PAGE_RE.match(text)
        prev_match = _PREV_PAGE_RE.match(text)
        if next_match or prev_match:
            direction = "next" if next_match else "prev"
            raw_size = (next_match or prev_match).group("size")  # type: ignore[union-attr]
            return await self._handle_paginate(
                scope=scope,
                user_context=user_context,
                scope_hash=scope_hash,
                active_state=active_state,
                direction=direction,
                requested_size=int(raw_size) if raw_size else None,
                is_staff=is_staff,
            )

        # Complex multi-domain/mutation asks fall through to LLM DAG planner
        if _DISQUALIFYING_COMPLEX_RE.search(text):
            return None

        # 4. Export request ("export all open tickets")
        export_match = _EXPORT_RE.match(text)
        if export_match:
            fmt = (export_match.group("fmt") or "csv").lower()
            return await self._handle_export(
                text=text,
                user_context=user_context,
                is_staff=is_staff,
                fmt=fmt,
            )

        # 5. Count request ("how many open tickets are there?")
        if _COUNT_RE.match(text):
            return await self._handle_count(
                text=text,
                user_context=user_context,
                is_staff=is_staff,
            )

        # 6. Database-aggregated summary ("summarize all open tickets")
        agg_match = _AGG_SUMMARY_RE.match(text)
        if agg_match:
            days = agg_match.group("days")
            return await self._handle_aggregate_summary(
                text=text,
                user_context=user_context,
                is_staff=is_staff,
                days=int(days) if days else None,
            )

        # 7. Paginated ticket list / filter / sort query ("show all open tickets", "show critical tickets")
        if _LIST_TICKETS_RE.match(text):
            return await self._handle_list_or_filter(
                scope=scope,
                user_context=user_context,
                scope_hash=scope_hash,
                active_state=active_state,
                text=text,
                is_staff=is_staff,
            )

        return None

    async def _handle_open_ordinal(
        self,
        *,
        scope: TrustedRequestScope,
        user_context: TrustedUserContext,
        active_state: ConversationPaginationState | None,
        raw_ordinal: str,
        is_staff: bool,
    ) -> PaginationRouterOutcome:
        if active_state is None or not active_state.displayed_items:
            return PaginationRouterOutcome(
                response_text=(
                    "There is no active ticket list in this conversation right now. "
                    "Ask me to show your tickets first, then tell me which number to open."
                ),
                structured_result={"type": "ticket_notice", "reason": "no_active_list", "fast_path": True},
            )

        ordinal = _parse_ordinal(raw_ordinal, len(active_state.displayed_items))
        if ordinal is None or ordinal < 1 or ordinal > len(active_state.displayed_items):
            return PaginationRouterOutcome(
                response_text=(
                    f"Only {len(active_state.displayed_items)} ticket(s) are currently shown on this page "
                    "(positions 1 to "
                    f"{len(active_state.displayed_items)}). Please choose a number within the current page."
                ),
                structured_result={
                    "type": "ticket_notice",
                    "reason": "ordinal_out_of_range",
                    "displayed_count": len(active_state.displayed_items),
                    "fast_path": True,
                },
            )

        selected = active_state.displayed_items[ordinal - 1]
        ticket_id = str(selected.get("id") or "").strip()
        if not ticket_id:
            return PaginationRouterOutcome(
                response_text="The selected ticket entry is missing an identifier.",
                structured_result={"type": "ticket_notice", "reason": "missing_ticket_id", "fast_path": True},
            )

        try:
            mcp_res = await self._mcp_client.call_tool(
                "get_ticket_details",
                {"ticket_id": ticket_id},
                user_context=user_context,
            )
        except MCPClientError:
            return PaginationRouterOutcome(
                response_text="Unable to retrieve ticket details right now due to a service error.",
                structured_result={"type": "ticket_notice", "reason": "service_error", "fast_path": True},
            )

        if not getattr(mcp_res, "success", False) or getattr(mcp_res, "is_error", False):
            err = getattr(mcp_res, "error", None) or {}
            code = str(err.get("code") or "ERROR")
            if code in {"FORBIDDEN", "NOT_FOUND"}:
                if self._state_repo is not None:
                    await self._state_repo.clear_state(scope)
                return PaginationRouterOutcome(
                    response_text=(
                        "That ticket is no longer accessible or could not be found within your current permissions."
                    ),
                    tool_used="get_ticket_details",
                    structured_result={"type": "ticket_notice", "reason": code.lower(), "fast_path": True},
                )
            return PaginationRouterOutcome(
                response_text=f"Could not open the requested ticket ({code}).",
                tool_used="get_ticket_details",
                structured_result={"type": "ticket_notice", "reason": code.lower(), "fast_path": True},
            )

        raw_ticket = getattr(mcp_res, "data", None) or {}
        sanitized = _sanitize_ticket_item(raw_ticket, include_customer=is_staff)
        description = str(raw_ticket.get("description") or "").strip()
        if description:
            sanitized["description"] = description
        short_id = sanitized["short_id"]
        citations = _build_ticket_citations([sanitized])
        lines = [
            f"Ticket #{ordinal} ({short_id}): {sanitized['title']}",
            f"- Status: {sanitized['status']} | Priority: {sanitized['priority']} | Category: {sanitized['category']}",
        ]
        if is_staff and sanitized.get("customer_name"):
            lines.append(f"- Customer: {sanitized['customer_name']}")
        if description:
            lines.append(f"- Description: {description[:500]}")

        return PaginationRouterOutcome(
            response_text="\n".join(lines),
            tool_used="get_ticket_details",
            structured_result={
                "type": "ticket_detail",
                "ordinal": ordinal,
                "ticket": sanitized,
                "citations": citations,
                "fast_path": True,
            },
            citations=citations,
        )

    def _handle_summarize_current_page(
        self,
        *,
        active_state: ConversationPaginationState | None,
    ) -> PaginationRouterOutcome | None:
        if active_state is None or not active_state.displayed_items:
            return PaginationRouterOutcome(
                response_text="No ticket page is currently loaded to summarize. Ask me to list tickets first.",
                structured_result={"type": "ticket_notice", "reason": "no_active_list", "fast_path": True},
            )

        items = active_state.displayed_items
        status_counts = Counter(str(item.get("status") or "unknown") for item in items)
        priority_counts = Counter(str(item.get("priority") or "unknown") for item in items)
        category_counts = Counter(str(item.get("category") or "unknown") for item in items)

        total_label = (
            f"{active_state.total_count} total matching tickets"
            if active_state.total_count is not None
            else "more total matching tickets available"
        )
        lines = [
            f"Summary of the {len(items)} currently displayed tickets "
            f"(items {active_state.range_start}–{active_state.range_end} of {total_label}; "
            "this summarizes only the displayed page):",
            f"- Status: {', '.join(f'{k}: {v}' for k, v in status_counts.items())}",
            f"- Priority: {', '.join(f'{k}: {v}' for k, v in priority_counts.items())}",
            f"- Category: {', '.join(f'{k}: {v}' for k, v in category_counts.items())}",
        ]
        citations = _build_ticket_citations(items)
        return PaginationRouterOutcome(
            response_text="\n".join(lines),
            structured_result={
                "type": "page_summary",
                "page_item_count": len(items),
                "range_start": active_state.range_start,
                "range_end": active_state.range_end,
                "total_count": active_state.total_count,
                "by_status": dict(status_counts),
                "by_priority": dict(priority_counts),
                "by_category": dict(category_counts),
                "citations": citations,
                "fast_path": True,
            },
            citations=citations,
        )

    async def _handle_paginate(
        self,
        *,
        scope: TrustedRequestScope,
        user_context: TrustedUserContext,
        scope_hash: str,
        active_state: ConversationPaginationState | None,
        direction: str,
        requested_size: int | None,
        is_staff: bool,
    ) -> PaginationRouterOutcome | None:
        if active_state is None:
            return PaginationRouterOutcome(
                response_text=(
                    "Your active ticket pagination session has expired or hasn't started yet. "
                    "Ask me to show your tickets to load a fresh page."
                ),
                structured_result={"type": "ticket_notice", "reason": "no_active_pagination", "fast_path": True},
            )

        if direction == "next" and (not active_state.has_next or not active_state.next_cursor):
            return PaginationRouterOutcome(
                response_text="You are already on the last page of these tickets.",
                structured_result={"type": "ticket_notice", "reason": "at_last_page", "fast_path": True},
            )

        if direction == "prev" and (not active_state.has_previous or not active_state.previous_cursor):
            return PaginationRouterOutcome(
                response_text="You are already on the first page of these tickets.",
                structured_result={"type": "ticket_notice", "reason": "at_first_page", "fast_path": True},
            )

        cursor = active_state.next_cursor if direction == "next" else active_state.previous_cursor
        page_size = max(
            1,
            min(
                self._max_page_size,
                requested_size if requested_size is not None else active_state.page_size,
            ),
        )
        args = dict(active_state.applied_filters)
        args.update(
            {
                "sort_order": active_state.sort_order,
                "cursor": cursor,
                "page_size": page_size,
                "include_total": True,
            }
        )
        return await self._execute_ticket_page_query(
            scope=scope,
            user_context=user_context,
            scope_hash=scope_hash,
            tool_name=active_state.tool_name,
            args=args,
            applied_filters=active_state.applied_filters,
            sort_order=active_state.sort_order,
            page_size=page_size,
            direction=direction,
            prev_state=active_state,
            is_staff=is_staff,
        )

    async def _handle_list_or_filter(
        self,
        *,
        scope: TrustedRequestScope,
        user_context: TrustedUserContext,
        scope_hash: str,
        active_state: ConversationPaginationState | None,
        text: str,
        is_staff: bool,
    ) -> PaginationRouterOutcome:
        base_filters = active_state.applied_filters if active_state else None
        base_sort = active_state.sort_order if active_state else "created_at_desc"
        base_size = active_state.page_size if active_state else self._default_page_size
        filters, sort_order, page_size = _parse_ticket_filters(
            text,
            is_staff=is_staff,
            base_filters=base_filters,
            base_sort=base_sort,
            default_page_size=base_size,
            max_page_size=self._max_page_size,
        )
        args = dict(filters)
        args.update(
            {
                "sort_order": sort_order,
                "page_size": page_size,
                "include_total": True,
            }
        )
        return await self._execute_ticket_page_query(
            scope=scope,
            user_context=user_context,
            scope_hash=scope_hash,
            tool_name="search_tickets",
            args=args,
            applied_filters=filters,
            sort_order=sort_order,
            page_size=page_size,
            direction=None,
            prev_state=None,
            is_staff=is_staff,
        )

    async def _execute_ticket_page_query(
        self,
        *,
        scope: TrustedRequestScope,
        user_context: TrustedUserContext,
        scope_hash: str,
        tool_name: str,
        args: dict[str, Any],
        applied_filters: dict[str, Any],
        sort_order: str,
        page_size: int,
        direction: str | None,
        prev_state: ConversationPaginationState | None,
        is_staff: bool,
    ) -> PaginationRouterOutcome:
        try:
            mcp_res = await self._mcp_client.call_tool(
                tool_name,
                args,
                user_context=user_context,
            )
        except MCPClientError:
            return PaginationRouterOutcome(
                response_text="Unable to retrieve tickets right now due to a service error.",
                tool_used=tool_name,
                structured_result={"type": "ticket_notice", "reason": "service_error", "fast_path": True},
            )

        if not getattr(mcp_res, "success", False) or getattr(mcp_res, "is_error", False):
            err = getattr(mcp_res, "error", None) or {}
            code = str(err.get("code") or "ERROR")
            if code in {"INVALID_CURSOR", "EXPIRED_CURSOR", "CURSOR_SCOPE_MISMATCH", "FORBIDDEN"}:
                if self._state_repo is not None:
                    await self._state_repo.clear_state(scope)
                return PaginationRouterOutcome(
                    response_text=(
                        "Your pagination state expired or is no longer authorized for this scope. "
                        "Ask me to show tickets again to load a fresh list."
                    ),
                    tool_used=tool_name,
                    structured_result={"type": "ticket_notice", "reason": code.lower(), "fast_path": True},
                )
            return PaginationRouterOutcome(
                response_text=f"Could not retrieve tickets ({code}).",
                tool_used=tool_name,
                structured_result={"type": "ticket_notice", "reason": code.lower(), "fast_path": True},
            )

        data = getattr(mcp_res, "data", None) or {}
        raw_items = list(data.get("items") or []) if isinstance(data, Mapping) else []
        clean_items = [_sanitize_ticket_item(item, include_customer=is_staff) for item in raw_items]
        total_count = data.get("total_count") if isinstance(data, Mapping) else len(clean_items)
        has_next = bool(data.get("has_next")) if isinstance(data, Mapping) else False
        has_previous = bool(data.get("has_previous")) if isinstance(data, Mapping) else False
        next_cursor = data.get("next_cursor") if isinstance(data, Mapping) else None
        previous_cursor = data.get("previous_cursor") if isinstance(data, Mapping) else None
        returned_count = len(clean_items)
        range_start, range_end = _compute_next_range(
            direction=direction,
            prev_state=prev_state,
            returned_count=returned_count,
            total_count=total_count,
        )

        new_state = ConversationPaginationState(
            resource_type="tickets",
            tool_name=tool_name,
            scope_hash=scope_hash,
            applied_filters=dict(applied_filters),
            sort_order=sort_order,
            page_size=page_size,
            total_count=total_count,
            returned_count=returned_count,
            range_start=range_start,
            range_end=range_end,
            has_next=has_next,
            has_previous=has_previous,
            next_cursor=next_cursor,
            previous_cursor=previous_cursor,
            displayed_items=clean_items,
        )
        if self._state_repo is not None:
            await self._state_repo.upsert_state(scope, new_state)

        citations = _build_ticket_citations(clean_items)
        prose = _format_ticket_list_prose(
            items=clean_items,
            range_start=range_start,
            range_end=range_end,
            total_count=total_count,
            has_next=has_next,
            applied_filters=applied_filters,
        )
        # Note: next_cursor/previous_cursor reside strictly in structured UI metadata so frontend
        # Prev/Next buttons can call Backend REST directly with zero LLM calls, while prose &
        # LLM history never receive raw cursors.
        structured_result: dict[str, Any] = {
            "type": "ticket_list",
            "resource_type": "tickets",
            "items": clean_items,
            "total_count": total_count,
            "page_size": page_size,
            "returned_count": returned_count,
            "range_start": range_start,
            "range_end": range_end,
            "has_next": has_next,
            "has_previous": has_previous,
            "next_cursor": next_cursor,
            "previous_cursor": previous_cursor,
            "applied_filters": dict(applied_filters),
            "sort_order": sort_order,
            "is_staff_view": is_staff,
            "citations": citations,
            "fast_path": True,
        }
        return PaginationRouterOutcome(
            response_text=prose,
            tool_used=tool_name,
            structured_result=structured_result,
            citations=citations,
        )

    async def record_external_ticket_list(
        self,
        *,
        scope: TrustedRequestScope,
        user_context: TrustedUserContext,
        structured_result: Mapping[str, Any],
    ) -> None:
        """Persist pagination state when the LLM workflow returns a `ticket_list` payload."""
        if self._state_repo is None or structured_result.get("type") != "ticket_list":
            return
        raw_items = structured_result.get("items")
        items = [dict(item) for item in raw_items if isinstance(item, Mapping)] if isinstance(raw_items, Sequence) else []
        raw_filters = structured_result.get("applied_filters")
        applied_filters = dict(raw_filters) if isinstance(raw_filters, Mapping) else {}
        tool_name = str(structured_result.get("tool_name") or "search_tickets")
        page_size = int(structured_result.get("page_size") or self._default_page_size)
        returned_count = int(structured_result.get("returned_count") or len(items))
        range_start = int(structured_result.get("range_start") or (1 if returned_count > 0 else 0))
        range_end = int(structured_result.get("range_end") or returned_count)
        new_state = ConversationPaginationState(
            resource_type="tickets",
            tool_name=tool_name,
            scope_hash=compute_caller_ticket_scope_hash(user_context),
            applied_filters=applied_filters,
            sort_order=str(structured_result.get("sort_order") or "created_at_desc"),
            page_size=page_size,
            total_count=structured_result.get("total_count"),
            returned_count=returned_count,
            range_start=range_start,
            range_end=range_end,
            has_next=bool(structured_result.get("has_next")),
            has_previous=bool(structured_result.get("has_previous")),
            next_cursor=structured_result.get("next_cursor"),
            previous_cursor=structured_result.get("previous_cursor"),
            displayed_items=items,
        )
        await self._state_repo.upsert_state(scope, new_state)

    async def _handle_count(
        self,
        *,
        text: str,
        user_context: TrustedUserContext,
        is_staff: bool,
    ) -> PaginationRouterOutcome:
        filters, _, _ = _parse_ticket_filters(
            text,
            is_staff=is_staff,
            default_page_size=self._default_page_size,
            max_page_size=self._max_page_size,
        )
        try:
            mcp_res = await self._mcp_client.call_tool(
                "count_tickets",
                {**filters, "include_breakdown": False},
                user_context=user_context,
            )
        except MCPClientError:
            return PaginationRouterOutcome(
                response_text="Unable to count tickets right now due to a service error.",
                tool_used="count_tickets",
            )

        if not getattr(mcp_res, "success", False) or getattr(mcp_res, "is_error", False):
            err = getattr(mcp_res, "error", None) or {}
            return PaginationRouterOutcome(
                response_text=f"Could not count tickets ({err.get('code') or 'ERROR'}).",
                tool_used="count_tickets",
            )

        data = getattr(mcp_res, "data", None) or {}
        total_count = data.get("total_count")
        partial = bool(data.get("partial", False))
        if partial or total_count is None:
            prose = (
                "An exact ticket count timed out within the safe query budget, "
                "though matching tickets exist in your authorized scope."
            )
        else:
            filter_desc = ", ".join(f"{k}={v}" for k, v in filters.items())
            scope_note = f" ({filter_desc})" if filter_desc else ""
            prose = f"There {'is' if int(total_count) == 1 else 'are'} {int(total_count)} matching ticket{'s' if int(total_count) != 1 else ''}{scope_note}."

        citation = {
            "source_type": "system",
            "identifier": "ticket-count",
            "summary": prose[:500],
        }
        return PaginationRouterOutcome(
            response_text=prose,
            tool_used="count_tickets",
            structured_result={
                "type": "ticket_count",
                "total_count": total_count,
                "partial": partial,
                "applied_filters": filters,
                "citations": [citation],
                "fast_path": True,
            },
            citations=[citation],
        )

    async def _handle_aggregate_summary(
        self,
        *,
        text: str,
        user_context: TrustedUserContext,
        is_staff: bool,
        days: int | None,
    ) -> PaginationRouterOutcome:
        filters, _, _ = _parse_ticket_filters(
            text,
            is_staff=is_staff,
            default_page_size=self._default_page_size,
            max_page_size=self._max_page_size,
        )
        tool_name = "get_ticket_summary" if is_staff else "count_tickets"
        args: dict[str, Any] = dict(filters)
        if is_staff:
            if days is not None:
                args["days"] = max(1, min(365, days))
            args = {
                k: v
                for k, v in args.items()
                if k in {"days", "status", "category", "priority", "channel", "assigned_to_me", "assigned_agent_id"}
            }
        else:
            args["include_breakdown"] = True

        try:
            mcp_res = await self._mcp_client.call_tool(
                tool_name,
                args,
                user_context=user_context,
            )
        except MCPClientError:
            return PaginationRouterOutcome(
                response_text="Unable to aggregate ticket summary metrics right now.",
                tool_used=tool_name,
            )

        if not getattr(mcp_res, "success", False) or getattr(mcp_res, "is_error", False):
            err = getattr(mcp_res, "error", None) or {}
            return PaginationRouterOutcome(
                response_text=f"Could not aggregate ticket summary ({err.get('code') or 'ERROR'}).",
                tool_used=tool_name,
            )

        data = getattr(mcp_res, "data", None) or {}
        if is_staff:
            total = data.get("total_tickets")
            unassigned = data.get("unassigned_count")
            lines = [f"Database-aggregated summary across all {total} matching tickets ({unassigned} unassigned):"]
        else:
            total = data.get("total_count")
            if total is None:
                lines = ["Database-aggregated summary (exact total timed out; partial breakdown shown):"]
            else:
                lines = [f"Database-aggregated summary across all {total} of your matching tickets:"]

        for label, key in (
            ("Status", "by_status"),
            ("Priority", "by_priority"),
            ("Category", "by_category"),
            ("Channel", "by_channel"),
        ):
            line = _format_breakdown(label, data.get(key))
            if line:
                lines.append(line)

        if is_staff and data.get("avg_csat_rating") is not None:
            lines.append(f"- Avg CSAT: {data['avg_csat_rating']}")
        if is_staff and data.get("avg_first_response_minutes") is not None:
            lines.append(f"- Avg first response: {data['avg_first_response_minutes']} min")
        if is_staff and data.get("avg_resolution_minutes") is not None:
            lines.append(f"- Avg resolution: {data['avg_resolution_minutes']} min")

        prose = "\n".join(lines)
        citation = {
            "source_type": "system",
            "identifier": "ticket-summary",
            "summary": lines[0][:500],
        }
        return PaginationRouterOutcome(
            response_text=prose,
            tool_used=tool_name,
            structured_result={
                "type": "ticket_summary",
                "total_count": total,
                "unassigned_count": data.get("unassigned_count"),
                "by_status": data.get("by_status"),
                "by_priority": data.get("by_priority"),
                "by_category": data.get("by_category"),
                "by_channel": data.get("by_channel"),
                "avg_csat_rating": data.get("avg_csat_rating"),
                "avg_first_response_minutes": data.get("avg_first_response_minutes"),
                "avg_resolution_minutes": data.get("avg_resolution_minutes"),
                "applied_filters": filters,
                "citations": [citation],
                "fast_path": True,
            },
            citations=[citation],
        )

    async def _handle_export(
        self,
        *,
        text: str,
        user_context: TrustedUserContext,
        is_staff: bool,
        fmt: str,
    ) -> PaginationRouterOutcome:
        filters, sort_order, _ = _parse_ticket_filters(
            text,
            is_staff=is_staff,
            default_page_size=self._default_page_size,
            max_page_size=self._max_page_size,
        )
        try:
            mcp_res = await self._mcp_client.call_tool(
                "count_tickets",
                {**filters, "include_breakdown": False},
                user_context=user_context,
            )
        except MCPClientError:
            mcp_res = None

        total_count = None
        if mcp_res is not None and getattr(mcp_res, "success", False):
            data = getattr(mcp_res, "data", None) or {}
            total_count = data.get("total_count")

        params = {k: v for k, v in filters.items() if v is not None}
        params["sort_order"] = sort_order
        params["format"] = "json" if fmt == "json" else "csv"
        query_string = urlencode(params)
        export_path = f"/api/v1/tickets/export?{query_string}"
        count_hint = (
            f" ({total_count} matching tickets)"
            if isinstance(total_count, int)
            else ""
        )
        prose = (
            f"Streaming {params['format'].upper()} ticket export is ready{count_hint}. "
            "Use the export action in the portal rather than loading all rows into chat."
        )
        citation = {
            "source_type": "system",
            "identifier": "ticket-export",
            "summary": prose[:500],
        }
        return PaginationRouterOutcome(
            response_text=prose,
            tool_used="count_tickets",
            structured_result={
                "type": "ticket_export",
                "format": params["format"],
                "export_url": export_path,
                "applied_filters": filters,
                "sort_order": sort_order,
                "total_count": total_count,
                "citations": [citation],
                "fast_path": True,
            },
            citations=[citation],
        )
