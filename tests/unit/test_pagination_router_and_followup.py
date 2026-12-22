"""Unit tests for conversational pagination routing, query classification, and SSE metadata."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID, uuid4

import pytest
from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.acceptance import RequestAcceptanceService
from support_agent_orchestrator.application.context_assembly import (
    AssembledContext,
    ContextAssemblyService,
)
from support_agent_orchestrator.application.domain_classifier import HybridDomainClassifier
from support_agent_orchestrator.application.pagination_router import (
    ConversationalPaginationRouter,
)
from support_agent_orchestrator.application.session_orchestration import (
    SessionOrchestrationService,
)
from support_agent_orchestrator.application.worker import RedisChatJobProcessor
from support_agent_orchestrator.domain.acceptance import (
    AtomicAcceptanceRecord,
    InboundRequest,
    TrustedRequestScope,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.ports.pagination import (
    ConversationPaginationState,
    compute_caller_ticket_scope_hash,
)
from support_agent_orchestrator.infrastructure.adapters.mcp_client import MCPToolResult

ORG_ID = UUID("11111111-1111-1111-1111-111111111111")
AGENT_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")
CUSTOMER_USER_ID = UUID("ccccccc1-1111-1111-1111-111111111111")
CUSTOMER_ID = UUID("ccccccc2-2222-2222-2222-222222222222")


def _staff_ctx() -> TrustedUserContext:
    return TrustedUserContext(
        id=AGENT_ID,
        org_id=ORG_ID,
        customer_id=None,
        role="Support_Agent",
        permissions=("ticket.read:org", "ticket.write:org"),
        authorized_kb_tiers=("public", "internal_staff"),
    )


def _customer_ctx() -> TrustedUserContext:
    return TrustedUserContext(
        id=CUSTOMER_USER_ID,
        org_id=ORG_ID,
        customer_id=CUSTOMER_ID,
        role="End_Customer",
        permissions=("ticket.read:own", "ticket.write:own"),
        authorized_kb_tiers=("public",),
    )


class _InMemoryStateRepo:
    def __init__(self) -> None:
        self._store: dict[tuple[UUID, UUID, str], ConversationPaginationState] = {}

    async def get_state(
        self,
        scope: TrustedRequestScope,
        *,
        expected_scope_hash: str | None = None,
    ) -> ConversationPaginationState | None:
        key = (scope.org_id, scope.user_id, scope.conversation_id)
        state = self._store.get(key)
        if state is None:
            return None
        if expected_scope_hash is not None and state.scope_hash != expected_scope_hash:
            self._store.pop(key, None)
            return None
        return state

    async def upsert_state(
        self,
        scope: TrustedRequestScope,
        state: ConversationPaginationState,
        *,
        ttl_seconds: int = 3600,
    ) -> None:
        self._store[(scope.org_id, scope.user_id, scope.conversation_id)] = state

    async def clear_state(self, scope: TrustedRequestScope) -> None:
        self._store.pop((scope.org_id, scope.user_id, scope.conversation_id), None)


def _make_ticket(idx: int, *, status: str = "open", priority: str = "medium", category: str = "billing") -> dict[str, Any]:
    return {
        "id": f"00000000-0000-4000-8000-{idx:012d}",
        "title": f"Synthetic Support Ticket #{idx}",
        "status": status,
        "priority": priority,
        "category": category,
        "channel": "web",
        "customer_name": "Charlie Customer",
        "customer_email": "charlie@customer.com",
        "created_at": f"2026-12-01T00:{idx % 60:02d}:00Z",
    }


@dataclass
class _StubMCP:
    total_dataset: list[dict[str, Any]] = field(
        default_factory=lambda: [_make_ticket(i) for i in range(1, 36)]
    )
    calls: list[tuple[str, dict[str, Any], UUID]] = field(default_factory=list)
    partial_count: bool = False
    forbid_details: bool = False

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> MCPToolResult:
        args = dict(arguments or {})
        self.calls.append((name, args, user_context.id))

        if name == "count_tickets":
            if self.partial_count:
                return MCPToolResult(
                    tool_name=name,
                    success=True,
                    data={"total_count": None, "partial": True, "applied_filters": args},
                )
            filtered = self._filter(args)
            payload: dict[str, Any] = {"total_count": len(filtered), "partial": False}
            if args.get("include_breakdown"):
                payload["by_status"] = {"open": len(filtered)}
                payload["by_priority"] = {"medium": len(filtered)}
            return MCPToolResult(tool_name=name, success=True, data=payload)

        if name == "get_ticket_summary":
            return MCPToolResult(
                tool_name=name,
                success=True,
                data={
                    "org_id": str(user_context.org_id),
                    "total_tickets": 35,
                    "unassigned_count": 7,
                    "by_status": {"open": 25, "in_progress": 10},
                    "by_priority": {"medium": 20, "high": 15},
                    "avg_csat_rating": "4.6",
                },
            )

        if name == "get_ticket_details":
            if self.forbid_details:
                return MCPToolResult(
                    tool_name=name,
                    success=False,
                    is_error=True,
                    error={"code": "FORBIDDEN", "message": "Denied"},
                )
            tid = str(args.get("ticket_id"))
            found = next((t for t in self.total_dataset if t["id"] == tid), None)
            if found is None:
                return MCPToolResult(
                    tool_name=name,
                    success=False,
                    is_error=True,
                    error={"code": "NOT_FOUND", "message": "Missing"},
                )
            return MCPToolResult(tool_name=name, success=True, data={**found, "description": "Full details"})

        if name == "search_tickets":
            filtered = self._filter(args)
            size = int(args.get("page_size") or args.get("limit") or 10)
            cursor = args.get("cursor")
            offset_idx = 0
            if cursor and str(cursor).startswith("next:"):
                offset_idx = int(str(cursor).split(":", 1)[1])
            elif cursor and str(cursor).startswith("prev:"):
                offset_idx = max(0, int(str(cursor).split(":", 1)[1]) - size)
            page = filtered[offset_idx : offset_idx + size]
            has_next = (offset_idx + size) < len(filtered)
            has_prev = offset_idx > 0
            return MCPToolResult(
                tool_name=name,
                success=True,
                data={
                    "items": page,
                    "total_count": None if self.partial_count else len(filtered),
                    "page_size": size,
                    "returned_count": len(page),
                    "has_next": has_next,
                    "has_previous": has_prev,
                    "next_cursor": f"next:{offset_idx + size}" if has_next else None,
                    "previous_cursor": f"prev:{offset_idx}" if has_prev else None,
                    "applied_filters": args,
                    "sort_order": args.get("sort_order", "created_at_desc"),
                },
            )

        raise AssertionError(f"Unexpected tool: {name}")

    def _filter(self, args: Mapping[str, Any]) -> list[dict[str, Any]]:
        rows = list(self.total_dataset)
        if args.get("status"):
            rows = [r for r in rows if r["status"] == args["status"]]
        if args.get("priority"):
            rows = [r for r in rows if r["priority"] == args["priority"]]
        if args.get("category"):
            rows = [r for r in rows if r["category"] == args["category"]]
        return rows


@pytest.mark.asyncio
async def test_conversational_pagination_full_flow_with_citations_and_ordinal_open() -> None:
    mcp = _StubMCP()
    repo = _InMemoryStateRepo()
    router = ConversationalPaginationRouter(mcp_client=mcp, state_repo=repo)
    scope = TrustedRequestScope(org_id=ORG_ID, user_id=AGENT_ID, conversation_id="conv-1")
    staff = _staff_ctx()

    # 1. List 10 open tickets -> 10 citations (fixes 5-citation truncation), zero raw cursor in prose
    out1 = await router.maybe_handle(
        scope=scope, user_context=staff, message_text="Show all open tickets", conversation_channel="copilot"
    )
    assert out1 is not None
    assert out1.tool_used == "search_tickets"
    assert len(out1.citations) == 10
    assert len(out1.structured_result["items"]) == 10
    assert out1.structured_result["total_count"] == 35
    assert out1.structured_result["has_next"] is True
    assert "next:10" not in out1.response_text
    assert all("next:10" not in str(c) for c in out1.citations)

    # 2. Natural-language next 20 -> calls MCP with next_cursor and returns items 11..30 (20 citations!)
    out2 = await router.maybe_handle(
        scope=scope, user_context=staff, message_text="Show next 20", conversation_channel="copilot"
    )
    assert out2 is not None
    assert len(out2.citations) == 20
    assert out2.structured_result["range_start"] == 11
    assert out2.structured_result["range_end"] == 30
    assert out2.structured_result["has_previous"] is True

    # 3. Previous -> navigates back
    out3 = await router.maybe_handle(
        scope=scope, user_context=staff, message_text="Go back", conversation_channel="copilot"
    )
    assert out3 is not None
    assert mcp.calls[-1][1]["cursor"] == "prev:10"

    # 4. Open third ticket -> resolves item #3 from state and calls get_ticket_details live
    out4 = await router.maybe_handle(
        scope=scope, user_context=staff, message_text="Open the third ticket", conversation_channel="copilot"
    )
    assert out4 is not None
    assert out4.tool_used == "get_ticket_details"
    assert out4.structured_result["type"] == "ticket_detail"
    assert out4.structured_result["ordinal"] == 3

    # 5. Summarize these tickets -> summarizes ONLY displayed page, explicitly stating scope
    out5 = await router.maybe_handle(
        scope=scope, user_context=staff, message_text="Summarize these tickets", conversation_channel="copilot"
    )
    assert out5 is not None
    assert out5.structured_result["type"] == "page_summary"
    assert "currently displayed" in out5.response_text.lower()


@pytest.mark.asyncio
async def test_filter_reset_count_aggregate_summary_and_customer_scoping() -> None:
    mcp = _StubMCP()
    repo = _InMemoryStateRepo()
    router = ConversationalPaginationRouter(mcp_client=mcp, state_repo=repo)
    staff_scope = TrustedRequestScope(org_id=ORG_ID, user_id=AGENT_ID, conversation_id="conv-staff")
    cust_scope = TrustedRequestScope(org_id=ORG_ID, user_id=CUSTOMER_USER_ID, conversation_id="conv-cust")
    staff = _staff_ctx()
    cust = _customer_ctx()

    # Start with open list, advance page
    await router.maybe_handle(scope=staff_scope, user_context=staff, message_text="Show all open tickets")
    await router.maybe_handle(scope=staff_scope, user_context=staff, message_text="Next")
    assert mcp.calls[-1][1].get("cursor") == "next:10"

    # Change filter -> cursor resets cleanly
    await router.maybe_handle(scope=staff_scope, user_context=staff, message_text="Show critical tickets")
    assert mcp.calls[-1][1].get("cursor") is None
    assert mcp.calls[-1][1]["priority"] == "urgent"

    # Count query uses count_tickets (no search_tickets transfer!)
    cnt_out = await router.maybe_handle(
        scope=staff_scope, user_context=staff, message_text="How many open tickets are there?"
    )
    assert cnt_out is not None
    assert cnt_out.tool_used == "count_tickets"
    assert cnt_out.structured_result["type"] == "ticket_count"
    assert "35 matching tickets" in cnt_out.response_text

    # Staff vs Customer aggregate summary uses DB aggregation (never page summary as full dataset)
    agg_staff = await router.maybe_handle(
        scope=staff_scope, user_context=staff, message_text="Summarize all open tickets"
    )
    assert agg_staff is not None and agg_staff.tool_used == "get_ticket_summary"

    agg_cust = await router.maybe_handle(
        scope=cust_scope, user_context=cust, message_text="Summarize all open tickets"
    )
    assert agg_cust is not None and agg_cust.tool_used == "count_tickets"
    assert mcp.calls[-1][1]["include_breakdown"] is True

    # Customer structured items never include other customer_name/customer_email fields
    cust_list = await router.maybe_handle(
        scope=cust_scope, user_context=cust, message_text="Show my tickets"
    )
    assert cust_list is not None
    assert all("customer_name" not in item and "customer_email" not in item for item in cust_list.structured_result["items"])


@pytest.mark.asyncio
async def test_timeout_total_none_and_role_revocation_and_guardrails() -> None:
    mcp = _StubMCP(partial_count=True)
    repo = _InMemoryStateRepo()
    router = ConversationalPaginationRouter(mcp_client=mcp, state_repo=repo)
    scope = TrustedRequestScope(org_id=ORG_ID, user_id=AGENT_ID, conversation_id="conv-sec")
    staff = _staff_ctx()

    # Unknown total never invents a count
    cnt = await router.maybe_handle(scope=scope, user_context=staff, message_text="How many open tickets are there?")
    assert cnt is not None
    assert cnt.structured_result["total_count"] is None
    assert "timed out" in cnt.response_text.lower()

    # Guardrails still block out-of-scope follow-ups
    assert (
        await router.maybe_handle(scope=scope, user_context=staff, message_text="next joke")
        is None
    )
    assert (
        await router.maybe_handle(
            scope=scope, user_context=staff, message_text="show more basketball scores"
        )
        is None
    )
    assert (
        HybridDomainClassifier()
        .pre_classify(raw_message="next joke", user_context=staff, has_active_pagination=True)
        .outcome
        == "refuse"
    )

    # Role downgrade invalidates previous staff pagination cursor state
    await router.maybe_handle(scope=scope, user_context=staff, message_text="Show all open tickets")
    assert (await repo.get_state(scope, expected_scope_hash=compute_caller_ticket_scope_hash(staff))) is not None

    downgraded = TrustedUserContext(
        id=AGENT_ID,
        org_id=ORG_ID,
        customer_id=CUSTOMER_ID,
        role="End_Customer",
        permissions=("ticket.read:own",),
        authorized_kb_tiers=("public",),
    )
    nav_after_downgrade = await router.maybe_handle(
        scope=scope, user_context=downgraded, message_text="Next"
    )
    assert nav_after_downgrade is not None
    assert "expired" in nav_after_downgrade.response_text.lower() or "start" in nav_after_downgrade.response_text.lower()


@pytest.mark.asyncio
async def test_session_orchestration_persists_metadata_and_zero_llm_calls() -> None:
    mcp = _StubMCP()
    repo = _InMemoryStateRepo()
    router = ConversationalPaginationRouter(mcp_client=mcp, state_repo=repo)
    recorded_metadata: list[dict[str, Any] | None] = []
    llm_invocations = 0

    class _FakeAcceptor:
        async def accept(self, candidate: Any) -> AtomicAcceptanceRecord:
            return AtomicAcceptanceRecord(
                outcome="accepted",
                execution_id=UUID("99999999-9999-4999-8999-999999999999"),
                message_id=UUID("88888888-8888-4888-8888-888888888888"),
            )

    class _FakeMemory:
        async def mark_running(self, *, execution_id: UUID, scope: TrustedRequestScope) -> str:
            return "lease-1"

        async def load_recent_messages(self, scope: TrustedRequestScope, *, limit: int = 12):
            return ()

        async def complete_turn(
            self,
            *,
            execution_id: UUID,
            scope: TrustedRequestScope,
            content: str,
            lease_owner: str | None = None,
            metadata_json: dict[str, Any] | None = None,
        ) -> None:
            recorded_metadata.append(metadata_json)

    class _FakeContext:
        async def assemble_full_context(
            self,
            scope: TrustedRequestScope,
            *,
            current_message: str | None = None,
            exclude_message_id: UUID | None = None,
        ) -> AssembledContext:
            return AssembledContext(messages=(), account_preferences=())

    class _ShouldNotRunGraph:
        has_checkpointer = False

        async def ainvoke(self, graph_input: Any) -> Any:
            nonlocal llm_invocations
            llm_invocations += 1
            raise AssertionError("Graph/LLM must NOT be invoked on PaginationRouter fast path")

    svc = SessionOrchestrationService(
        acceptance_service=RequestAcceptanceService(_FakeAcceptor()),  # type: ignore[arg-type]
        memory_repository=_FakeMemory(),  # type: ignore[arg-type]
        context_assembler=_FakeContext(),  # type: ignore[arg-type]
        graph=_ShouldNotRunGraph(),  # type: ignore[arg-type]
        pagination_router=router,
    )

    turn = await svc.handle_turn(
        user_context=_staff_ctx(),
        conversation_id="conv-fast",
        request_id="req-1",
        message_text="Show all open tickets",
        conversation_channel="copilot",
    )
    assert llm_invocations == 0
    assert turn.fast_path is True
    assert turn.tool_used == "search_tickets"
    assert len(turn.citations) == 10
    assert recorded_metadata[-1] is not None
    assert recorded_metadata[-1]["structured_result"]["type"] == "ticket_list"
    assert len(recorded_metadata[-1]["citations"]) == 10


@pytest.mark.asyncio
async def test_external_triage_ticket_list_records_pagination_state_for_next() -> None:
    from support_agent_orchestrator.application.pagination_router import (
        build_ticket_list_ui_result,
    )

    mcp = _StubMCP()
    repo = _InMemoryStateRepo()
    router = ConversationalPaginationRouter(mcp_client=mcp, state_repo=repo)
    scope = TrustedRequestScope(org_id=ORG_ID, user_id=AGENT_ID, conversation_id="conv-triage-list")
    ctx = _staff_ctx()

    # Simulate triage calling search_tickets(status="open", page_size=10)
    page1_res = await mcp.call_tool("search_tickets", {"status": "open", "page_size": 10}, user_context=ctx)
    ui_result = build_ticket_list_ui_result(
        tool_name="search_tickets",
        data=page1_res.data,
        call_arguments={"status": "open", "page_size": 10},
        user_context=ctx,
        fast_path=False,
    )
    assert ui_result["type"] == "ticket_list"
    assert ui_result["applied_filters"] == {"status": "open"}
    assert ui_result["has_next"] is True
    assert ui_result["next_cursor"] is not None

    await router.record_external_ticket_list(
        scope=scope,
        user_context=ctx,
        structured_result=ui_result,
    )

    # Subsequent "next" should paginate the triage-filtered list seamlessly
    next_out = await router.maybe_handle(
        scope=scope,
        user_context=ctx,
        message_text="next",
        conversation_channel="copilot",
    )
    assert next_out is not None
    assert next_out.structured_result["type"] == "ticket_list"
    assert next_out.structured_result["range_start"] == 11
    assert next_out.structured_result["applied_filters"] == {"status": "open"}
    assert mcp.calls[-1][1]["cursor"] == ui_result["next_cursor"]
    assert mcp.calls[-1][1]["status"] == "open"

