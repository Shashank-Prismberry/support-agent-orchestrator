"""Unit tests for Orchestrator internal conversation-history HTTP endpoints and HMAC verifier."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from support_agent_orchestrator.api.app import create_app
from support_agent_orchestrator.application.ingress import AuthenticatedRequestService
from support_agent_orchestrator.application.internal_auth import (
    InternalServiceVerifier,
    build_internal_signature,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.memory import (
    ConversationListPage,
    ConversationMessagesPage,
    ConversationSummary,
    PersistedConversationChannel,
    PersistedSessionMessage,
)
from support_agent_orchestrator.ports.identity import IdentityResolver
from support_agent_orchestrator.ports.memory import ConversationHistoryRepository

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
ORG_B = UUID("22222222-2222-2222-2222-222222222222")
CHARLIE = UUID("ccccccc1-1111-1111-1111-111111111111")
BOB = UUID("bbbbbbb1-1111-1111-1111-111111111111")
DAVE = UUID("ddddddd2-2222-2222-2222-222222222222")
SECRET = "f2bad5612d896162031411fdda59d471127b68152e2747dbd61f3152a917fd11"


class _DummyIdentityResolver(IdentityResolver):
    async def resolve_token(self, token: str) -> TrustedUserContext:
        raise AssertionError("Not used in internal conversation read tests")


class _DummyGraph:
    async def ainvoke(self, graph_input):  # pragma: no cover
        raise AssertionError("Not used")


class _InMemoryReplayTransport:
    def __init__(self) -> None:
        self.keys: set[str] = set()

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        if key in self.keys:
            return False
        self.keys.add(key)
        return True


class _FakeConversationRepo(ConversationHistoryRepository):
    def __init__(self) -> None:
        base = datetime(2026, 12, 15, 9, 0, tzinfo=UTC)
        self.rows: list[tuple[UUID, UUID, str, PersistedSessionMessage]] = [
            (
                ORG_A,
                CHARLIE,
                "11111111-aaaa-4111-8111-111111111111",
                PersistedSessionMessage(
                    message_id=uuid4(),
                    role="human",
                    content="How do I request a refund?",
                    message_order=1,
                    created_at=base,
                ),
            ),
            (
                ORG_A,
                CHARLIE,
                "11111111-aaaa-4111-8111-111111111111",
                PersistedSessionMessage(
                    message_id=uuid4(),
                    role="ai",
                    content="Share your invoice ID to check eligibility.",
                    message_order=2,
                    created_at=base + timedelta(seconds=10),
                ),
            ),
            (
                ORG_A,
                CHARLIE,
                "22222222-bbbb-4222-8222-222222222222",
                PersistedSessionMessage(
                    message_id=uuid4(),
                    role="human",
                    content="API returning 502 errors",
                    message_order=3,
                    created_at=base + timedelta(minutes=5),
                ),
            ),
            (
                ORG_A,
                BOB,
                "copilot:33333333-cccc-4333-8333-333333333333",
                PersistedSessionMessage(
                    message_id=uuid4(),
                    role="human",
                    content="Summarize ticket #123 privately",
                    message_order=4,
                    created_at=base + timedelta(minutes=10),
                ),
            ),
            (
                ORG_B,
                DAVE,
                "11111111-aaaa-4111-8111-111111111111",
                PersistedSessionMessage(
                    message_id=uuid4(),
                    role="human",
                    content="Org B conversation",
                    message_order=5,
                    created_at=base + timedelta(minutes=15),
                ),
            ),
        ]

    async def list_conversations(
        self,
        *,
        org_id: UUID,
        user_id: UUID,
        mode: PersistedConversationChannel | None = None,
        ticket_id: UUID | None = None,
        limit: int = 20,
        offset: int = 0,
    ) -> ConversationListPage:
        grouped: dict[str, list[PersistedSessionMessage]] = {}
        for r_org, r_user, conv_id, msg in self.rows:
            if r_org != org_id or r_user != user_id:
                continue
            conv_mode: PersistedConversationChannel = (
                "copilot" if conv_id.startswith("copilot:") else "customer"
            )
            if mode is not None and conv_mode != mode:
                continue
            grouped.setdefault(conv_id, []).append(msg)

        summaries: list[ConversationSummary] = []
        for conv_id, msgs in grouped.items():
            ordered = sorted(msgs, key=lambda m: m.message_order)
            conv_mode: PersistedConversationChannel = (
                "copilot" if conv_id.startswith("copilot:") else "customer"
            )
            raw_thread = conv_id.removeprefix("copilot:")
            first_human = next(
                (m.content for m in ordered if m.role == "human"),
                ordered[0].content,
            )
            last_msg = ordered[-1]
            summaries.append(
                ConversationSummary(
                    conversation_id=conv_id,
                    thread_id=raw_thread,
                    mode=conv_mode,
                    title=first_human[:48],
                    message_count=len(ordered),
                    last_message=last_msg.content,
                    last_message_role=last_msg.role,
                    created_at=ordered[0].created_at,
                    updated_at=last_msg.created_at,
                )
            )
        summaries.sort(key=lambda s: s.updated_at, reverse=True)
        return ConversationListPage(
            items=tuple(summaries[offset : offset + limit]),
            total=len(summaries),
            limit=limit,
            offset=offset,
        )

    async def list_conversation_messages(
        self,
        *,
        org_id: UUID,
        user_id: UUID,
        conversation_id: str,
        mode: PersistedConversationChannel | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> ConversationMessagesPage | None:
        if mode == "customer" and conversation_id.startswith("copilot:"):
            return None
        scoped = (
            f"copilot:{conversation_id}"
            if mode == "copilot" and not conversation_id.startswith("copilot:")
            else conversation_id
        )
        matched = [
            msg
            for r_org, r_user, r_conv, msg in self.rows
            if r_org == org_id and r_user == user_id and r_conv == scoped
        ]
        if not matched:
            return None
        ordered = sorted(matched, key=lambda m: m.message_order)
        conv_mode: PersistedConversationChannel = (
            "copilot" if scoped.startswith("copilot:") else "customer"
        )
        return ConversationMessagesPage(
            conversation_id=scoped,
            thread_id=scoped.removeprefix("copilot:"),
            mode=conv_mode,
            messages=tuple(ordered[offset : offset + limit]),
            total=len(ordered),
            limit=limit,
            offset=offset,
        )


def _signed_headers(
    method: str,
    path: str,
    *,
    req_id: str | None = None,
    ts: int | None = None,
) -> dict[str, str]:
    now_ts = int(time.time()) if ts is None else ts
    rid = str(uuid4()) if req_id is None else req_id
    sig = build_internal_signature(
        service_id="agentic-backend",
        timestamp=now_ts,
        method=method,
        path=path,
        raw_body=b"",
        secret=SECRET,
        request_id=rid,
    )
    return {
        "X-Service-Id": "agentic-backend",
        "X-Timestamp": str(now_ts),
        "X-Request-ID": rid,
        "X-Service-Signature": sig,
    }


@pytest.mark.asyncio
async def test_internal_conversation_endpoints_enforce_hmac_ownership_and_pagination() -> None:
    replay = _InMemoryReplayTransport()
    verifier = InternalServiceVerifier(
        internal_service_key=SECRET,
        replay_transport=replay,  # type: ignore[arg-type]
    )
    app = create_app(
        request_service=AuthenticatedRequestService(
            identity_resolver=_DummyIdentityResolver(),
            graph=_DummyGraph(),
        ),
        checkpointer=InMemorySaver(),
        readiness_check=lambda: __import__("asyncio").sleep(0, result=True),
        internal_verifier=verifier,
        conversation_repo=_FakeConversationRepo(),
    )

    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client:
            # 1. Missing or invalid HMAC or raw JWT rejected (401)
            assert (
                await client.get(
                    "/internal/conversations",
                    params={"org_id": str(ORG_A), "user_id": str(CHARLIE)},
                    headers={"Authorization": "Bearer raw-user-jwt"},
                )
            ).status_code == 401

            # 2. Rapid same-second GETs succeed with distinct X-Request-ID nonces & pagination works
            r1 = await client.get(
                "/internal/conversations",
                params={"org_id": str(ORG_A), "user_id": str(CHARLIE), "limit": 1, "offset": 0},
                headers=_signed_headers("GET", "/internal/conversations"),
            )
            r2 = await client.get(
                "/internal/conversations",
                params={"org_id": str(ORG_A), "user_id": str(CHARLIE), "limit": 1, "offset": 1},
                headers=_signed_headers("GET", "/internal/conversations"),
            )
            assert r1.status_code == 200
            assert r2.status_code == 200
            assert r1.json()["total"] == 2
            assert len(r1.json()["items"]) == 1
            assert r1.json()["items"][0]["thread_id"] == "22222222-bbbb-4222-8222-222222222222"
            assert r2.json()["items"][0]["thread_id"] == "11111111-aaaa-4111-8111-111111111111"
            assert r2.json()["items"][0]["message_count"] == 2

            # 3. Exact header replay within 120s is rejected (401)
            replayed_hdrs = _signed_headers("GET", "/internal/conversations")
            assert (
                await client.get(
                    "/internal/conversations",
                    params={"org_id": str(ORG_A), "user_id": str(CHARLIE)},
                    headers=replayed_hdrs,
                )
            ).status_code == 200
            assert (
                await client.get(
                    "/internal/conversations",
                    params={"org_id": str(ORG_A), "user_id": str(CHARLIE)},
                    headers=replayed_hdrs,
                )
            ).status_code == 401

            # 4. Chronological message retrieval for Charlie's thread
            msg_path = "/internal/conversations/11111111-aaaa-4111-8111-111111111111/messages"
            r_msgs = await client.get(
                msg_path,
                params={"org_id": str(ORG_A), "user_id": str(CHARLIE)},
                headers=_signed_headers("GET", msg_path),
            )
            assert r_msgs.status_code == 200
            msgs = r_msgs.json()["messages"]
            assert [(m["role"], m["message_order"]) for m in msgs] == [("human", 1), ("ai", 2)]

            # 5. Copilot channel resolution works for Bob, fails for Charlie (404)
            copilot_path = "/internal/conversations/33333333-cccc-4333-8333-333333333333/messages"
            assert (
                await client.get(
                    copilot_path,
                    params={"org_id": str(ORG_A), "user_id": str(BOB), "mode": "copilot"},
                    headers=_signed_headers("GET", copilot_path),
                )
            ).status_code == 200
            assert (
                await client.get(
                    msg_path,
                    params={"org_id": str(ORG_A), "user_id": str(BOB)},
                    headers=_signed_headers("GET", msg_path),
                )
            ).status_code == 404

            # 6. Cross-organization access returns 404 even with matching conversation_id
            assert (
                await client.get(
                    msg_path,
                    params={"org_id": str(ORG_B), "user_id": str(CHARLIE)},
                    headers=_signed_headers("GET", msg_path),
                )
            ).status_code == 404


@pytest.mark.asyncio
async def test_internal_conversations_supports_ticket_id_filter_and_metadata() -> None:
    ticket_a = UUID("aaaaaaaa-1111-4111-8111-111111111111")
    ticket_b = UUID("bbbbbbbb-2222-4222-8222-222222222222")
    captured_calls: list[dict[str, object]] = []

    class _TicketAwareRepo(_FakeConversationRepo):
        async def list_conversations(
            self,
            *,
            org_id: UUID,
            user_id: UUID,
            mode: PersistedConversationChannel | None = None,
            ticket_id: UUID | None = None,
            limit: int = 20,
            offset: int = 0,
        ) -> ConversationListPage:
            captured_calls.append({"ticket_id": ticket_id, "mode": mode})
            page = await super().list_conversations(
                org_id=org_id,
                user_id=user_id,
                mode=mode,
                ticket_id=ticket_id,
                limit=limit,
                offset=offset,
            )
            tagged = []
            for item in page.items:
                item_ticket = str(ticket_a) if item.mode == "copilot" else None
                if ticket_id is not None and item_ticket != str(ticket_id):
                    continue
                tagged.append(item.model_copy(update={"ticket_id": item_ticket}))
            return ConversationListPage(
                items=tuple(tagged),
                total=len(tagged),
                limit=page.limit,
                offset=page.offset,
            )

    replay = _InMemoryReplayTransport()
    verifier = InternalServiceVerifier(
        internal_service_key=SECRET,
        replay_transport=replay,  # type: ignore[arg-type]
    )
    app = create_app(
        request_service=AuthenticatedRequestService(
            identity_resolver=_DummyIdentityResolver(),
            graph=_DummyGraph(),
        ),
        checkpointer=InMemorySaver(),
        readiness_check=lambda: __import__("asyncio").sleep(0, result=True),
        internal_verifier=verifier,
        conversation_repo=_TicketAwareRepo(),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            path = "/internal/conversations"
            r_a = await client.get(
                path,
                params={
                    "org_id": str(ORG_A),
                    "user_id": str(BOB),
                    "mode": "copilot",
                    "ticket_id": str(ticket_a),
                },
                headers=_signed_headers("GET", path),
            )
            assert r_a.status_code == 200
            assert len(r_a.json()["items"]) == 1
            assert r_a.json()["items"][0]["ticket_id"] == str(ticket_a)

            r_b = await client.get(
                path,
                params={
                    "org_id": str(ORG_A),
                    "user_id": str(BOB),
                    "mode": "copilot",
                    "ticket_id": str(ticket_b),
                },
                headers=_signed_headers("GET", path),
            )
            assert r_b.status_code == 200
            assert r_b.json()["items"] == []
            assert captured_calls == [
                {"ticket_id": ticket_a, "mode": "copilot"},
                {"ticket_id": ticket_b, "mode": "copilot"},
            ]


@pytest.mark.asyncio
async def test_internal_conversation_messages_forwards_ticket_id_and_rejects_mismatch() -> None:
    ticket_a = UUID("aaaaaaaa-1111-4111-8111-111111111111")
    ticket_b = UUID("bbbbbbbb-2222-4222-8222-222222222222")
    msg_calls: list[dict[str, object]] = []

    class _TicketScopedMsgRepo(_FakeConversationRepo):
        async def list_conversation_messages(
            self,
            *,
            org_id: UUID,
            user_id: UUID,
            conversation_id: str,
            mode: PersistedConversationChannel | None = None,
            ticket_id: UUID | None = None,
            limit: int = 100,
            offset: int = 0,
        ) -> ConversationMessagesPage | None:
            msg_calls.append({"conversation_id": conversation_id, "ticket_id": ticket_id})
            if ticket_id == ticket_b:
                return None
            return await super().list_conversation_messages(
                org_id=org_id,
                user_id=user_id,
                conversation_id=conversation_id,
                mode=mode,
                limit=limit,
                offset=offset,
            )

    replay = _InMemoryReplayTransport()
    verifier = InternalServiceVerifier(
        internal_service_key=SECRET,
        replay_transport=replay,  # type: ignore[arg-type]
    )
    app = create_app(
        request_service=AuthenticatedRequestService(
            identity_resolver=_DummyIdentityResolver(),
            graph=_DummyGraph(),
        ),
        checkpointer=InMemorySaver(),
        readiness_check=lambda: __import__("asyncio").sleep(0, result=True),
        internal_verifier=verifier,
        conversation_repo=_TicketScopedMsgRepo(),
    )
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            path = "/internal/conversations/33333333-cccc-4333-8333-333333333333/messages"
            r_ok = await client.get(
                path,
                params={
                    "org_id": str(ORG_A),
                    "user_id": str(BOB),
                    "mode": "copilot",
                    "ticket_id": str(ticket_a),
                },
                headers=_signed_headers("GET", path),
            )
            assert r_ok.status_code == 200
            assert len(r_ok.json()["messages"]) == 1

            r_mismatch = await client.get(
                path,
                params={
                    "org_id": str(ORG_A),
                    "user_id": str(BOB),
                    "mode": "copilot",
                    "ticket_id": str(ticket_b),
                },
                headers=_signed_headers("GET", path),
            )
            assert r_mismatch.status_code == 404
            assert msg_calls == [
                {"conversation_id": "33333333-cccc-4333-8333-333333333333", "ticket_id": ticket_a},
                {"conversation_id": "33333333-cccc-4333-8333-333333333333", "ticket_id": ticket_b},
            ]
