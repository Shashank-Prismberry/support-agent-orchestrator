"""Unit tests for ContextAssemblyService and extract_search_terms."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, HumanMessage

from support_agent_orchestrator.application.context_assembly import (
    ContextAssemblyService,
    extract_search_terms,
)
from support_agent_orchestrator.domain.acceptance import TrustedRequestScope
from support_agent_orchestrator.domain.memory import PersistedSessionMessage

ORG_ID = UUID("11111111-1111-1111-1111-111111111111")
USER_ID = UUID("bbbbbbb1-1111-1111-1111-111111111111")


def _scope() -> TrustedRequestScope:
    return TrustedRequestScope(org_id=ORG_ID, user_id=USER_ID, conversation_id="conv-1")


def _msg(order: int, role: str, content: str) -> PersistedSessionMessage:
    return PersistedSessionMessage(
        message_id=uuid4(),
        role=role,  # type: ignore[arg-type]
        content=content,
        message_order=order,
        created_at=datetime.now(UTC),
    )


class _FakeMemoryRepo:
    def __init__(
        self,
        *,
        recent: tuple[PersistedSessionMessage, ...] = (),
        historical: tuple[PersistedSessionMessage, ...] = (),
    ) -> None:
        self.recent = recent
        self.historical = historical
        self.search_calls: list[tuple[tuple[str, ...], int, int | None]] = []
        self.load_calls: list[tuple[int, UUID | None]] = []

    async def load_messages_with_metadata(
        self,
        scope: TrustedRequestScope,
        *,
        limit: int = 20,
        exclude_message_id: UUID | None = None,
    ) -> tuple[PersistedSessionMessage, ...]:
        self.load_calls.append((limit, exclude_message_id))
        return self.recent[:limit]

    async def search_conversation_messages(
        self,
        scope: TrustedRequestScope,
        *,
        terms: Sequence[str],
        limit: int = 20,
        before_message_order: int | None = None,
    ) -> tuple[PersistedSessionMessage, ...]:
        self.search_calls.append((tuple(terms), limit, before_message_order))
        return self.historical[:limit]


def test_extract_search_terms_filters_stopwords_and_preserves_ids() -> None:
    terms = extract_search_terms("Please check TKT-101 and INV-999 for the billing error!")
    assert terms == ("TKT-101", "INV-999", "billing", "error")
    assert extract_search_terms("   ") == ()
    assert extract_search_terms("the and for with") == ()


async def test_assemble_context_empty_history_skips_search() -> None:
    repo = _FakeMemoryRepo(recent=())
    svc = ContextAssemblyService(memory_repository=repo)  # type: ignore[arg-type]
    res = await svc.assemble_context(_scope(), current_message="Check TKT-101")
    assert res == ()
    assert repo.search_calls == []


async def test_assemble_context_merges_recent_and_historical_chronologically() -> None:
    m1 = _msg(1, "human", "Earlier TKT-101 issue")
    m5 = _msg(5, "human", "Recent question")
    m6 = _msg(6, "ai", "Recent answer")
    repo = _FakeMemoryRepo(recent=(m5, m6), historical=(m1, m5))
    svc = ContextAssemblyService(memory_repository=repo)  # type: ignore[arg-type]

    excl = uuid4()
    res = await svc.assemble_context(
        _scope(), current_message="Update on TKT-101?", exclude_message_id=excl
    )
    assert repo.load_calls == [(6, excl)]
    assert repo.search_calls == [(("Update", "TKT-101"), 3, 5)]
    assert [type(m) for m in res] == [HumanMessage, HumanMessage, AIMessage]
    assert [m.content for m in res] == [
        "Earlier TKT-101 issue",
        "Recent question",
        "Recent answer",
    ]


async def test_assemble_context_respects_character_budget_without_truncating() -> None:
    m1 = _msg(1, "human", "A" * 50)
    m2 = _msg(2, "ai", "B" * 20)
    m3 = _msg(3, "human", "C" * 20)
    repo = _FakeMemoryRepo(recent=(m2, m3), historical=(m1,))
    svc = ContextAssemblyService(
        memory_repository=repo,  # type: ignore[arg-type]
        max_character_budget=45,
    )
    res = await svc.assemble_context(_scope(), current_message="Check AAAA")
    assert [m.content for m in res] == ["B" * 20, "C" * 20]


async def test_assemble_context_recent_only_when_no_useful_terms() -> None:
    m1 = _msg(2, "human", "Hello")
    m2 = _msg(3, "ai", "Hi!")
    repo = _FakeMemoryRepo(recent=(m1, m2), historical=(_msg(1, "human", "Old"),))
    svc = ContextAssemblyService(memory_repository=repo)  # type: ignore[arg-type]

    res = await svc.assemble_context(_scope(), current_message="the and for with")
    assert repo.search_calls == []
    assert [m.content for m in res] == ["Hello", "Hi!"]


async def test_assemble_context_deduplicates_duplicate_historical_results() -> None:
    dup = _msg(1, "human", "Earlier TKT-101")
    recent_msg = _msg(5, "ai", "Recent reply")
    repo = _FakeMemoryRepo(recent=(recent_msg,), historical=(dup, dup))
    svc = ContextAssemblyService(memory_repository=repo)  # type: ignore[arg-type]

    res = await svc.assemble_context(_scope(), current_message="Check TKT-101")
    assert [m.content for m in res] == ["Earlier TKT-101", "Recent reply"]


async def test_assemble_context_recent_priority_at_count_limit() -> None:
    h1 = _msg(1, "human", "Old TKT-101")
    r1 = _msg(2, "human", "Recent 1")
    r2 = _msg(3, "ai", "Recent 2")
    repo = _FakeMemoryRepo(recent=(r1, r2), historical=(h1,))
    svc = ContextAssemblyService(
        memory_repository=repo,  # type: ignore[arg-type]
        max_selected_messages=2,
    )
    res = await svc.assemble_context(_scope(), current_message="Check TKT-101")
    assert [m.content for m in res] == ["Recent 1", "Recent 2"]


async def test_assemble_context_empty_current_message_with_history() -> None:
    m1 = _msg(1, "human", "Hello")
    repo = _FakeMemoryRepo(recent=(m1,))
    svc = ContextAssemblyService(memory_repository=repo)  # type: ignore[arg-type]

    res = await svc.assemble_context(_scope(), current_message="   ")
    assert repo.search_calls == []
    assert [m.content for m in res] == ["Hello"]


def test_extract_search_terms_normalization_and_deduplication() -> None:
    terms = extract_search_terms("  TKT-101, tkt-101!  Billing   billing  INV-22? ")
    assert terms == ("TKT-101", "Billing", "INV-22")


def test_unsupported_persisted_role_raises_value_error() -> None:
    import pytest

    from support_agent_orchestrator.application.context_assembly import _to_langchain_message

    bad_msg = PersistedSessionMessage.model_construct(
        message_id=uuid4(),
        role="system",
        content="Not allowed",
        message_order=1,
        created_at=datetime.now(UTC),
    )
    with pytest.raises(ValueError, match="Unsupported persisted message role"):
        _to_langchain_message(bad_msg)
