"""Unit tests for PersistedSessionMessage and session-memory search helpers."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from pydantic import ValidationError

from support_agent_orchestrator.domain.memory import PersistedSessionMessage
from support_agent_orchestrator.infrastructure.memory import (
    _escape_like_term,
    _normalize_search_terms,
)


def test_persisted_session_message_validation() -> None:
    msg_id = uuid4()
    now = datetime.now(UTC)
    human = PersistedSessionMessage(
        message_id=msg_id,
        role="human",
        content="Hello",
        message_order=1,
        created_at=now,
    )
    assert human.role == "human"
    assert human.message_id == msg_id
    assert human.message_order == 1

    ai = PersistedSessionMessage(
        message_id=uuid4(),
        role="ai",
        content="Hi there",
        message_order=2,
        created_at=now,
    )
    assert ai.role == "ai"

    with pytest.raises(ValidationError):
        PersistedSessionMessage(
            message_id=uuid4(),
            role="system",  # type: ignore[arg-type]
            content="Invalid",
            message_order=3,
            created_at=now,
        )


def test_escape_like_term_and_normalize_search_terms() -> None:
    assert _escape_like_term("100%_test\\path") == "100\\%\\_test\\\\path"
    assert _normalize_search_terms(["", "  ", "TKT-101", "tkt-101", "INV-9"]) == (
        "TKT-101",
        "INV-9",
    )
    assert _normalize_search_terms(["   ", ""]) == ()
