"""Domain models for persisted session memory and message metadata."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

PersistedMessageRole = Literal["human", "ai"]
PersistedConversationChannel = Literal["customer", "copilot"]


class PersistedSessionMessage(BaseModel):
    """Immutable persisted conversation turn with provenance metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: UUID
    role: PersistedMessageRole
    content: str = Field(min_length=1)
    message_order: int = Field(ge=1)
    metadata: dict[str, Any] | None = None
    created_at: datetime


class ConversationSummary(BaseModel):
    """Tenant- and user-scoped conversation projection derived from session_messages."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: str = Field(min_length=1, max_length=200)
    thread_id: str = Field(min_length=1, max_length=200)
    mode: PersistedConversationChannel
    ticket_id: str | None = None
    title: str = Field(min_length=1, max_length=120)
    message_count: int = Field(ge=1)
    last_message: str = Field(min_length=1)
    last_message_role: PersistedMessageRole
    created_at: datetime
    updated_at: datetime


class ConversationListPage(BaseModel):
    """Paginated list of persisted conversations for one authenticated user."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    items: tuple[ConversationSummary, ...] = ()
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)


class ConversationMessagesPage(BaseModel):
    """Paginated chronological message history for a single owned conversation."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: str = Field(min_length=1, max_length=200)
    thread_id: str = Field(min_length=1, max_length=200)
    mode: PersistedConversationChannel
    messages: tuple[PersistedSessionMessage, ...] = ()
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
