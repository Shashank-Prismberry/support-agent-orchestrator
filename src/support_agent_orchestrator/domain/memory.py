"""Domain models for persisted session memory and message metadata."""

from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

PersistedMessageRole = Literal["human", "ai"]


class PersistedSessionMessage(BaseModel):
    """Immutable persisted conversation turn with provenance metadata."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    message_id: UUID
    role: PersistedMessageRole
    content: str = Field(min_length=1)
    message_order: int = Field(ge=1)
    created_at: datetime
