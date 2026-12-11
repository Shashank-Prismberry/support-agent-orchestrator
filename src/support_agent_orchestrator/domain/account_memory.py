"""Domain models and deterministic validation for account-level long-term memory.

Account preferences are scoped by ``(org_id, user_id)`` and restricted to explicit,
non-sensitive, user-confirmed presentation preferences. This module defines only the
domain contracts; the production confirmation workflow is not implemented here.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, model_validator

AccountPreferenceKey = Literal["response_tone", "preferred_language"]
ResponseTone = Literal["concise", "detailed", "formal", "friendly"]

ALLOWED_RESPONSE_TONES: frozenset[str] = frozenset({"concise", "detailed", "formal", "friendly"})
MAX_PREFERENCE_VALUE_LENGTH = 16

_LANGUAGE_CODE_PATTERN = re.compile(r"^([a-zA-Z]{2})(?:-([a-zA-Z]{2}))?$")


class TrustedAccountScope(BaseModel):
    """Immutable, tenant- and user-scoped identity for account memory operations."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    org_id: UUID
    user_id: UUID


def validate_preference_value(key: AccountPreferenceKey, value: str) -> str:
    """Validate and normalize a preference value deterministically for the given key."""
    if not isinstance(value, str):
        raise ValueError("Preference value must be a string")

    stripped = value.strip()
    if not stripped:
        raise ValueError("Preference value must not be empty")
    if len(stripped) > MAX_PREFERENCE_VALUE_LENGTH:
        raise ValueError(
            f"Preference value exceeds maximum length of {MAX_PREFERENCE_VALUE_LENGTH} characters"
        )

    if key == "response_tone":
        normalized = stripped.lower()
        if normalized not in ALLOWED_RESPONSE_TONES:
            raise ValueError(f"Unsupported response_tone value: {stripped!r}")
        return normalized

    if key == "preferred_language":
        match = _LANGUAGE_CODE_PATTERN.fullmatch(stripped)
        if match is None:
            raise ValueError(f"Malformed preferred_language code: {stripped!r}")
        lang = match.group(1).lower()
        region = match.group(2)
        return f"{lang}-{region.upper()}" if region is not None else lang

    raise ValueError(f"Unsupported preference key: {key!r}")


class AccountPreference(BaseModel):
    """Immutable persisted, user-confirmed account preference.

    Represents a preference already confirmed by the user. Production confirmation
    orchestration is outside the scope of this domain model.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    preference_id: UUID
    org_id: UUID
    user_id: UUID
    preference_key: AccountPreferenceKey
    preference_value: str
    confirmed_by_user: Literal[True]
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="after")
    def _validate_and_normalize_value(self) -> AccountPreference:
        normalized = validate_preference_value(self.preference_key, self.preference_value)
        object.__setattr__(self, "preference_value", normalized)
        return self
