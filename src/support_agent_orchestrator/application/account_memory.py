"""Application service for account-level long-term preference memory (MEM-3C).

Trust & Confirmation Boundary:
    ``AccountMemoryService`` operates strictly on a caller-supplied
    ``TrustedAccountScope(org_id, user_id)`` originating from an authenticated
    application boundary (never from LLM-generated arguments or conversation text).

    Preferences may be persisted ONLY via ``save_confirmed_preference()``, which
    must be invoked exclusively by a trusted application boundary after explicit
    user confirmation. No LLM node, planner, supervisor, specialist, or autonomous
    extraction workflow may invoke it. The production user-confirmation UI/API
    boundary is not implemented in this milestone.
"""

from __future__ import annotations

from support_agent_orchestrator.domain.account_memory import (
    AccountPreference,
    AccountPreferenceKey,
    TrustedAccountScope,
    validate_preference_value,
)
from support_agent_orchestrator.ports.account_memory import (
    DEFAULT_ACCOUNT_PREFERENCES_LIMIT,
    AccountMemoryRepository,
)

_APPROVED_KEYS: frozenset[str] = frozenset({"response_tone", "preferred_language"})


class InvalidAccountPreferenceError(ValueError):
    """Raised when an account preference key, value, or limit fails validation."""


def _validate_scope(scope: TrustedAccountScope) -> TrustedAccountScope:
    if not isinstance(scope, TrustedAccountScope):
        raise TypeError("Account memory operations require a TrustedAccountScope")
    return scope


def _validate_key(key: AccountPreferenceKey) -> AccountPreferenceKey:
    if not isinstance(key, str) or key not in _APPROVED_KEYS:
        raise InvalidAccountPreferenceError(f"Unsupported preference key: {key!r}")
    return key


def _validate_limit(limit: int) -> int:
    if (
        isinstance(limit, bool)
        or not isinstance(limit, int)
        or limit < 1
        or limit > DEFAULT_ACCOUNT_PREFERENCES_LIMIT
    ):
        raise InvalidAccountPreferenceError(
            f"Account preferences limit must be between 1 and {DEFAULT_ACCOUNT_PREFERENCES_LIMIT}"
        )
    return limit


class AccountMemoryService:
    """Coordinate trusted scope, deterministic validation, and account preference persistence."""

    def __init__(self, *, repository: AccountMemoryRepository) -> None:
        if not isinstance(repository, AccountMemoryRepository):
            raise TypeError("AccountMemoryService requires an AccountMemoryRepository")
        self._repository = repository

    async def get_preferences(
        self,
        scope: TrustedAccountScope,
        *,
        limit: int = DEFAULT_ACCOUNT_PREFERENCES_LIMIT,
    ) -> tuple[AccountPreference, ...]:
        """List confirmed account preferences for the trusted scope."""
        trusted_scope = _validate_scope(scope)
        validated_limit = _validate_limit(limit)
        return await self._repository.list_preferences(trusted_scope, limit=validated_limit)

    async def save_confirmed_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
        value: str,
    ) -> AccountPreference:
        """Persist an explicitly user-confirmed preference for the trusted scope.

        This method may only be called by a trusted application boundary after an
        explicit user confirmation. It must never be called autonomously by an LLM.
        """
        trusted_scope = _validate_scope(scope)
        validated_key = _validate_key(key)
        try:
            normalized_value = validate_preference_value(validated_key, value)
        except ValueError as exc:
            raise InvalidAccountPreferenceError(str(exc)) from exc
        return await self._repository.upsert_preference(
            trusted_scope,
            key=validated_key,
            value=normalized_value,
        )

    async def delete_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
    ) -> bool:
        """Delete one preference for the trusted scope; returns True if deleted."""
        trusted_scope = _validate_scope(scope)
        validated_key = _validate_key(key)
        return await self._repository.delete_preference(trusted_scope, key=validated_key)

    async def delete_all_preferences(
        self,
        scope: TrustedAccountScope,
    ) -> int:
        """Delete all preferences for the trusted scope; returns deleted record count."""
        trusted_scope = _validate_scope(scope)
        return await self._repository.delete_all_preferences(trusted_scope)
