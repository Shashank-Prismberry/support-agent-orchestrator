"""Application-owned port and errors for account-level long-term memory."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from support_agent_orchestrator.domain.account_memory import (
    AccountPreference,
    AccountPreferenceKey,
    TrustedAccountScope,
)

DEFAULT_ACCOUNT_PREFERENCES_LIMIT = 10


class AccountMemoryError(RuntimeError):
    """Base error for account-level preference persistence failures."""


@runtime_checkable
class AccountMemoryRepository(Protocol):
    """Provider-independent boundary for tenant- and user-scoped account preferences."""

    async def list_preferences(
        self,
        scope: TrustedAccountScope,
        *,
        limit: int = DEFAULT_ACCOUNT_PREFERENCES_LIMIT,
    ) -> tuple[AccountPreference, ...]: ...

    async def upsert_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
        value: str,
    ) -> AccountPreference: ...

    async def delete_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
    ) -> bool: ...

    async def delete_all_preferences(
        self,
        scope: TrustedAccountScope,
    ) -> int: ...
