"""Deterministic unit tests for AccountMemoryService (MEM-3C)."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from support_agent_orchestrator.application.account_memory import (
    AccountMemoryService,
    InvalidAccountPreferenceError,
)
from support_agent_orchestrator.domain.account_memory import (
    AccountPreference,
    AccountPreferenceKey,
    TrustedAccountScope,
)
from support_agent_orchestrator.ports.account_memory import (
    AccountMemoryError,
    AccountMemoryRepository,
)

ORG_A = UUID("11111111-1111-1111-1111-111111111111")
ORG_B = UUID("22222222-2222-2222-2222-222222222222")
USER_A = UUID("aaaaaaa1-1111-1111-1111-111111111111")
USER_B = UUID("bbbbbbb1-1111-1111-1111-111111111111")


class _FakeAccountMemoryRepository(AccountMemoryRepository):
    def __init__(self, *, exc: Exception | None = None) -> None:
        self._store: dict[tuple[UUID, UUID, AccountPreferenceKey], AccountPreference] = {}
        self._exc = exc
        self.upsert_calls: list[tuple[TrustedAccountScope, AccountPreferenceKey, str]] = []
        self.list_calls: list[tuple[TrustedAccountScope, int]] = []
        self.delete_calls: list[tuple[TrustedAccountScope, AccountPreferenceKey]] = []
        self.delete_all_calls: list[TrustedAccountScope] = []

    async def list_preferences(
        self,
        scope: TrustedAccountScope,
        *,
        limit: int = 10,
    ) -> tuple[AccountPreference, ...]:
        self.list_calls.append((scope, limit))
        if self._exc is not None:
            raise self._exc
        items = [
            pref
            for (o, u, _), pref in sorted(self._store.items(), key=lambda item: item[0][2])
            if o == scope.org_id and u == scope.user_id
        ]
        return tuple(items[:limit])

    async def upsert_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
        value: str,
    ) -> AccountPreference:
        self.upsert_calls.append((scope, key, value))
        if self._exc is not None:
            raise self._exc
        now = datetime.now(UTC)
        existing = self._store.get((scope.org_id, scope.user_id, key))
        pref = AccountPreference(
            preference_id=existing.preference_id if existing else uuid4(),
            org_id=scope.org_id,
            user_id=scope.user_id,
            preference_key=key,
            preference_value=value,
            confirmed_by_user=True,
            created_at=existing.created_at if existing else now,
            updated_at=now,
        )
        self._store[(scope.org_id, scope.user_id, key)] = pref
        return pref

    async def delete_preference(
        self,
        scope: TrustedAccountScope,
        *,
        key: AccountPreferenceKey,
    ) -> bool:
        self.delete_calls.append((scope, key))
        if self._exc is not None:
            raise self._exc
        return self._store.pop((scope.org_id, scope.user_id, key), None) is not None

    async def delete_all_preferences(
        self,
        scope: TrustedAccountScope,
    ) -> int:
        self.delete_all_calls.append(scope)
        if self._exc is not None:
            raise self._exc
        keys = [k for k in self._store if k[0] == scope.org_id and k[1] == scope.user_id]
        for k in keys:
            del self._store[k]
        return len(keys)


def test_constructor_requires_account_memory_repository() -> None:
    with pytest.raises(TypeError):
        AccountMemoryService(repository="not-a-repo")  # type: ignore[arg-type]


async def test_save_confirmed_preference_normalizes_and_upserts() -> None:
    repo = _FakeAccountMemoryRepository()
    service = AccountMemoryService(repository=repo)
    scope = TrustedAccountScope(org_id=ORG_A, user_id=USER_A)

    saved_tone = await service.save_confirmed_preference(
        scope, key="response_tone", value="  CONCISE  "
    )
    saved_lang = await service.save_confirmed_preference(
        scope, key="preferred_language", value="EN-us"
    )

    assert saved_tone.preference_value == "concise"
    assert saved_lang.preference_value == "en-US"
    assert repo.upsert_calls == [
        (scope, "response_tone", "concise"),
        (scope, "preferred_language", "en-US"),
    ]


async def test_save_confirmed_preference_rejects_invalid_input_without_calling_repo() -> None:
    repo = _FakeAccountMemoryRepository()
    service = AccountMemoryService(repository=repo)
    scope = TrustedAccountScope(org_id=ORG_A, user_id=USER_A)

    with pytest.raises(InvalidAccountPreferenceError):
        await service.save_confirmed_preference(
            scope,
            key="timezone",
            value="UTC",  # type: ignore[arg-type]
        )
    with pytest.raises(InvalidAccountPreferenceError):
        await service.save_confirmed_preference(scope, key="response_tone", value="casual")
    with pytest.raises(InvalidAccountPreferenceError):
        await service.save_confirmed_preference(scope, key="preferred_language", value="english")

    assert repo.upsert_calls == []


async def test_get_preferences_passes_scope_and_validates_limit() -> None:
    repo = _FakeAccountMemoryRepository()
    service = AccountMemoryService(repository=repo)
    scope = TrustedAccountScope(org_id=ORG_A, user_id=USER_A)

    pref = await service.save_confirmed_preference(scope, key="response_tone", value="formal")
    listed = await service.get_preferences(scope, limit=5)
    assert listed == (pref,)
    assert repo.list_calls == [(scope, 5)]

    with pytest.raises(InvalidAccountPreferenceError):
        await service.get_preferences(scope, limit=0)
    with pytest.raises(InvalidAccountPreferenceError):
        await service.get_preferences(scope, limit=11)


async def test_delete_and_delete_all_respect_scope_and_return_results() -> None:
    repo = _FakeAccountMemoryRepository()
    service = AccountMemoryService(repository=repo)
    scope_a = TrustedAccountScope(org_id=ORG_A, user_id=USER_A)
    scope_b = TrustedAccountScope(org_id=ORG_B, user_id=USER_B)

    await service.save_confirmed_preference(scope_a, key="response_tone", value="concise")
    await service.save_confirmed_preference(scope_a, key="preferred_language", value="fr")
    await service.save_confirmed_preference(scope_b, key="response_tone", value="detailed")

    assert await service.delete_preference(scope_a, key="response_tone") is True
    assert await service.delete_preference(scope_a, key="response_tone") is False
    assert await service.delete_all_preferences(scope_a) == 1
    assert await service.get_preferences(scope_a) == ()
    assert len(await service.get_preferences(scope_b)) == 1

    with pytest.raises(InvalidAccountPreferenceError):
        await service.delete_preference(scope_a, key="timezone")  # type: ignore[arg-type]


async def test_scope_must_be_trusted_account_scope() -> None:
    repo = _FakeAccountMemoryRepository()
    service = AccountMemoryService(repository=repo)

    with pytest.raises(TypeError):
        await service.get_preferences({"org_id": ORG_A, "user_id": USER_A})  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        await service.save_confirmed_preference(
            None,
            key="response_tone",
            value="concise",  # type: ignore[arg-type]
        )


async def test_confirmation_boundary_exposes_only_explicit_save_and_no_llm_dependency() -> None:
    service = AccountMemoryService(repository=_FakeAccountMemoryRepository())
    assert not hasattr(service, "extract_preferences")
    assert not hasattr(service, "save_from_messages")
    assert hasattr(service, "save_confirmed_preference")


async def test_repository_exceptions_propagate_without_silencing() -> None:
    boom = AccountMemoryError("db unavailable")
    repo = _FakeAccountMemoryRepository(exc=boom)
    service = AccountMemoryService(repository=repo)
    scope = TrustedAccountScope(org_id=ORG_A, user_id=USER_A)

    with pytest.raises(AccountMemoryError, match="db unavailable"):
        await service.get_preferences(scope)
    with pytest.raises(AccountMemoryError, match="db unavailable"):
        await service.save_confirmed_preference(scope, key="response_tone", value="concise")
    with pytest.raises(AccountMemoryError, match="db unavailable"):
        await service.delete_preference(scope, key="response_tone")
    with pytest.raises(AccountMemoryError, match="db unavailable"):
        await service.delete_all_preferences(scope)
