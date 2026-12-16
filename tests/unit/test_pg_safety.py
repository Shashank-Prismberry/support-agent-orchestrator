"""Unit tests for the local PostgreSQL test safety guard (no DB connections opened)."""

from __future__ import annotations

import pytest

from tests.pg_safety import UnsafeTestDatabaseError, validate_test_database_url


@pytest.mark.parametrize(
    "valid_url",
    [
        "postgresql+asyncpg://orchestrator_user:pass@localhost:5434/orchestrator_test_db",
        "postgresql+asyncpg://orchestrator_user:pass@127.0.0.1:5434/orchestrator_test_db",
        "postgresql://orchestrator_user:p%40ss%2F1@localhost:5434/orchestrator_test_db",
        "postgresql+asyncpg://orchestrator_user:pass@orchestrator-postgres-test:5432/orchestrator_test_db",
    ],
)
def test_validate_test_database_url_accepts_local_orchestrator_test_db(valid_url: str) -> None:
    normalized = validate_test_database_url(valid_url)
    assert normalized.startswith("postgresql+asyncpg://")
    assert normalized.endswith("/orchestrator_test_db")


@pytest.mark.parametrize(
    "unsafe_url",
    [
        None,
        "",
        "   ",
        "not-a-valid-url",
        "sqlite+aiosqlite:///./test.db",
        "postgresql+asyncpg://user:secret@lucidiya.c9iygkcoevbj.ap-southeast-2.rds.amazonaws.com:5432/orchestrator_test_db",
        "postgresql+asyncpg://user:secret@db.example.com:5432/orchestrator_test_db",
        "postgresql+asyncpg://user:secret@localhost:5434/orchestrator_db",
        "postgresql+asyncpg://user:secret@127.0.0.1:5434/support_ai_db",
        "postgresql+asyncpg://user:secret@localhost:5434/",
        "postgresql+asyncpg://user:secret@localhost:5434",
        "postgresql+asyncpg://user:secret@/orchestrator_test_db",
    ],
)
def test_validate_test_database_url_rejects_unsafe_or_invalid_urls(
    unsafe_url: str | None,
) -> None:
    with pytest.raises(UnsafeTestDatabaseError) as exc_info:
        validate_test_database_url(unsafe_url)
    # Never expose passwords or credentials in error messages
    assert "secret" not in str(exc_info.value)
