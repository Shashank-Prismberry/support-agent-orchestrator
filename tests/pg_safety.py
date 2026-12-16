"""Strict safety guard and scoped cleanup helpers for local PostgreSQL integration tests."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from sqlalchemy import text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

ALLOWED_TEST_DB_HOSTS: Final[frozenset[str]] = frozenset(
    {"localhost", "127.0.0.1", "orchestrator-postgres-test"}
)
ALLOWED_TEST_DB_NAME: Final[str] = "orchestrator_test_db"
ALLOWED_TEST_DB_DRIVERS: Final[frozenset[str]] = frozenset(
    {"postgresql", "postgresql+asyncpg"}
)


class UnsafeTestDatabaseError(ValueError):
    """Raised when TEST_DATABASE_URL is missing, malformed, remote, or not orchestrator_test_db."""


def validate_test_database_url(raw_url: str | None) -> str:
    """Validate that TEST_DATABASE_URL targets a local orchestrator_test_db instance.

    Never includes credentials or the full connection string in error messages.
    Returns an asyncpg-compatible URL string if valid.
    """
    if not isinstance(raw_url, str) or not raw_url.strip():
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL must be set to a local 'orchestrator_test_db' URL."
        )

    try:
        url = make_url(raw_url.strip())
    except ArgumentError:
        raise UnsafeTestDatabaseError(
            "TEST_DATABASE_URL is malformed and cannot be parsed."
        ) from None

    if url.drivername not in ALLOWED_TEST_DB_DRIVERS:
        raise UnsafeTestDatabaseError(
            f"TEST_DATABASE_URL must use 'postgresql' or 'postgresql+asyncpg', "
            f"got '{url.drivername}'."
        )

    host = (url.host or "").strip().lower()
    if not host:
        raise UnsafeTestDatabaseError("TEST_DATABASE_URL must specify a local hostname.")
    if "rds.amazonaws.com" in host or host not in ALLOWED_TEST_DB_HOSTS:
        raise UnsafeTestDatabaseError(
            f"TEST_DATABASE_URL host '{host}' is not an allowed local test host "
            f"({', '.join(sorted(ALLOWED_TEST_DB_HOSTS))})."
        )

    database = (url.database or "").strip()
    if not database:
        raise UnsafeTestDatabaseError("TEST_DATABASE_URL must specify a database name.")
    if database != ALLOWED_TEST_DB_NAME:
        raise UnsafeTestDatabaseError(
            f"TEST_DATABASE_URL must target '{ALLOWED_TEST_DB_NAME}', got '{database}'."
        )

    return url.set(drivername="postgresql+asyncpg").render_as_string(hide_password=False)


async def cleanup_checkpoints_for_threads(
    session_factory: async_sessionmaker[AsyncSession],
    thread_ids: Sequence[str],
) -> None:
    """Delete LangGraph checkpoint rows scoped strictly to the specified thread_ids."""
    clean_ids = [tid for tid in thread_ids if isinstance(tid, str) and tid]
    if not clean_ids:
        return
    async with session_factory() as session:
        async with session.begin():
            for table_name in ("checkpoint_writes", "checkpoint_blobs", "checkpoints"):
                exists = await session.scalar(
                    text(f"SELECT to_regclass('orchestrator.{table_name}')")
                )
                if exists is not None:
                    await session.execute(
                        text(
                            f"DELETE FROM orchestrator.{table_name} "
                            "WHERE thread_id = ANY(:thread_ids)"
                        ),
                        {"thread_ids": clean_ids},
                    )
