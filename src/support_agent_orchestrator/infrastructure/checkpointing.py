"""PostgreSQL-backed LangGraph checkpointer lifecycle scoped to the orchestrator schema."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

from support_agent_orchestrator.config.settings import (
    AGENT_DATABASE,
    ALLOWED_AGENT_DATABASES,
    Settings,
)
from support_agent_orchestrator.infrastructure.database import AGENT_SCHEMA


class CheckpointerConfigurationError(ValueError):
    """Raised when PostgreSQL checkpointer configuration is invalid (never exposes secrets)."""


REQUIRED_CHECKPOINT_TABLES: tuple[str, ...] = (
    "checkpoints",
    "checkpoint_blobs",
    "checkpoint_writes",
)

ALLOWED_CHECKPOINT_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("support_agent_orchestrator.application.planning", "PlanningResult"),
    ("support_agent_orchestrator.application.request_analysis", "AnalyzedRequest"),
    ("support_agent_orchestrator.domain.account_memory", "AccountPreference"),
    ("support_agent_orchestrator.domain.aggregation", "AggregatedEvidence"),
    ("support_agent_orchestrator.domain.aggregation", "AggregatedExecutionOutcome"),
    ("support_agent_orchestrator.domain.aggregation", "TaskOutcomeSummary"),
    ("support_agent_orchestrator.domain.context", "TrustedUserContext"),
    ("support_agent_orchestrator.domain.domain_guardrail", "DomainGuardrailDecision"),
    ("support_agent_orchestrator.domain.domain_guardrail", "OrganizationDomainConfig"),
    ("support_agent_orchestrator.domain.execution", "DagExecutionState"),
    ("support_agent_orchestrator.domain.execution", "EvidenceRef"),
    ("support_agent_orchestrator.domain.execution", "PendingApprovalOperation"),
    ("support_agent_orchestrator.domain.execution", "TaskResult"),
    ("support_agent_orchestrator.domain.planning", "ClarificationQuestion"),
    ("support_agent_orchestrator.domain.planning", "PlanProposal"),
    ("support_agent_orchestrator.domain.planning", "PlannedTask"),
    ("support_agent_orchestrator.domain.planning", "TaskCondition"),
    ("support_agent_orchestrator.domain.planning", "ValidatedPlan"),
    ("support_agent_orchestrator.domain.request_analysis", "RequestAnalysis"),
    ("support_agent_orchestrator.ports.analysis", "RequestAnalysisInput"),
    ("support_agent_orchestrator.ports.routing", "RoutingMessage"),
)


def create_checkpoint_serializer() -> JsonPlusSerializer:
    """Create a JsonPlusSerializer with explicit allowlisted Orchestrator state types."""
    return JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_CHECKPOINT_MSGPACK_MODULES)


async def verify_checkpoint_tables(pool: AsyncConnectionPool) -> None:
    """Verify required LangGraph checkpoint tables exist in the orchestrator schema."""
    missing: list[str] = []
    async with pool.connection() as conn:
        for table_name in REQUIRED_CHECKPOINT_TABLES:
            async with conn.cursor() as cur:
                await cur.execute(f"SELECT to_regclass('{AGENT_SCHEMA}.{table_name}') AS tbl")
                row = await cur.fetchone()
            tbl = row.get("tbl") if isinstance(row, dict) else (row[0] if row else None)
            if tbl is None:
                missing.append(f"{AGENT_SCHEMA}.{table_name}")
    if missing:
        raise CheckpointerConfigurationError(
            "Required LangGraph PostgreSQL checkpoint tables are missing in schema "
            f"'{AGENT_SCHEMA}': {', '.join(missing)}. Enable setup=True or initialize "
            "checkpointer tables before startup."
        )


def normalize_postgres_checkpoint_dsn(database_url: str) -> str:
    """Validate an Agent database URL and convert SQLAlchemy asyncpg DSN to psycopg DSN."""
    if not isinstance(database_url, str) or not database_url.strip():
        raise CheckpointerConfigurationError("A PostgreSQL database URL is required")
    try:
        url = make_url(database_url)
    except ArgumentError as exc:
        raise CheckpointerConfigurationError("Invalid PostgreSQL checkpointer URL") from exc

    if url.get_backend_name() != "postgresql":
        raise CheckpointerConfigurationError("Checkpointer requires a PostgreSQL database URL")
    if url.database not in ALLOWED_AGENT_DATABASES:
        raise CheckpointerConfigurationError(
            f"Checkpointer must target {AGENT_DATABASE}, not {url.database!r}"
        )

    psycopg_url = url.set(drivername="postgresql")
    return psycopg_url.render_as_string(hide_password=False)


def create_checkpoint_pool(
    database_url: str,
    *,
    min_size: int = 1,
    max_size: int = 5,
) -> AsyncConnectionPool:
    """Create a psycopg AsyncConnectionPool pinned to the orchestrator schema."""
    if min_size < 1 or max_size < min_size:
        raise ValueError("Invalid connection pool bounds for checkpointer")
    dsn = normalize_postgres_checkpoint_dsn(database_url)
    return AsyncConnectionPool(
        conninfo=dsn,
        min_size=min_size,
        max_size=max_size,
        open=False,
        kwargs={
            "autocommit": True,
            "prepare_threshold": 0,
            "row_factory": dict_row,
            "options": f"-c search_path={AGENT_SCHEMA}",
        },
    )


class PostgresCheckpointerManager:
    """Manage explicit open, schema setup, and close lifecycle for AsyncPostgresSaver."""

    def __init__(
        self,
        database_url: str,
        *,
        min_size: int = 1,
        max_size: int = 5,
    ) -> None:
        self._pool = create_checkpoint_pool(
            database_url,
            min_size=min_size,
            max_size=max_size,
        )
        self._saver: AsyncPostgresSaver | None = None

    @property
    def checkpointer(self) -> AsyncPostgresSaver:
        if self._saver is None:
            raise RuntimeError("PostgresCheckpointerManager has not been opened")
        return self._saver

    async def open(self, *, setup: bool = True) -> AsyncPostgresSaver:
        """Open the connection pool, setup or verify tables, and return the saver."""
        if self._saver is not None:
            return self._saver
        await self._pool.open(wait=True)
        try:
            saver = AsyncPostgresSaver(
                conn=self._pool,
                serde=create_checkpoint_serializer(),
            )
            if setup:
                await saver.setup()
            else:
                await verify_checkpoint_tables(self._pool)
            self._saver = saver
            return saver
        except BaseException:
            await self._pool.close()
            raise

    async def close(self) -> None:
        """Close the checkpointer connection pool cleanly."""
        self._saver = None
        await self._pool.close()


@asynccontextmanager
async def postgres_checkpointer_lifespan(
    *,
    settings: Settings | None = None,
    database_url: str | None = None,
    setup: bool = True,
    min_size: int = 1,
    max_size: int = 5,
) -> AsyncIterator[AsyncPostgresSaver]:
    """Async context manager owning PostgreSQL checkpointer pool startup and disposal."""
    if database_url is not None:
        resolved_url = database_url
    else:
        resolved_settings = settings or Settings()  # type: ignore[call-arg]
        resolved_url = resolved_settings.database_url.get_secret_value()

    manager = PostgresCheckpointerManager(
        resolved_url,
        min_size=min_size,
        max_size=max_size,
    )
    saver = await manager.open(setup=setup)
    try:
        yield saver
    finally:
        await manager.close()
