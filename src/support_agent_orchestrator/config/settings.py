"""Environment-backed configuration for the Agent service."""

from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit, urlunsplit

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ArgumentError

AGENT_DATABASE = "orchestrator_db"
AGENT_TEST_DATABASE = "orchestrator_test_db"
ALLOWED_AGENT_DATABASES = frozenset({AGENT_DATABASE, AGENT_TEST_DATABASE})
ROOT_ENV_FILE = Path(__file__).resolve().parents[3] / ".env"
SETTINGS_CONFIG = SettingsConfigDict(
    env_file=ROOT_ENV_FILE,
    env_file_encoding="utf-8",
    extra="ignore",
)


def _normalize_http_url(value: str, *, setting_name: str, append_mcp_if_root: bool = False) -> str:
    cleaned = value.strip().rstrip("/")
    if not cleaned.startswith(("http://", "https://")):
        raise ValueError(f"{setting_name} must be an http:// or https:// URL")
    parsed = urlsplit(cleaned)
    if not parsed.netloc:
        raise ValueError(f"{setting_name} must include a valid host")
    if append_mcp_if_root and parsed.path in ("", "/"):
        return urlunsplit((parsed.scheme, parsed.netloc, "/mcp", parsed.query, parsed.fragment))
    return cleaned


class Settings(BaseSettings):
    """Runtime settings sourced from environment variables."""

    model_config = SETTINGS_CONFIG

    use_rds: bool = Field(default=True, validation_alias="USE_RDS")
    database_url: SecretStr
    local_database_url: str = Field(
        default="postgresql+asyncpg://orchestrator_user:orchestrator_pass@localhost:5433/orchestrator_db",
        validation_alias="LOCAL_DATABASE_URL",
    )
    max_concurrency: int = Field(default=3, ge=1, le=10)
    task_timeout_seconds: float = Field(default=30.0, gt=0.0)
    workflow_deadline_seconds: float = Field(default=120.0, gt=0.0)

    # Centralized LLM provider configuration (model name intentionally configurable)
    llm_provider: str = Field(default="groq")
    groq_api_key: SecretStr | None = Field(default=None)
    groq_model: str | None = Field(default=None)
    gemini_api_key: SecretStr | None = Field(default=None)
    gemini_model: str | None = Field(default=None)
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_tokens: int | None = Field(default=None, ge=1)

    # MCP server configuration: v4.1 defaults to Streamable HTTP (/mcp) with service auth;
    # STDIO remains available only as an explicit local-development option.
    mcp_transport: Literal["streamable_http", "stdio"] = Field(default="streamable_http")
    mcp_base_url: str | None = Field(default=None)
    mcp_internal_service_key: SecretStr | None = Field(default=None)
    mcp_server_command: str | None = Field(default=None)
    mcp_server_args: str = Field(default="")
    mcp_server_cwd: str | None = Field(default=None)
    mcp_timeout_seconds: float = Field(default=15.0, gt=0.0)

    # Redis Streams worker & event protocol (v4.1)
    redis_url: SecretStr | None = Field(default=None)
    redis_stream_key: str = Field(default="stream:chat_jobs", min_length=1)
    redis_dlq_stream_key: str = Field(default="stream:chat_jobs:dlq", min_length=1)
    redis_consumer_group: str = Field(default="orchestrator_workers", min_length=1)
    hitl_decisions_stream_key: str = Field(default="stream:hitl_decisions", min_length=1)
    hitl_decisions_dlq_stream_key: str = Field(default="stream:hitl_decisions:dlq", min_length=1)
    hitl_decisions_consumer_group: str = Field(default="orchestrator_hitl_workers", min_length=1)
    redis_worker_id: str | None = Field(default=None)
    redis_read_count: int = Field(default=5, ge=1, le=50)
    redis_read_block_ms: int = Field(default=2000, ge=100, le=30000)
    redis_reclaim_idle_ms: int = Field(default=60000, ge=1000)
    redis_max_delivery_attempts: int = Field(default=3, ge=1, le=20)
    redis_job_lock_ttl_seconds: int = Field(default=120, ge=30)
    redis_lock_renew_interval_seconds: float = Field(default=30.0, gt=0.0)
    redis_event_ttl_seconds: int = Field(default=3600, ge=60)
    worker_max_concurrency: int = Field(default=3, ge=1, le=20)

    # Internal service-to-service HMAC-SHA256 verification (Backend -> Orchestrator)
    internal_service_key: SecretStr | None = Field(default=None)
    internal_signature_max_skew_seconds: int = Field(default=60, ge=1, le=300)
    allowed_backend_service_ids: str = Field(default="agentic-backend")

    # External RAG retrieval HTTP boundary (separate from MCP)
    rag_base_url: str | None = Field(default=None)
    rag_service_token: SecretStr | None = Field(default=None)
    rag_timeout_seconds: float = Field(default=10.0, gt=0.0)

    # Backend HTTP integration settings (financial & legacy endpoints)
    backend_base_url: str = Field(default="http://localhost:8000/api/v1")
    backend_timeout_seconds: float = Field(default=10.0, gt=0.0)

    @field_validator("mcp_base_url")
    @classmethod
    def validate_mcp_base_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return _normalize_http_url(value, setting_name="MCP_BASE_URL", append_mcp_if_root=True)

    @field_validator("mcp_internal_service_key", "rag_service_token", "internal_service_key")
    @classmethod
    def validate_optional_secret(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        stripped = value.get_secret_value().strip()
        if not stripped:
            return None
        return SecretStr(stripped)

    @field_validator("redis_url")
    @classmethod
    def validate_redis_url(cls, value: SecretStr | None) -> SecretStr | None:
        if value is None:
            return None
        raw = value.get_secret_value().strip()
        if not raw:
            return None
        if not raw.startswith(("redis://", "rediss://")):
            raise ValueError("REDIS_URL must start with redis:// or rediss://")
        return SecretStr(raw)

    @field_validator("rag_base_url")
    @classmethod
    def validate_rag_base_url(cls, value: str | None) -> str | None:
        if value is None or not value.strip():
            return None
        return _normalize_http_url(value, setting_name="RAG_BASE_URL")

    @field_validator("backend_base_url")
    @classmethod
    def validate_backend_base_url(cls, value: str) -> str:
        return _normalize_http_url(value, setting_name="BACKEND_BASE_URL")

    @field_validator("database_url")
    @classmethod
    def validate_database_url(cls, value: SecretStr) -> SecretStr:
        """Restrict application persistence to the approved async driver and database."""

        return _validate_agent_database_url(value, setting_name="DATABASE_URL")

    @model_validator(mode="after")
    def validate_lock_timings(self) -> "Settings":
        if not self.use_rds:
            self.database_url = _validate_agent_database_url(
                SecretStr(self.local_database_url),
                setting_name="LOCAL_DATABASE_URL",
            )
        if self.redis_lock_renew_interval_seconds >= self.redis_job_lock_ttl_seconds:
            raise ValueError(
                "REDIS_LOCK_RENEW_INTERVAL_SECONDS must be strictly less than "
                "REDIS_JOB_LOCK_TTL_SECONDS"
            )
        return self

    def validate_production_worker_settings(self) -> None:
        """Fail closed when mandatory v4.1 worker and MCP settings are missing."""
        if self.redis_url is None or not self.redis_url.get_secret_value().strip():
            raise ValueError("REDIS_URL must be configured before starting the v4.1 worker.")
        if self.mcp_transport != "streamable_http":
            raise ValueError(
                "Production v4.1 worker requires MCP_TRANSPORT=streamable_http "
                "(STDIO is restricted to explicit local development)."
            )
        if not self.mcp_base_url:
            raise ValueError("MCP_BASE_URL must be configured for Streamable HTTP MCP transport.")
        if (
            self.mcp_internal_service_key is None
            or not self.mcp_internal_service_key.get_secret_value().strip()
        ):
            raise ValueError("MCP_INTERNAL_SERVICE_KEY must be a non-empty secret in production.")


class MigrationSettings(BaseSettings):
    """Separate credentials for Agent-owned Alembic operations."""

    model_config = SETTINGS_CONFIG

    use_rds: bool = Field(default=True, validation_alias="USE_RDS")
    database_url: SecretStr = Field(validation_alias="AGENT_MIGRATION_DATABASE_URL")
    local_database_url: str = Field(
        default="postgresql+asyncpg://orchestrator_user:orchestrator_pass@localhost:5433/orchestrator_db",
        validation_alias="LOCAL_AGENT_MIGRATION_DATABASE_URL",
    )

    @field_validator("database_url")
    @classmethod
    def validate_migration_database_url(cls, value: SecretStr) -> SecretStr:
        """Restrict migrations to the Agent database using the async driver."""

        return _validate_agent_database_url(
            value,
            setting_name="AGENT_MIGRATION_DATABASE_URL",
        )

    @model_validator(mode="after")
    def apply_local_database_toggle(self) -> "MigrationSettings":
        """Route Alembic migrations to local Postgres when USE_RDS=false."""
        if not self.use_rds:
            self.database_url = _validate_agent_database_url(
                SecretStr(self.local_database_url),
                setting_name="LOCAL_AGENT_MIGRATION_DATABASE_URL",
            )
        return self


def _validate_agent_database_url(value: SecretStr, *, setting_name: str) -> SecretStr:
    try:
        url = make_url(value.get_secret_value())
    except (ArgumentError, TypeError, ValueError):
        raise ValueError(f"{setting_name} must be a valid SQLAlchemy URL") from None

    if url.drivername != "postgresql+asyncpg":
        raise ValueError(f"{setting_name} must use the postgresql+asyncpg driver")
    if url.database not in ALLOWED_AGENT_DATABASES:
        raise ValueError(f"{setting_name} must target {AGENT_DATABASE} or {AGENT_TEST_DATABASE}")
    return value
