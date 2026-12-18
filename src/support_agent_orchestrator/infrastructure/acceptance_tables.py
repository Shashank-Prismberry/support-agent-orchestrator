"""SQLAlchemy Core tables for atomic inbound request acceptance."""

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Column,
    DateTime,
    ForeignKeyConstraint,
    Identity,
    Integer,
    MetaData,
    PrimaryKeyConstraint,
    SmallInteger,
    String,
    Table,
    Text,
    UniqueConstraint,
    Uuid,
    func,
)
from sqlalchemy.dialects.postgresql import JSONB

from support_agent_orchestrator.infrastructure.database import AGENT_METADATA, AGENT_SCHEMA

metadata: MetaData = AGENT_METADATA

session_messages = Table(
    "session_messages",
    metadata,
    Column("message_id", Uuid(as_uuid=True), primary_key=True),
    Column("message_order", BigInteger, Identity(always=True), nullable=False),
    Column("org_id", Uuid(as_uuid=True), nullable=False),
    Column("user_id", Uuid(as_uuid=True), nullable=False),
    Column("conversation_id", String(200), nullable=False),
    Column("role", String(16), nullable=False, server_default="human"),
    Column("execution_id", Uuid(as_uuid=True), nullable=True),
    Column("ticket_id", Uuid(as_uuid=True), nullable=True),
    Column("content", Text, nullable=False),
    Column("metadata_json", JSONB, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("role IN ('human', 'ai')", name="ck_session_messages_role"),
    ForeignKeyConstraint(
        ["execution_id", "org_id", "user_id", "conversation_id"],
        [
            f"{AGENT_SCHEMA}.executions.execution_id",
            f"{AGENT_SCHEMA}.executions.org_id",
            f"{AGENT_SCHEMA}.executions.user_id",
            f"{AGENT_SCHEMA}.executions.conversation_id",
        ],
        name="fk_session_messages_execution_scope",
    ),
    UniqueConstraint(
        "message_order",
        name="uq_session_messages_message_order",
    ),
    UniqueConstraint(
        "message_id",
        "org_id",
        "user_id",
        "conversation_id",
        name="uq_session_messages_scope_identity",
    ),
    PrimaryKeyConstraint("message_id", name="pk_session_messages"),
    schema=AGENT_SCHEMA,
)

executions = Table(
    "executions",
    metadata,
    Column("execution_id", Uuid(as_uuid=True), primary_key=True),
    Column("org_id", Uuid(as_uuid=True), nullable=False),
    Column("user_id", Uuid(as_uuid=True), nullable=False),
    Column("conversation_id", String(200), nullable=False),
    Column("status", String(32), nullable=False, server_default="accepted"),
    Column("dispatch_eligible", Boolean, nullable=False, server_default="true"),
    Column("lease_owner", String(128), nullable=True),
    Column("lease_expires_at", DateTime(timezone=True), nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint(
        "status IN ('accepted', 'running', 'waiting_for_approval', 'completed', "
        "'failed', 'cancellation_requested', 'cancelled')",
        name="ck_executions_lifecycle_state",
    ),
    UniqueConstraint(
        "execution_id",
        "org_id",
        "user_id",
        "conversation_id",
        name="uq_executions_scope_identity",
    ),
    PrimaryKeyConstraint("execution_id", name="pk_executions"),
    schema=AGENT_SCHEMA,
)

idempotency_records = Table(
    "idempotency_records",
    metadata,
    Column("org_id", Uuid(as_uuid=True), primary_key=True),
    Column("user_id", Uuid(as_uuid=True), primary_key=True),
    Column("conversation_id", String(200), primary_key=True),
    Column("request_id", String(200), primary_key=True),
    Column("execution_id", Uuid(as_uuid=True), nullable=False),
    Column("message_id", Uuid(as_uuid=True), nullable=False),
    Column("fingerprint_version", SmallInteger, nullable=False),
    Column("payload_fingerprint", String(64), nullable=False),
    Column("created_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    CheckConstraint("fingerprint_version > 0", name="ck_idempotency_fingerprint_version"),
    CheckConstraint(
        "length(payload_fingerprint) = 64",
        name="ck_idempotency_fingerprint_length",
    ),
    ForeignKeyConstraint(
        ["execution_id", "org_id", "user_id", "conversation_id"],
        [
            f"{AGENT_SCHEMA}.executions.execution_id",
            f"{AGENT_SCHEMA}.executions.org_id",
            f"{AGENT_SCHEMA}.executions.user_id",
            f"{AGENT_SCHEMA}.executions.conversation_id",
        ],
        name="fk_idempotency_execution_scope",
        ondelete="RESTRICT",
    ),
    ForeignKeyConstraint(
        ["message_id", "org_id", "user_id", "conversation_id"],
        [
            f"{AGENT_SCHEMA}.session_messages.message_id",
            f"{AGENT_SCHEMA}.session_messages.org_id",
            f"{AGENT_SCHEMA}.session_messages.user_id",
            f"{AGENT_SCHEMA}.session_messages.conversation_id",
        ],
        name="fk_idempotency_message_scope",
        ondelete="RESTRICT",
    ),
    PrimaryKeyConstraint(
        "org_id",
        "user_id",
        "conversation_id",
        "request_id",
        name="pk_idempotency_records",
    ),
    schema=AGENT_SCHEMA,
)

conversation_pagination_states = Table(
    "conversation_pagination_states",
    metadata,
    Column("org_id", Uuid(as_uuid=True), nullable=False),
    Column("user_id", Uuid(as_uuid=True), nullable=False),
    Column("conversation_id", String(200), nullable=False),
    Column("resource_type", String(64), nullable=False),
    Column("tool_name", String(64), nullable=False),
    Column("scope_hash", String(64), nullable=False, server_default=""),
    Column("applied_filters", JSONB, nullable=False, server_default="{}"),
    Column("sort_order", String(64), nullable=False, server_default="created_at_desc"),
    Column("page_size", Integer, nullable=False, server_default="10"),
    Column("total_count", Integer, nullable=True),
    Column("returned_count", Integer, nullable=False, server_default="0"),
    Column("range_start", Integer, nullable=False, server_default="0"),
    Column("range_end", Integer, nullable=False, server_default="0"),
    Column("has_next", Boolean, nullable=False, server_default="false"),
    Column("has_previous", Boolean, nullable=False, server_default="false"),
    Column("next_cursor", Text, nullable=True),
    Column("previous_cursor", Text, nullable=True),
    Column("displayed_items", JSONB, nullable=False, server_default="[]"),
    Column("updated_at", DateTime(timezone=True), nullable=False, server_default=func.now()),
    Column("expires_at", DateTime(timezone=True), nullable=False),
    PrimaryKeyConstraint(
        "org_id",
        "user_id",
        "conversation_id",
        name="pk_conversation_pagination_states",
    ),
    schema=AGENT_SCHEMA,
)
