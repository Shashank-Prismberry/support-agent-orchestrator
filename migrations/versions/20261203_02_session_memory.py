"""Extend session_messages for persistent human/ai session memory.

Revision ID: 20261203_02
Revises: 20261126_01
Create Date: 2026-12-03
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261203_02"
down_revision: str | Sequence[str] | None = "20261126_01"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AGENT_SCHEMA = "orchestrator"


def upgrade() -> None:
    op.add_column(
        "session_messages",
        sa.Column("role", sa.String(length=16), server_default="human", nullable=False),
        schema=AGENT_SCHEMA,
    )
    op.create_check_constraint(
        "ck_session_messages_role",
        "session_messages",
        "role IN ('human', 'ai')",
        schema=AGENT_SCHEMA,
    )
    op.add_column(
        "session_messages",
        sa.Column("execution_id", sa.Uuid(), nullable=True),
        schema=AGENT_SCHEMA,
    )
    op.create_foreign_key(
        "fk_session_messages_execution_scope",
        "session_messages",
        "executions",
        ["execution_id", "org_id", "user_id", "conversation_id"],
        ["execution_id", "org_id", "user_id", "conversation_id"],
        source_schema=AGENT_SCHEMA,
        referent_schema=AGENT_SCHEMA,
    )
    op.create_index(
        "uq_session_messages_one_ai_per_execution",
        "session_messages",
        ["execution_id"],
        unique=True,
        schema=AGENT_SCHEMA,
        postgresql_where=sa.text("role = 'ai'"),
    )
    op.create_index(
        "ix_session_messages_scope_order",
        "session_messages",
        ["org_id", "user_id", "conversation_id", "message_order"],
        unique=False,
        schema=AGENT_SCHEMA,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_session_messages_scope_order",
        table_name="session_messages",
        schema=AGENT_SCHEMA,
    )
    op.drop_index(
        "uq_session_messages_one_ai_per_execution",
        table_name="session_messages",
        schema=AGENT_SCHEMA,
    )
    op.drop_constraint(
        "fk_session_messages_execution_scope",
        "session_messages",
        schema=AGENT_SCHEMA,
        type_="foreignkey",
    )
    op.drop_column("session_messages", "execution_id", schema=AGENT_SCHEMA)
    op.drop_constraint(
        "ck_session_messages_role",
        "session_messages",
        schema=AGENT_SCHEMA,
        type_="check",
    )
    op.drop_column("session_messages", "role", schema=AGENT_SCHEMA)
