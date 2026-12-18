"""Add metadata_json to session_messages and create conversation_pagination_states table.

Revision ID: 20261218_06
Revises: 20261217_05
Create Date: 2026-12-18
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "20261218_06"
down_revision: str | Sequence[str] | None = "20261217_05"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AGENT_SCHEMA = "orchestrator"


def upgrade() -> None:
    op.add_column(
        "session_messages",
        sa.Column("metadata_json", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        schema=AGENT_SCHEMA,
    )

    op.create_table(
        "conversation_pagination_states",
        sa.Column("org_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("conversation_id", sa.String(length=200), nullable=False),
        sa.Column("resource_type", sa.String(length=64), nullable=False),
        sa.Column("tool_name", sa.String(length=64), nullable=False),
        sa.Column("scope_hash", sa.String(length=64), server_default="", nullable=False),
        sa.Column(
            "applied_filters",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "sort_order",
            sa.String(length=64),
            server_default="created_at_desc",
            nullable=False,
        ),
        sa.Column("page_size", sa.Integer(), server_default="10", nullable=False),
        sa.Column("total_count", sa.Integer(), nullable=True),
        sa.Column("returned_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("range_start", sa.Integer(), server_default="0", nullable=False),
        sa.Column("range_end", sa.Integer(), server_default="0", nullable=False),
        sa.Column("has_next", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("has_previous", sa.Boolean(), server_default="false", nullable=False),
        sa.Column("next_cursor", sa.Text(), nullable=True),
        sa.Column("previous_cursor", sa.Text(), nullable=True),
        sa.Column(
            "displayed_items",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint(
            "org_id",
            "user_id",
            "conversation_id",
            name="pk_conversation_pagination_states",
        ),
        schema=AGENT_SCHEMA,
    )
    op.create_index(
        "ix_pagination_states_expires_at",
        "conversation_pagination_states",
        ["expires_at"],
        unique=False,
        schema=AGENT_SCHEMA,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_pagination_states_expires_at",
        table_name="conversation_pagination_states",
        schema=AGENT_SCHEMA,
    )
    op.drop_table("conversation_pagination_states", schema=AGENT_SCHEMA)
    op.drop_column("session_messages", "metadata_json", schema=AGENT_SCHEMA)
