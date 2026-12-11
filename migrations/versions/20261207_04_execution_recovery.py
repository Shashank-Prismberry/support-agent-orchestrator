"""Add lease and recovery tracking columns to orchestrator.executions.

Revision ID: 20261207_04
Revises: 20261207_03
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261207_04"
down_revision: str | Sequence[str] | None = "20261207_03"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AGENT_SCHEMA = "orchestrator"


def upgrade() -> None:
    op.add_column(
        "executions",
        sa.Column("lease_owner", sa.String(length=128), nullable=True),
        schema=AGENT_SCHEMA,
    )
    op.add_column(
        "executions",
        sa.Column("lease_expires_at", sa.DateTime(timezone=True), nullable=True),
        schema=AGENT_SCHEMA,
    )
    op.add_column(
        "executions",
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        schema=AGENT_SCHEMA,
    )
    op.create_index(
        "ix_executions_scope_status_lease",
        "executions",
        ["org_id", "user_id", "conversation_id", "status", "lease_expires_at"],
        unique=False,
        schema=AGENT_SCHEMA,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_executions_scope_status_lease",
        table_name="executions",
        schema=AGENT_SCHEMA,
    )
    op.drop_column("executions", "updated_at", schema=AGENT_SCHEMA)
    op.drop_column("executions", "lease_expires_at", schema=AGENT_SCHEMA)
    op.drop_column("executions", "lease_owner", schema=AGENT_SCHEMA)
