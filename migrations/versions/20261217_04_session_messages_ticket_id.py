"""Add nullable ticket_id to orchestrator.session_messages for copilot conversation scoping.

Revision ID: 20261217_05
Revises: 20261207_04
Create Date: 2026-12-17
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261217_05"
down_revision: str | Sequence[str] | None = "20261207_04"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AGENT_SCHEMA = "orchestrator"


def upgrade() -> None:
    op.add_column(
        "session_messages",
        sa.Column("ticket_id", sa.Uuid(), nullable=True),
        schema=AGENT_SCHEMA,
    )
    op.create_index(
        "ix_session_messages_org_user_ticket",
        "session_messages",
        ["org_id", "user_id", "ticket_id"],
        unique=False,
        schema=AGENT_SCHEMA,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_session_messages_org_user_ticket",
        table_name="session_messages",
        schema=AGENT_SCHEMA,
    )
    op.drop_column("session_messages", "ticket_id", schema=AGENT_SCHEMA)
