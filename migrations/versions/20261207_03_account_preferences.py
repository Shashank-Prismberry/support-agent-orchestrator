"""Create orchestrator.account_preferences for MEM-3B account-level memory.

Revision ID: 20261207_03
Revises: 20261203_02
Create Date: 2026-12-07
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "20261207_03"
down_revision: str | Sequence[str] | None = "20261203_02"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

AGENT_SCHEMA = "orchestrator"


def upgrade() -> None:
    op.create_table(
        "account_preferences",
        sa.Column("preference_id", sa.Uuid(), nullable=False),
        sa.Column("org_id", sa.Uuid(), nullable=False),
        sa.Column("user_id", sa.Uuid(), nullable=False),
        sa.Column("preference_key", sa.String(length=64), nullable=False),
        sa.Column("preference_value", sa.String(length=128), nullable=False),
        sa.Column("confirmed_by_user", sa.Boolean(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.CheckConstraint("confirmed_by_user = TRUE", name="ck_account_preferences_confirmed"),
        sa.PrimaryKeyConstraint("preference_id", name="pk_account_preferences"),
        sa.UniqueConstraint(
            "org_id",
            "user_id",
            "preference_key",
            name="uq_account_preferences_scope_key",
        ),
        schema=AGENT_SCHEMA,
    )
    op.create_index(
        "ix_account_preferences_scope",
        "account_preferences",
        ["org_id", "user_id"],
        unique=False,
        schema=AGENT_SCHEMA,
    )


def downgrade() -> None:
    op.drop_index(
        "ix_account_preferences_scope",
        table_name="account_preferences",
        schema=AGENT_SCHEMA,
    )
    op.drop_table("account_preferences", schema=AGENT_SCHEMA)
