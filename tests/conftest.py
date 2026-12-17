import os
from pathlib import Path
from uuid import UUID

import pytest
from dotenv import dotenv_values
from langchain_core.messages import HumanMessage

from support_agent_orchestrator.domain.context import TrustedUserContext

# Propagate ONLY TEST_DATABASE_URL from .env when not already set in the environment;
# never inject production/dev DATABASE_URL, MCP_BASE_URL, REDIS_URL, or API keys into unit tests.
if "TEST_DATABASE_URL" not in os.environ:
    _root_test_db_url = dotenv_values(Path(__file__).resolve().parents[1] / ".env").get(
        "TEST_DATABASE_URL"
    )
    if _root_test_db_url:
        os.environ["TEST_DATABASE_URL"] = _root_test_db_url

if os.getenv("USE_RDS", "true").strip().lower() in ("false", "0", "no"):
    os.environ["TEST_DATABASE_URL"] = os.getenv(
        "LOCAL_TEST_DATABASE_URL",
        "postgresql+asyncpg://orchestrator_user:orchestrator_pass@localhost:5433/orchestrator_test_db",
    )


@pytest.fixture
def trusted_context() -> TrustedUserContext:
    return TrustedUserContext(
        id=UUID("aaaaaaa1-1111-1111-1111-111111111111"),
        email="alice@orga.com",
        full_name="Alice Admin",
        org_id=UUID("11111111-1111-1111-1111-111111111111"),
        customer_id=None,
        role="Org_Admin",
        permissions=["*"],
        authorized_kb_tiers=["public", "internal_staff", "admin_only"],
    )


@pytest.fixture
def user_message() -> HumanMessage:
    return HumanMessage(content="I need help with my support request.", id="message-1")
