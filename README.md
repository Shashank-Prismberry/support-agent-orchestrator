# Support Agent Orchestrator

Independent Python service for coordinating customer-support workflows. The
project uses LangGraph with a Ports and Adapters boundary; Backend remains the
authority for identity, authorization, business records, and side effects.

## Current implementation

Verified against the source tree and the unit suite on 2026-12-02. Everything
below runs against deterministic fakes; no live Groq, Backend, MCP or RAG call is
part of the test suite.

- Analyzer-first LangGraph with four request modes — Conversational, Quick,
  Context and Deep — in `graph/workflow.py`. Conversational answers directly;
  Quick/Context route through the Supervisor to exactly one specialist; Deep runs
  Planner → deterministic plan validation → `DagScheduler` → `AggregationService`
  → `ResponseSynthesisService`.
- Production composition root (`graph/production.py`): one shared
  `BaseChatModel` (Groq via `langchain-groq`) plus six LangChain structured-output
  adapters and the MCP client, with lifecycle management through
  `production_orchestration_lifespan`.
- Production MCP client (`infrastructure/adapters/mcp_client.py`) over FastMCP
  stdio: discovery, request-scoped JWT forwarding, canonical-tool filtering,
  specialist allowlists, argument validation, error translation and the refund
  safety gate.
- Framework-independent authenticated ingress (`application/ingress.py`,
  `ports/identity.py`): Bearer extraction → identity resolution → trusted graph
  input → ContextVar binding → graph invocation → guaranteed reset in `finally`.
- PostgreSQL atomic request acceptance. Migration `20261126_01` is applied to
  `orchestrator_db.orchestrator`.
- AGT-1.1 and AGT-1.2 are complete. Official AGT-2.1 is partially implemented:
  the MCP tool wiring exists, the RAG adapter does not.

Not implemented: the FastAPI transport and SSE endpoints, the worker process, the
LangGraph PostgreSQL checkpointer, the external RAG adapter, and the full
three-tier memory stores. There is no runnable service entry point yet, so the
production graph and MCP client are currently assembled by tests and by the
lifespan context manager only.

See [Project Handoff](docs/PROJECT_HANDOFF.md) for component wiring, database
state, commands, unresolved contract discrepancies and prioritized next steps.
[PROGRESS.md](PROGRESS.md) tracks deliverable status.

## Local environment

Use Python 3.12 and uv. Create `.env` from `.env.example` if it does not already
exist, then set local database, LLM and MCP values. The root `.env` is ignored by
Git and loaded by Pydantic Settings; exported variables take precedence.

Required for the application (`config/settings.py`):

- `DATABASE_URL` — must be `postgresql+asyncpg` and target `orchestrator_db`;
  anything else is rejected at settings validation.
- `AGENT_MIGRATION_DATABASE_URL` — separate credential for Alembic.
- `GROQ_API_KEY` and `GROQ_MODEL` — no model identifier is hardcoded; local
  development uses `openai/gpt-oss-20b`. `LLM_PROVIDER` defaults to `groq`.
- `MCP_SERVER_COMMAND` — mandatory before `production_orchestration_lifespan`
  can start; `MCP_SERVER_ARGS`/`MCP_SERVER_CWD`/`MCP_TIMEOUT_SECONDS` are optional.

Copy the optional `TEST_DATABASE_URL` example into `.env` only when you intend to
run PostgreSQL integration tests against `orchestrator_db`.

```bash
uv sync
source .venv/bin/activate
uv run alembic current
uv run pytest tests/unit -q
uv run pytest tests/integration/test_postgres_acceptance_integration.py -v
uv run pytest
uv run ruff check src tests migrations
uv run ruff format --check src tests migrations
```

`tests/unit` currently holds 881 tests. One of them,
`test_real_stdio_smoke_against_mcp_server`, spawns a real MCP stdio server and is
expected to be deselected without one:

```bash
uv run pytest tests/unit -k "not test_real_stdio_smoke_against_mcp_server" -q
```

The integration suite writes and cleans up generated acceptance records in
`orchestrator_db`; run it serially and do not point `TEST_DATABASE_URL` at
Backend's `support_ai_db`. Alembic upgrade is `uv run alembic upgrade head`.
