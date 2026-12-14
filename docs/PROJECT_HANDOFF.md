# Support Agent Orchestrator — Project Handoff

**Snapshot date:** 2026-12-02
**Purpose:** Self-contained status and continuation guide for a new coding agent.
**Supersedes:** the 2026-11-30 snapshot. Section B.1 records the production LLM/MCP/ingress work; earlier P1–P4 history is preserved unchanged.

## A. Project overview

This repository contains an independent orchestration service for a multi-tenant B2B customer-support product. It classifies and routes requests, coordinates specialist agents, and is intended to integrate with Backend APIs, MCP, RAG, and LLM providers. The Backend remains authoritative for authentication, authorization, business records, audit records, and business side effects.

The intended stack is Python 3.12, LangGraph, FastAPI/SSE, Pydantic Settings, SQLAlchemy async, PostgreSQL, Alembic, uv, pytest, and Ruff. Actual dependencies and implemented entry points are in `pyproject.toml` and `src/`.

The repository uses Ports and Adapters. Important directories:

- `src/support_agent_orchestrator/domain/` — typed domain contracts, execution state, and state models.
- `src/support_agent_orchestrator/ports/` — provider-independent interfaces.
- `src/support_agent_orchestrator/application/` — application services, node behavior, scheduler, and specialist dispatcher.
- `src/support_agent_orchestrator/graph/` — central LangGraph construction and workflow facade.
- `src/support_agent_orchestrator/infrastructure/` — PostgreSQL and adapters.
- `migrations/` — Agent-owned Alembic history.
- `tests/unit/` and `tests/integration/` — isolated and PostgreSQL-backed tests.
- `support_ai-backend/` — a separate, pre-existing Backend working tree. It is outside this Agent's ownership and was not changed during closeout.

There is not yet a FastAPI app, API transport, worker process, or runnable service entry point. The `api/` and `agents/` packages are empty and do not constitute a deployed API/worker implementation; `pyproject.toml` does not declare `fastapi` or `httpx`.

What does exist is an in-process assembly of the entire workflow: `graph/production.py` builds the production graph with a real Groq-backed chat model and the production MCP client, and `production_orchestration_lifespan` owns the MCP connection lifecycle. Section B.1 documents the wiring.

## B. Current milestone and implementation status

Official AGT names and order below are unchanged. ORCH labels remain proposed workstreams, not official AGT IDs.

| Work | Status | Main files/tests | Remaining work |
|---|---|---|---|
| AGT-1.1 — LangGraph State & Supervisor Node | Implemented; covered by full suite | `domain/state.py`, `domain/context.py`, `application/supervisor.py`, `ports/routing.py`, `graph/workflow.py`; `test_state.py`, `test_supervisor.py`, `test_workflow.py` | Preserve regression coverage. |
| AGT-1.2 — Specialized Sub-Agent Nodes | Implemented; covered by full suite | `application/specialists.py`, `application/prompts.py`, `ports/agents.py`; `test_specialists.py`, `test_specialist_workflow.py` | External capabilities are not wired. |
| AGT-2.1 — RAG & MCP Tool Wiring | In progress: MCP tool wiring implemented, RAG retrieval not implemented | MCP: `infrastructure/adapters/mcp_client.py`, `ports/mcp.py`, `domain/tool_contract.py`, `application/specialist_executor.py`; `test_production_mcp_client.py`, `test_mock_mcp.py`, `test_mcp_error_boundary.py`, `test_specialist_mcp_integration.py`, `test_mcp_evidence_aggregation_e2e.py`, `test_tool_contract.py`. RAG: `application/knowledge.py`, `domain/knowledge.py`, `ports/knowledge.py`; `test_knowledge_retrieval.py` | Implement the external RAG adapter and confirm RAG authentication/context propagation with the RAG owner. MCP transport/error behavior still needs owner confirmation. |
| AGT-3.1 — Human-in-the-Loop (HITL) Refund Gate | Complete (2026-12-07) | `domain/approval.py`, `ports/approval.py`, `specialist_executor.py`, `specialists.py`, `workflow.py`, `memory.py`, `session_orchestration.py`, `ingress.py`; `test_hitl_refund_gate.py`, `test_postgres_hitl_refund_integration.py` | Live Backend/MCP HTTP execution not run; relies on Backend `approve-refund`/`refund` contract. |
| AGT-3.2 — Graceful RBAC Refusal Handling | Complete (2026-12-07) | `application/specialists.py` (`format_safe_error_message`), `application/specialist_executor.py`, `application/response_synthesis.py`, `application/prompts.py`; `test_rbac_refusal.py`, `test_api_app.py`, `test_specialists.py`, `test_specialist_executor.py`, `test_response_synthesis.py`, `test_prompts.py` | Verified offline (`1,003 passed, 1 deselected`). `retrieve_kb` (AGT-2.1) unimplemented; Bob live seed discrepancy documented; PostgreSQL/live not re-run in Task 3. |
| AGT-4.1 — Adversarial Red-Teaming Suite | Not started | Existing unit tests cover component behavior, not the complete adversarial suite | Add cross-tenant, prompt-injection, capability, and approval-boundary tests. |
| AGT-4.2 — Interactive Demo UI | Not started | No UI | Choose the approved UI approach when this deliverable starts. |
| ORCH-P1 — Request Analysis and Mode Routing (proposed) | Implemented; covered by full suite | `domain/request_analysis.py`, `ports/analysis.py`, `application/request_analysis.py`, `graph/workflow.py`; `test_request_analysis.py`, `test_request_analyzer_port.py` | Evaluate classification quality with a real approved Analyzer provider. |
| ORCH-P2 — Deep Planning and Plan Validation (proposed) | Implemented; covered by full suite | `domain/planning.py`, `ports/planning.py`, `application/planning.py`, `graph/workflow.py`; `test_plan_validation.py`, `test_planning*.py` | Deep plans validated deterministically. |
| ORCH-P3 — Workflow Execution and Specialist Task Contract (proposed) | Implemented; covered by full suite (Commit `3875876`) | `domain/execution.py`, `ports/execution.py`, `application/specialist_executor.py`, `application/scheduler.py`, `graph/workflow.py`; `test_execution_domain.py`, `test_specialist_executor.py`, `test_scheduler.py`, `test_specialist_workflow.py` | Completed. Executes Deep DAG plans through injected scheduler; returns terminal `DagExecutionState`. |
| ORCH-P4 — Aggregation and Reliability (proposed) | Implemented, verified and merged (`30deca9`) | `domain/aggregation.py`, `ports/aggregation.py`, `application/aggregation.py`, `application/response_synthesis.py`, `graph/workflow.py`; `test_aggregation_domain.py`, `test_aggregation_service.py`, `test_response_synthesis.py`, `test_workflow.py`, `test_specialist_workflow.py` | Completed. Deterministic aggregation, response synthesis with citation validation and false-success fallback, and end-to-end multi-branch reliability. |
| Agent PostgreSQL acceptance foundation (no official AGT ID) | Implemented and locally integration-tested | `domain/acceptance.py`, `ports/acceptance.py`, `application/acceptance.py`, `infrastructure/acceptance.py`, `infrastructure/acceptance_tables.py`, `infrastructure/database.py`, `infrastructure/migrations.py`, `config/settings.py`, `migrations/env.py` | This is not job dispatch, a worker, checkpointing, SSE persistence, or the full memory system. |

Historical P3 closeout verification snapshot: complete unit test suite **537 passed** in 1.29s; Ruff check and formatting clean across all 64 files (Commit `3875876`).

Historical ORCH-P4 verification snapshot: complete unit test suite **607 passed** in 1.27s; focused P4 reliability suites **176 passed** in 0.79s; Ruff check and formatting passed across all 71 Orchestrator source, test, and migration files; `uv lock --check` passed. ORCH-P4 is now merged into `main` (`30deca9`).

Current production-integration verification snapshot (2026-12-02): **881 passed, 1 deselected** in `tests/unit`; **900 tests collected** overall; Ruff check clean; `ruff format --check` reports 104 files formatted; `compileall` exit 0. Deterministic fakes only. See section B.1.

### B.1 Production LLM, MCP and ingress integration (working tree, uncommitted)

Everything in this section was verified against deterministic fakes. No live Groq, Backend, MCP or RAG call was made.

**Composition root — `graph/production.py`**

- `build_production_orchestration_graph(*, settings=None, model_factory=None, chat_model=None, mcp_client=None)` constructs exactly one `BaseChatModel` and shares it with every LLM-powered component. Importing the module touches no credentials; model construction happens inside the call.
- `production_orchestration_lifespan(...)` opens `ProductionMCPClient`, calls `discover_tools()`, yields the graph, and closes the client on exit.
- `build_mcp_client_config(settings)` builds `MCPClientConfig` from `MCP_SERVER_COMMAND` / `MCP_SERVER_ARGS` / `MCP_SERVER_CWD` / `MCP_TIMEOUT_SECONDS`, and raises `MCPConfigurationError` when the command is missing. It never embeds credentials.
- `ChatModelFactory` (`infrastructure/adapters/llm.py`) supports exactly one provider (`groq` → `ChatGroq`) and raises `LLMConfigurationError` without echoing key values. `GROQ_MODEL` has no default; local development uses `openai/gpt-oss-20b`.

**Six LLM components and their structured-output mechanism**

| Component | Adapter | Structured output | Wire model fields |
|---|---|---|---|
| Request Analyzer | `LangChainRequestAnalyzer` | `with_structured_output(_RequestAnalysisWire)` | mode, intent, requested_outcomes |
| Supervisor Router | `LangChainSupervisorRouter` | `with_structured_output(_SupervisorRouteWire)` | specialist, reason |
| Deep Planner | `LangChainExecutionPlanner` | `with_structured_output(_PlanProposalWire)` | disposition, tasks, clarification_question |
| Specialist (triage/knowledge/billing) | `LangChainSpecialistGenerator` | `with_structured_output(_SpecialistDecisionWire, method="json_schema", include_raw=False)` | decision, response_text, tool_name, arguments_json, rationale |
| Conversational | `LangChainConversationalGenerator` | `method="json_schema", include_raw=False` | response_text |
| Response Synthesizer | `LangChainResponseSynthesizer` → `_LangChainSynthesisGenerator` | `method="json_schema", include_raw=False` | response_text |

All six invoke asynchronously via `ainvoke()`. Provider failures are logged by exception type only and re-raised as the owning layer's safe error (`RequestAnalyzerProviderError`, `SupervisorRoutingError`, `PlannerProviderError`, `SpecialistExecutionError`, `ConversationalResponseError`, `RuntimeError` for synthesis). Invalid structured output is rejected, never coerced. The synthesizer adapter wraps `ResponseSynthesisService`, so deterministic citation validation and the false-success fallback remain application-owned.

**MCP integration — `infrastructure/adapters/mcp_client.py`**

- `ProductionMCPClient(client=None, config=None)` implements the `MCPToolClient` protocol over FastMCP stdio (`Client` + `StdioTransport`).
- Discovery filters registered tools to `CANONICAL_TOOL_NAMES`; discovery alone never grants model access.
- `call_tool(name, arguments, *, auth_token)` normalizes the credential, strips `UNTRUSTED_ARGUMENT_FIELDS` from arguments, and forwards the JWT only as `_meta={"authorization": "Bearer <JWT>"}`. The raw token is never logged, returned or placed in state.
- Errors: `MCPConnectionError` (`MCP_UNAVAILABLE`), `MCPToolNotFoundError` (`NOT_FOUND`), `MCPProtocolError` (`MCP_PROTOCOL_ERROR`), `MCPClientError("UNAUTHORIZED")` for a missing/blank credential. All four are defined in `ports/mcp.py`; the adapter imports and re-exports the same classes.
- `application/specialist_executor.py` owns the application side: `SPECIALIST_TOOL_ALLOWLISTS` (triage = five ticket tools, billing = `issue_refund`, knowledge = empty), `FORBIDDEN_LLM_TOOL_ARGUMENTS`, argument validation against `CANONICAL_TOOL_DEFINITIONS`, `TaskResult` mapping, and `REFUND_APPROVAL_THRESHOLD = Decimal("100.00")` — amounts must be finite and positive, and anything above the threshold is blocked while AGT-3.1 does not exist.

**Authenticated ingress — `application/ingress.py`, `ports/identity.py`**

`AuthenticatedRequestService.handle(authorization=..., messages=...)` performs:

1. `extract_bearer_token` fails closed on a missing or malformed header (case-insensitive scheme, no embedded whitespace).
2. `IdentityResolver.resolve(token)` resolves authoritative identity; today the port is implemented only by tests.
3. `identity_context_from_auth_me(payload)` maps the documented `/auth/me` fields into `TrustedUserContext`, deliberately ignoring the Backend's extra `user_id`.
4. `create_internal_graph_input` builds trusted graph input.
5. `request_auth_token(token)` binds the credential for the duration of `graph.ainvoke`.
6. The context manager resets the ContextVar on success, exception and cancellation.

`RequestGraphInvoker` is a `runtime_checkable` protocol with a single `ainvoke` method, so the service is not coupled to the concrete graph. There is **no HTTP endpoint, no live `/auth/me` client, and no deployment entry point**; identity resolution remains unverified against the real Backend.

**Dependency-direction ownership after the cleanup**

| Contract | Location | Consumers |
|---|---|---|
| Canonical MCP tool schemas | `domain/tool_contract.py` | dispatcher, `ProductionMCPClient`, `mock_mcp` |
| MCP errors + protocol | `ports/mcp.py` | application, adapter (re-export) |
| Supervisor routing error | `ports/routing.py` | `application/supervisor.py`, router adapter |
| Identity resolution | `ports/identity.py` | `application/ingress.py`, future HTTP adapter |

`tests/unit/test_architecture_boundaries.py` parses the package with `ast` and fails if `application/` imports `infrastructure/`, if `domain/` imports anything above it, if `ports/` imports application/infrastructure/graph, or if any production module imports `mock_mcp`, `pytest` or `tests`. `mock_mcp` still physically lives under `infrastructure/adapters/` but no longer owns canonical schemas.

**Tests added for this milestone**

`test_production_composition.py`, `test_production_llm_e2e.py` (end-to-end graph tests over a scripted fake chat model), `test_langchain_request_analyzer.py`, `test_langchain_supervisor_router.py`, `test_langchain_execution_planner.py`, `test_langchain_specialist_generator.py`, `test_langchain_response_and_conversational.py`, `test_llm_factory.py`, `test_production_mcp_client.py`, `test_mock_mcp.py`, `test_mcp_error_boundary.py`, `test_specialist_mcp_integration.py`, `test_mcp_evidence_aggregation_e2e.py`, `test_tool_contract.py`, `test_request_ingress.py`, `test_architecture_boundaries.py`.

## C. Architecture and approved decisions

- Ports and Adapters; graph/application code depends on provider-independent interfaces.
- Backend owns authentication, identity, tenant/RBAC decisions, business data, audit logs, and business effects. The Agent must not query Backend tables directly.
- One PostgreSQL server hosts separate databases: Backend `support_ai_db`; Agent `orchestrator_db`. Agent persistence belongs in `orchestrator_db.orchestrator` only.
- Backend/MCP remains authoritative for business operations and permissions. RAG is a separate external service, not MCP; retrieval uses the shared `KnowledgeRetriever` boundary and `retrieve_kb(query, limit=5)` contract.
- The six MCP tools remain exactly `get_ticket_details`, `search_tickets`, `create_ticket`, `update_ticket_status`, `add_internal_note`, and `issue_refund`. The production FastMCP stdio adapter is implemented and consumes the production-owned contract in `domain/tool_contract.py`; the external **RAG** adapter is still absent.
- One shared Groq `BaseChatModel` powers six adapters through the production composition root. Authenticated ingress is an in-process lifecycle (`application/ingress.py` + `ports/identity.py`), not an HTTP endpoint; the request-scoped JWT exists only in the ContextVar read by `get_request_auth_token()`.
- `AgentState` remains strictly the 4-field conversation state: `messages`, `user_context`, `active_agent`, and `approval_status`. Private workflow state (`_WorkflowState`) encapsulates `analyzed_request`, `planning_result`, `dag_execution_state`, and `aggregated_outcome`.
- Conversational requests use a lightweight response route. Quick and Context use Analyzer → Supervisor → exactly one specialist. Deep executes planned specialist DAGs via `DagScheduler`, aggregates results via `AggregationService`, and synthesizes a customer-facing `AIMessage` via `ResponseSynthesisService` producing a terminal `DagExecutionState` and `AggregatedExecutionOutcome` in `WorkflowResult`.
- `DagScheduler` enforces deterministic task dispatch, dependency resolution, bounded concurrency via semaphore, individual task timeouts, workflow deadlines, and clean worker cancellation cleanup.
- Specialist task prompt framing strictly separates task objectives from untrusted dependency context (`--- BEGIN UNTRUSTED DEPENDENCY CONTEXT ---`) and bounds summary lengths.
- Response synthesis validates citations against authoritative evidence sets, rejecting fabricated markers with safe deterministic fallback, and preserves multi-task evidence provenance without leakage.
- One active execution per trusted conversation scope is enforced by the acceptance adapter using a transaction-scoped PostgreSQL advisory lock. `user_id`, `conversation_id`, and LangGraph `thread_id` remain distinct.
- Atomic request acceptance persists one inbound session message, one accepted execution, one scoped idempotency record, and dispatch eligibility transactionally. Request IDs are supplied by the caller; the Agent does not invent them.
- The memory architecture has three conceptual tiers: Company Memory through external RAG; Account Memory scoped by `(org_id, user_id)`; Session Memory scoped by conversation/thread. Persistent memory retrieval/storage and Context Assembly are not implemented. The acceptance `session_messages` table is only an inbound-turn persistence foundation, not a complete memory system.
- Approved Context Assembly design distinguishes sanitized Analyzer context loaded before classification from Specialist context selected after routing. The latter is not a wholesale copy of Analyzer input. Quick defaults to the current request plus relevant eligible Company Memory; Context can use relevant Session Memory, eligible confirmed Account preferences, and relevant Company Memory. Conversational and the current Deep route do no post-analysis memory retrieval. Triage and Billing can receive supplied Company Memory passages but cannot invoke RAG independently; Knowledge uses the shared retrieval boundary.
- Initial Account Memory is restricted to explicit, non-sensitive, user-confirmed preferences. Inferred profiles, support-history patterns, Backend-owned facts, and authorization data are excluded.
- Inbound request idempotency uses a caller-supplied stable request ID scoped by trusted organization/user/conversation and a versioned canonical payload fingerprint (currently implementation version 1). Same-key/same-payload returns the original execution; same-key/different-payload conflicts without changing the original record. This does not establish exactly-once behavior for external services; operation-level idempotency/reconciliation remains future work.
- Checkpoints are separate from session-message and memory persistence. No LangGraph PostgreSQL checkpointer dependency or implementation is present.
- Refunds over `$100.00` require the shared explicit Org_Admin approval workflow. Backend owns approval enforcement/token creation and consumption; AGT-3.1 owns interrupt/checkpoint/approval/resume. Never substitute a local approval system.
- The embedding dimension mismatch remains unresolved: shared `docs/CONTRACTS.md` specifies `VECTOR(384)` with `all-MiniLM-L6-v2`, while the integration companion specifies `text-embedding-3-small` at 1536 dimensions. Neither contract was changed.

### Current vs future

Implemented: four-mode request analysis/routing, Deep planner and validation, DAG execution engine with `DagScheduler` and `SpecialistTaskDispatcher`, LangGraph DAG executor node, aggregation service (`AggregationService`), customer-facing response synthesis (`ResponseSynthesisService`) with citation validation, projection into `WorkflowResult`, specialist context bounds, provider-independent RAG retrieval boundary, atomic PostgreSQL request acceptance, Alembic migration, environment configuration, the production Groq composition root with six structured-output adapters, the production FastMCP MCP client with request-scoped JWT forwarding, the framework-independent authenticated ingress service, architecture-boundary tests, and 881 unit tests (deterministic fakes only).

Designed but not implemented: HTTP API/SSE transport, API/worker split and durable job dispatch, a live Backend `/auth/me` HTTP client, the external RAG adapter, LangGraph checkpointing, SSE status/event persistence, full Context Assembly, Session summaries/compaction/retrieval, Account Preference persistence, and the full memory lifecycle.

## D. Database architecture and current state

### Ownership and connection

- PostgreSQL server: existing Backend server; user-verified mapping is host `localhost:5433` to container port `5432` (`support_ai_postgres`, PostgreSQL 16).
- Backend database: `support_ai_db`; Backend owns it. The Orchestrator must never connect to it.
- Agent database: `orchestrator_db`; owner/runtime/migration role: `orchestrator_user`.
- Agent schema: `orchestrator`, owned by `orchestrator_user`.
- Native PostgreSQL on the host may use port `5432`; Docker-published host access for the shared server is `localhost:5433`. Backend containers use their Compose service hostname on container port `5432`.
- Runtime, migration, and integration URLs are separate variables in the ignored root `.env`. Their passwords are not part of this document.

### Applied migration and objects

Alembic revision `20261126_01` is applied. The Alembic version table is `orchestrator.alembic_version` and stores revision `20261126_01`.

- `orchestrator.session_messages`: `message_id` UUID primary key; global identity `message_order`; `org_id`, `user_id`, `conversation_id`, `content`, and `created_at`. Named constraints: `pk_session_messages`, `uq_session_messages_message_order`, `uq_session_messages_scope_identity`.
- `orchestrator.executions`: `execution_id` UUID primary key; trusted scope columns; `status`; `dispatch_eligible`; `created_at`. Named constraints: `pk_executions`, `uq_executions_scope_identity`, `ck_executions_lifecycle_state`. Approved states are `accepted`, `running`, `waiting_for_approval`, `completed`, `failed`, `cancellation_requested`, and `cancelled`.
- `orchestrator.idempotency_records`: scope plus caller `request_id`, execution/message references, fingerprint version and SHA-256 fingerprint, timestamp. Named constraints: scoped primary key `pk_idempotency_records`, `ck_idempotency_fingerprint_version`, `ck_idempotency_fingerprint_length`, and scope-matching foreign keys `fk_idempotency_execution_scope` and `fk_idempotency_message_scope` (`ON DELETE RESTRICT`).

Primary-key and unique constraints have PostgreSQL backing indexes. The migration defines no standalone indexes. The initial migration creates no Backend objects and no tables in `public`; the Orchestrator role's public-schema permissions were not changed by closeout. The integration suite left zero executions in its generated `acceptance-%` test namespace after completion.

The migration failure root cause was an autobegun transaction from preflight `SELECT`s being passed to Alembic. Closing the connection rolled back migration DDL. `validate_migration_connection()` now rolls back the read-only preflight transaction before Alembic configures its migration transaction. A unit test covers this boundary; integration setup asserts the applied revision so a successful-but-empty migration cannot silently pass the suite.

### Migration and test commands

```bash
uv run alembic history
uv run alembic current
uv run alembic upgrade head
uv run pytest tests/integration/test_postgres_acceptance_integration.py -v
```

Online Alembic validates the database name and `orchestrator` schema before migration. `offline` SQL generation is disabled. Always verify the recorded revision after an upgrade. Do not use `downgrade` for routine recovery.

The integration tests require the migration first and write/delete only generated acceptance records. They are skipped when `TEST_DATABASE_URL` is missing. In this local environment `.env` contains the test URL, so `uv run pytest` runs live PostgreSQL integration tests as part of the full suite.

`support_ai_db` was not connected to or queried during closeout. The migration URL validator rejects that database, and the migration DDL is schema-qualified to `orchestrator`.

## E. Local development setup

Python requirement is `>=3.12,<3.13`. uv manages the environment and lockfile.

```bash
uv sync
source .venv/bin/activate
```

If the ignored root `.env` is absent, create it without overwriting an existing file:

```bash
cp -n .env.example .env
chmod 600 .env
```

Set local `DATABASE_URL` and `AGENT_MIGRATION_DATABASE_URL`. To opt into PostgreSQL tests, also set `TEST_DATABASE_URL` using `.env.test.example`. Use the existing local server at `localhost:5433`, database `orchestrator_db`, and URL-encode any special characters in the password. Never copy a real URL to an example or tracked file. Exported shell variables override `.env`.

Commands:

```bash
uv run pytest tests/unit
uv run pytest tests/integration/test_postgres_acceptance_integration.py -v
uv run pytest
uv run ruff check src tests migrations
uv run ruff format --check src tests migrations
uv run alembic current
uv run alembic history
uv run alembic upgrade head
```

Run the PostgreSQL suite serially; do not add parallel execution against the shared test database. Do not run Backend containers, migrations, or seeds as part of routine Agent work. There is currently no application startup command because the API and worker entry points do not exist.

## F. Prioritized outstanding work

1. **Live verification (nothing else proves the wiring):** run the production graph against live Groq for all six adapters, verify the authenticated ingress against a live Backend `/auth/me`, then run one combined LLM + MCP + Backend request. Every one of these paths is fakes-only today.
2. **AGT-2.1 (remaining half):** implement the external **RAG** adapter behind `KnowledgeRetriever`; confirm MCP transport/error behavior with the MCP owner and RAG authentication/context propagation with the RAG owner. Keep RAG external and preserve the `retrieve_kb` boundary.
3. **Persistence/recovery foundation:** Design and implement durable job claims/leases and PostgreSQL LangGraph checkpointing, including sensitive-data, retention/deletion, access, and recovery policies. Verify checkpointer API before adding a dependency or configuration.
4. **AGT-3.1:** Implement LangGraph interrupt/approval/rejection/resume for protected refunds only after the persistence foundation and Backend approval flow are ready.
5. **AGT-3.2 (Complete 2026-12-07):** Graceful RBAC refusal handling, downstream error sanitization, Deep-mode synthesis/prompt hardening, and Contract §8 negative authorization test suite implemented and verified offline (`1,003 passed, 1 deselected`). Live `retrieve_kb` (AGT-2.1) and live refund execution remain unverified.
6. **AGT-4.1:** Build adversarial tests across the approved personas, tenant boundaries, untrusted content, tool access, and approval rules.
7. **AGT-4.2:** Implement the approved interactive demo UI with authenticated identity flow and safe approval controls.
8. **ORCH-P1 through ORCH-P4:** complete and merged (`30deca9`). The remaining uncommitted work is the production LLM/MCP/ingress integration described in section B.1; review and commit it.
9. **Three-tier memory (deferred):** Implement Session/Account Memory and Context Assembly only after lifecycle/privacy/storage decisions are approved. Initial Account Memory scope is explicit, non-sensitive, user-confirmed preferences only.

External approvals still needed include RAG authentication/context propagation; MCP transport/error behavior and final allowlists; Backend/API inbound idempotency identity contract; Product retention/cancellation policies; and checkpoint/recovery policies. Preserve all owner boundaries described in `docs/CONTRACTS.md`.

## G. Known issues and risks

- No API, worker, queue/job claim loop, SSE endpoints, or runnable service entry point exists.
- No LangGraph checkpointer or durable job recovery exists; AGT-3.1 cannot rely on persistence yet.
- MCP and external RAG adapters are absent; Backend/RAG integrations remain design boundaries only.
- Current session message ordering is a global identity, not a per-conversation chronological sequence. Full Session Memory is not implemented.
- The role's effective `public` schema privileges were not changed in this workstream; do not assume they are absent. Keep all Agent DDL explicitly in `orchestrator` and coordinate any privilege changes with the database owner.
- The shared-contract 384-dimensional embedding and integration-contract 1536-dimensional embedding conflict remains unresolved; ask the RAG/integration owner before changing either.
- Retention, deletion, checkpoint content, and memory lifecycle policies are not implemented.
- The root `.env` is local and ignored, mode `600`; do not expose or transfer it. The example files contain placeholders.
- Closeout did not access `support_ai_db`; Backend data was not inspected or changed.

### G.1 Cross-repository contract discrepancies (unresolved — do not silently "fix")

`docs/CONTRACTS.md` is authoritative and must not be edited. These differences were established by comparing the shared contract, the production-owned schemas in `domain/tool_contract.py`, and the served MCP implementation. `tests/unit/test_tool_contract.py` pins the current implementation so an accidental change fails CI.

| Discrepancy | Shared contract | Actual implementation | Decision owner |
|---|---|---|---|
| `/auth/me` identity field | §2.C documents `id` only | Backend returns `id` **and** `user_id`; `TrustedUserContext` is `extra="forbid"` | Backend owner (Tarun Saini). Orchestrator ignores `user_id`; do not add it to the contract unilaterally. |
| `search_tickets.query` optionality | Listed without `?` (required) | MCP schema `required: []`; `query` optional, so an empty call means "list tenant-visible tickets" | MCP owner: tighten the schema or amend §6. |
| `create_ticket` required fields | `title`, `description`, `category` required | MCP schema `required: []`; all three optional with defaults (`title=None`, `description=""`, `category="general"`) | MCP owner. |
| Undocumented extra arguments | Absent from §6 | `search_tickets`: `priority`, `category`, `offset`; `create_ticket`: `subject`, `channel`, `product_name`, `invoice_id`; `update_ticket_status`: `reason` | Team: promote into the contract or document as server-only. The Orchestrator mirrors the server and does not invent or remove them. |
| Deprecated field | n/a | `create_ticket.invoice_id` is self-labelled "Deprecated compatibility field" | MCP owner. Must not be promoted into the shared contract. |
| Type/constraint gaps | Not stated in §6 text | `amount` is `string\|number`; `ticket_id` is `string\|integer` on three tools; `idempotency_key` `minLength: 8`; `reason` `minLength: 3`; `note` `maxLength: 10000`; `description` `minLength: 5` | Team documentation decision. |
| Schema defect | n/a | `create_ticket.description` defaults to `""` while declaring `minLength: 5`, so an omitted description yields a contract-required-but-empty value | MCP owner. |
| Embedding dimensions | `CONTRACTS.md`: `VECTOR(384)` with `all-MiniLM-L6-v2` | `INTEGRATION_CONTRACT.md`: `text-embedding-3-small`, 1536 dimensions | RAG + integration owner. Pre-existing; neither document was changed. |

## H. Instructions for the next coding agent

Read in this order: `AGENTS.md`, `docs/CONTRACTS.md`, `IMPLEMENTATION_PLAN.md`, `INTEGRATION_CONTRACT.md`, `docs/ORCHESTRATION_DESIGN.md`, `DELIVERABLE_MAPPING.md`, `PROGRESS.md`, then the source/test files for the task. `docs/CONTRACTS.md` is the locked shared authority; do not modify it. Preserve official AGT task names/order and label ORCH work as proposed.

Keep `AgentState` at four fields. Never query Backend business tables or RAG tables directly. Do not treat Pydantic validation or memory as authentication/authorization. Never put credentials in prompts, state, checkpoints, logs, examples, or handoff documents. Do not fabricate tools/endpoints or refund approvals. Use `orchestrator_db.orchestrator` only for Agent persistence. Inspect working-tree changes before editing and preserve user changes. Use focused tests, the full suite when appropriate, and Ruff. The user controls every Git mutation.

The production wiring lives in `graph/production.py`: read it before changing any adapter signature, because one chat-model instance is shared by six components. Application code must keep importing contracts from `domain/` and `ports/`, never from `infrastructure/adapters/` or `mock_mcp`; `tests/unit/test_architecture_boundaries.py` fails otherwise. The authenticated ingress is in-process only — adding an HTTP endpoint is new scope and must not be inferred from the empty `api/` package.

Before extending persistence, inspect the current acceptance entities and adapter. Keep request idempotency, operation idempotency, execution state, checkpoints, and memory as distinct concerns. Do not claim PostgreSQL semantics from fake tests; use the real PostgreSQL integration tests when required.

## I. Earlier closeout snapshot (2026-11-30) — historical

- Branch: `main`.
- Latest commit at closeout start: `65431af` (`Merge pull request #5 from Shashank-Prismberry/feature/orch-p2-deep-planner`). No Git mutations were performed.
- Alembic revision: `20261126_01`.
- Tests: focused PostgreSQL integration **18 passed**; full suite **349 passed**, no skips/failures in that run.
- Ruff: check and format passed for `src`, `tests`, `migrations`.
- Lockfile: `uv lock --check` passed.
- Root `.env`: present, Git-ignored, mode `600`; contents intentionally not included.
- Working tree: `main` is still at `65431af` (`Merge pull request #5 from Shashank-Prismberry/feature/orch-p2-deep-planner`); no Git mutations were performed. All changes below remain uncommitted.
- Modified tracked files: `.github/copilot-instructions.md`, `.gitignore`, `COPILOT_MASTER_PROMPT.md`, `DELIVERABLE_MAPPING.md`, `IMPLEMENTATION_PLAN.md`, `INTEGRATION_CONTRACT.md`, `PROGRESS.md`, `README.md`, `docs/README.md`, `pyproject.toml`, `tests/conftest.py`, `uv.lock`.
- Untracked Agent/project files: `.env.example`, `.env.test.example`, `alembic.ini`, `docs/PROJECT_HANDOFF.md`, `migrations/` (including the initial revision), acceptance/config/database source files under `src/support_agent_orchestrator/`, `tests/integration/test_postgres_acceptance_integration.py`, and the PostgreSQL configuration/acceptance unit tests under `tests/unit/`.
- The pre-existing untracked `support_ai-backend/` working tree was preserved and not changed. The pre-existing modified files and untracked Orchestrator foundation observed at closeout start were preserved; the items listed above are the final status snapshot.
- A temporary preflight helper from earlier work exists outside the repository at `/tmp/orchestrator_db_preflight.py`; it is not required for project operation. A temporary uv cache directory may also exist under `/tmp/support-agent-uv-cache`.

## J. Current snapshot (2026-12-02)

- Branch `main` at `30deca9` (`Merge pull request #8 ... feature/ORCH-P4-aggregation-reliability`). ORCH-P4 is merged; the earlier "uncommitted" notes in sections B and I are historical.
- Alembic revision: `20261126_01` (`migrations/versions/20261126_01_atomic_request_acceptance.py`), unchanged by this work.
- Tests executed: `tests/unit` → **881 passed, 1 deselected** (`test_real_stdio_smoke_against_mcp_server`, which needs a live MCP stdio server); `pytest tests --collect-only` → **900 collected**.
- Quality gates executed: `ruff check src tests migrations` clean; `ruff format --check` → 104 files already formatted; `python -m compileall -q src tests` → exit 0.
- PostgreSQL integration suite: **not run** in this pass because it needs the live local database. Last recorded run: 18 passed.
- Working tree: uncommitted production-integration work (new `domain/tool_contract.py`, `ports/mcp.py`, `ports/identity.py`, `application/ingress.py`, `graph/production.py`, the `infrastructure/adapters/` package, and 16 new test modules; modified `specialist_executor.py`, `specialists.py`, `supervisor.py`, `settings.py`, `workflow.py`, `ports/execution.py`, `ports/routing.py`, `pyproject.toml`, `uv.lock`, `.env.example`, plus the affected tests), together with this documentation pass. Inspect `git status` before editing; no Git mutations were performed.
- Not verified anywhere: live Groq, live Backend `/auth/me`, live MCP server, live combined execution.


---

## Memory Architecture & Session-Memory Implementation (MEM-1 through MEM-3)

### Implemented Milestones
- **MEM-1 (Session Memory Foundation):**
  - Provisioned `orchestrator_db.orchestrator` (owner `orchestrator_user`) inside the existing `support_ai_postgres` container (separate from Backend's `support_ai_db`).
  - Applied Alembic migrations `20261126_01` and `20261203_02_session_memory` (`role`, `execution_id`, `ck_session_messages_role`, `fk_session_messages_execution_scope`, `uq_session_messages_one_ai_per_execution`, `ix_session_messages_scope_order`).
  - Implemented `SessionMemoryRepository` (`ports/memory.py`), `PostgresSessionMemoryRepository` (`infrastructure/memory.py`), `SessionOrchestrationService` (`application/session_orchestration.py`), `AuthenticatedRequestService.handle_session_turn()` (`application/ingress.py`), and `build_production_request_service()` (`graph/production.py`).
- **MEM-2A (Metadata & Historical Retrieval):**
  - Added immutable `PersistedSessionMessage` (`domain/memory.py`), `load_messages_with_metadata()`, and `search_conversation_messages()` (parameterized `ILIKE` with `\` wildcard escaping, `before_message_order` boundary, `(org_id, user_id, conversation_id)` scoping).
- **MEM-2B / 2B.1 (Mode-Neutral Context Assembly):**
  - Implemented `ContextAssemblyService` and `extract_search_terms()` (`application/context_assembly.py`) with bounds: 6 recent, 3 historical, 9 max selected, 8,000-char budget (no truncation), 10 max search terms.
  - Mode-neutral: Request Analyzer (`Quick`/`Context`/`Deep`) remains inside the graph.
- **MEM-2C (Production Wiring):**
  - `ContextAssemblyService` is injected into `SessionOrchestrationService` in `graph/production.py` (reusing the single `PostgresSessionMemoryRepository`).
  - `AgentState` remains strictly 4 fields (`messages`, `user_context`, `active_agent`, `approval_status`).
  - Session memory is distinct from **Account Memory (MEM-3)** and **LangGraph PostgreSQL checkpointing (not implemented)**.
- **MEM-3 (Account-Level Long-Term Memory) — Complete (audit: PASS WITH MINOR GAPS):**
  - **MEM-3A (Domain & Repository Contract):** `domain/account_memory.py` (`TrustedAccountScope`, `AccountPreference` with `confirmed_by_user: Literal[True]`, `response_tone` & `preferred_language` only) and `ports/account_memory.py` (`AccountMemoryRepository`).
  - **MEM-3B (PostgreSQL Repository & Migration):** `migrations/versions/20261207_03_account_preferences.py` (`orchestrator.account_preferences`, scoped uniqueness on `(org_id, user_id, preference_key)`, `ck_account_preferences_confirmed`) and `infrastructure/account_memory.py` (`PostgresAccountMemoryRepository`).
  - **MEM-3C (Account Memory Application Service):** `application/account_memory.py` (`AccountMemoryService` with explicit `save_confirmed_preference()`, no LLM/graph dependency).
  - **MEM-3D (Context & Graph Integration):** `ContextAssemblyService.assemble_full_context()` (max 10 preferences, 1,500-char budget, fail-open in isolated boundary), `InternalGraphInput` & private `_WorkflowState`, `format_account_preferences_context()` untrusted presentation-only block passed only to conversational, specialist response, and Deep synthesis paths; duplicate replay skips context assembly and account-memory retrieval; no autonomous persistence.

### Latest Verification Snapshot (2026-12-11, Shared Team Contract v4.1 Migration)
- **Production migration scope:** Streamable HTTP `/mcp` MCP transport (`StreamableHttpTransport`, `X-User-Context`, `X-Internal-Service-Key`, `Idempotency-Key` headers + `_meta` parity, STDIO explicit dev fallback), zero-JWT `TrustedUserContext.from_v41_job_context()`, 8 canonical MCP tools (`get_internal_notes`, `add_ticket_message` added; triage allowlist updated), deterministic `{job_id}:{operation_id}` idempotency, `redis.asyncio` Streams worker (`stream:chat_jobs`, `orchestrator_workers`, `XAUTOCLAIM` >60s, Lua-fenced `job:lock:{job_id}` leases, `stream:chat_jobs:dlq`, atomic `MULTI/EXEC` event publication + `XACK`), `EscalationHandoffService` & copilot checkpoint/channel isolation, and `HttpKnowledgeRetriever` (`POST /v1/kb/retrieve`).
- **v4.1 HITL Integration & MCP Contract Alignment (2026-12-11):**
  - **Backend HMAC callback authentication (`application/internal_auth.py`):** `InternalServiceVerifier` authenticates `agentic-backend` via `X-Service-Id`, `X-Timestamp` (±60s window), and `X-Service-Signature` (`HMAC_SHA256(INTERNAL_SERVICE_KEY, "{service_id}:{timestamp}:{method.upper()}:{path}:{sha256(raw_body)}")`) using `hmac.compare_digest` and fail-closed Redis replay protection (`internal:sig:{service_id}:{sig}`, `SET ... NX EX 120`, returning `503` if Redis is unavailable).
  - **HTTP webhook & Redis Stream consumer:** `POST /internal/hitl/decision` (`api/app.py`) and `HitlDecisionStreamProcessor` (`stream:hitl_decisions`, group `orchestrator_hitl_workers`, DLQ `stream:hitl_decisions:dlq`, `XAUTOCLAIM` PEL recovery) both delegate to `HitlDecisionCoordinator` (`application/hitl_decisions.py`).
  - **Shared deduplication & crash recovery:** `HitlDecisionCoordinator` coordinates via Redis `hitl:decision:lock:{decision_id}` (`SET NX EX 120` with Lua heartbeat renewal and owner-checked Lua release) and `hitl:decision:done:{decision_id}` / `hitl:exec:done:{org_id}:{execution_id}` (written only after `resume_hitl_decision()` succeeds), validates `job_id`/`execution_id`/`thread_id`/`mode`/`org_id`/`invoice_id`/`amount` (`Decimal`) against `hitl:job_ctx:{job_id}` and persisted execution scope, and guarantees at-most-once effective graph resumption across HTTP and Redis dual delivery. Post-claim transient errors (`ConnectionError`, `TimeoutError`, `OSError`) revert `executions.status` to `waiting_for_approval`; expired `running` leases are atomically reclaimed via `reclaim_expired_execution_for_approval()`; active `running` leases raise `HitlDecisionInProgressError` (PEL retry); and crashes after `complete_turn()` recover the persisted AI reply into `done` + `job:result:{job_id}` without re-running the graph. Chat and HITL Redis consumers receive distinct process-unique `build_process_consumer_id()` identities.
  - **`hitl_required` `mode` & `update_ticket_status`:** `hitl_required` emits `"mode"` (`customer` | `copilot`), and `update_ticket_status` (`domain/tool_contract.py`, `mock_mcp.py`) uses `resolution` matching `mcp-server`.
  - **Remaining external blockers:** Backend Redis replay guard fail-open (`internal.py:108-109`), Backend dev default secrets in production (`config.py:29,39`), and deferred RAG service (`/v1/kb/retrieve`).
- **Offline verification & external blockers:** Unit tests (`test_v41_migration.py` + updated existing suites), Ruff lint/format checks, and `compileall` executed after final edits (see `PROGRESS.md`). External blockers remain: `mcp-server/config.py` defaults `INTERNAL_SERVICE_KEY=""` + `ALLOW_META_CONTEXT=true` (`mcp-server/.venv` also missing `psycopg`), `support_ai-backend` missing `/api/v1/internal/invoices/{id}/refund`, and `Rag-pipeline-customer-support` missing `/v1/kb/retrieve`.

### Latest Verification Snapshot (2026-12-07, AGT-3.2 Graceful RBAC Refusal Handling)
- **Offline unit suite:** `1,003 passed, 1 deselected` (`tests/unit -k "not test_real_stdio_smoke_against_mcp_server"`; includes `test_rbac_refusal.py`: `14 passed`, `test_api_app.py`: `7 passed`, `test_backend_http_adapters.py`: `3 passed`, `test_hitl_refund_gate.py`: `4 passed`)
- **Ruff lint (`ruff check src tests migrations`):** Passed.
- **`compileall` (`python -m compileall -q src tests migrations`):** Passed.
- **PostgreSQL & live integration (not re-run during AGT-3.2 Task 3; last verified 2026-12-07):** `32 passed` against isolated `orchestrator_test_db` (revision `20261207_04`), and earlier controlled live verification status remains `LIVE INTEGRATION VERIFIED — REFUND EXECUTION NOT TESTED` (`docs/AGT_3_1_LIVE_INTEGRATION_RESULTS.md`).
- **AGT-3.2 implementation & known limitations:** Downstream error sanitization (`specialist_executor.py`), centralized safe refusal mapping (`specialists.py` `format_safe_error_message()`), Deep-mode fallback/synthesis and prompt hardening (`response_synthesis.py`, `prompts.py`), and Contract §8 negative authorization tests (`test_rbac_refusal.py`, `test_api_app.py`) are complete. Limitations: `retrieve_kb` remains unimplemented under AGT-2.1 (Scenario 2 tested at aggregation/fallback boundary only), live Backend seed currently grants `Bob` `refund.issue` (tests use a permission-explicit fixture without `refund.issue`), and no disposable `support_ai_test_db` exists for live refund verification.

### MEM-3 Non-Blocking Follow-Ups (from Closure Audit)
1. Optional hardening: project only public `AgentState` keys before passing state to `Supervisor.aroute()` in `_async_supervisor`.
2. Optional test coverage: add an explicit `SpecialistTaskDispatcher` / MCP tool-call spy assertion proving account preferences never enter tool arguments.
3. Optional test coverage: add a context-assembly test for corrupted or invalid preference data returned by the repository.
4. Deferred integration: user-facing preference confirmation UI/API.
5. Deferred integration: Backend-owned organization-offboarding purge contract and integration.

---

## Incoming Session Reading Order

Before modifying any code, inspect the documentation in this exact order (authoritative contracts first, then handoff/plans, then subordinate design):
1. `AGENTS.md` — coding-agent rules, security invariants, Git restrictions.
2. `docs/CONTRACTS.md` — authoritative shared contract across all 4 repositories.
3. `docs/PROJECT_HANDOFF.md` — this complete knowledge-transfer snapshot.
4. `IMPLEMENTATION_PLAN.md` — milestone roadmap.
5. `PROGRESS.md` — chronological progress and verification snapshots.
6. `DELIVERABLE_MAPPING.md` — deliverable-to-file mapping.
7. `INTEGRATION_CONTRACT.md` — subordinate integration guidance.
8. `docs/ORCHESTRATION_DESIGN.md` — approved orchestration design.

## Working Rules for the Incoming Session
- Inspect actual source code and tests before implementing; never rely on docs alone.
- Work in small, reviewable tasks; avoid unrelated refactoring.
- Preserve all staged, unstaged, and untracked work; never discard existing changes.
- Do not perform Git operations unless explicitly authorized by the user.
- Do not invent file paths, APIs, schemas, or configuration.
- Do not weaken authentication, tenant isolation, or tool allowlists; never expose secrets or JWTs.
- Do not make live API calls without authorization; clearly distinguish mocked tests from live integration tests.
- Follow the authoritative documentation hierarchy; do not silently amend `docs/CONTRACTS.md`.

## Mandatory Comprehension Verification (Complete Before Implementing Anything)

Before writing any code, produce a structured comprehension report answering these 27 questions, citing exact file paths/symbols and distinguishing documented facts from unknowns:

### Architecture
1. What are the four repositories and their responsibilities?
2. Which repository is authoritative for identity and tenant scope?
3. Why must MCP delegate business operations to Backend?
4. Why must Orchestrator not query Backend or RAG databases directly?

### Workflow
5. Explain the Quick, Context, and Deep workflow differences.
6. What is the role of the Request Analyzer?
7. What is the role of the Supervisor?
8. How does Deep DAG execution work?
9. Why do specialists not call one another?

### Security
10. How is JWT validated and propagated?
11. Why must JWT never enter `AgentState` or checkpoints?
12. How are organization, role, and permissions resolved?
13. How are cross-tenant requests prevented?

### Persistence and Memory
14. Explain request acceptance and idempotency.
15. Distinguish session history, account memory, and LangGraph checkpointing.
16. Explain how `ContextAssemblyService` works.
17. Why is context assembly mode-neutral?
18. How does duplicate replay avoid unnecessary graph execution?
19. What happens when context assembly or graph execution fails?

### Current Implementation
20. What has MEM-1 through MEM-2C delivered?
21. What has been verified against PostgreSQL?
22. What is still missing from production integration?
23. What are the two remaining MEM-2C test follow-ups?

### Future Roadmap
24. What remains for AGT-3.1, AGT-3.2, AGT-4.1, and AGT-4.2?
25. What remains for RAG M6 and M7?
26. What should be designed before implementing MEM-3?
27. Why should embeddings not be introduced automatically?
