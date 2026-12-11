# Project Progress — Support Agent Orchestrator

**Last updated:** 2026-12-02
**Overall status:** AGT-1.1 and AGT-1.2 complete; AGT-2.1 partially implemented (MCP tool wiring done, RAG retrieval not implemented)
**Current official deliverable:** AGT-2.1 — RAG & MCP Tool Wiring
**Architecture direction:** Conversational/Quick/Context/Deep workflow orchestration approved as a proposed project direction. ORCH-P1 through ORCH-P4 are implemented, verified and merged (`30deca9`). Production LLM, MCP and authenticated-ingress integration is implemented and verified against deterministic fakes; it is present in the working tree and not yet committed.

## Decisions established

- Independent Agent Orchestrator service.
- Frontend → Backend → Agent; Backend proxies SSE.
- Separate API and worker processes/containers.
- PostgreSQL-backed job dispatch initially; no Redis initially.
- One PostgreSQL server with separate databases: Backend owns `support_ai_db`; Agent owns `orchestrator_db.orchestrator`.
- A PostgreSQL administrator provisions `orchestrator_db.orchestrator`; Agent manages its schema migrations/checkpointer there.
- The Agent persistence foundation uses SQLAlchemy async with `asyncpg`, a separate Agent-owned Alembic history, explicit `orchestrator` targeting, and online migration target checks. Runtime and migration URLs are separate settings. The initial migration `20261126_01` is applied and verified in the local `orchestrator_db.orchestrator` database. Database/schema provisioning remains administrator-owned; local credentials remain only in the ignored root `.env`.
- Business data only through authenticated Backend APIs and agreed MCP tools.
- Hexagonal Architecture and replaceable ports/adapters.
- Central LangGraph workflow with Triage, Knowledge and Billing specialists.
- Specialists do not invoke one another; central workflow owns multi-specialist execution.
- Request Analyzer classifies Conversational/Quick/Context/Deep.
- Conversational messages use a lightweight response path with no Supervisor or specialist invocation.
- Quick/Context use Supervisor → exactly one specialist.
- Specialist generation includes bounded, sanitized Human/AI session history and excludes System/Tool messages.
- Deep uses Planner → validated plan → central DAG execution engine (`DagScheduler`) → Result Aggregator (`AggregationService` / `ResponseSynthesisService`). Task execution, scheduling, aggregation, and customer response generation are completed across ORCH-P3 and ORCH-P4.
- Capability layer is independent of MCP transport; only six contract-defined MCP tools and `retrieve_kb` are currently in scope.
- Backend/MCP authorization and tenant isolation remain authoritative.
- Refund approval requirements remain intact; AGT-3.1 owns HITL interrupt/checkpoint/approval/resume.
- SSE event replay/reconnection; disconnect does not cancel workflow.
- One active execution per conversation; one persistent LangGraph thread per conversation initially.
- Keep `user_id`, `conversation_id`, `thread_id` distinct.
- Three-tier memory architecture: Company memory through organization-scoped external RAG; Account memory scoped by `(org_id, user_id)` and deferred; Session memory scoped by conversation/thread. Context Assembly combines relevant sources without owning their storage.
- The provider-independent KnowledgeRetriever port and typed result contract are implemented. RAG remains a separate external service, not MCP; no external RAG adapter or authentication/endpoint behavior is implemented.
- Memory is not an identity, authorization, tenant-scope or permission source.
- Conversation state, workflow execution state, PostgreSQL checkpoints and long-term account memory remain conceptually separate.
- PostgreSQL checkpointing and durable job recovery are foundational requirements before AGT-3.1 relies on HITL interruption/resumption; this does not expand AGT-2.1 into persistence or full memory work.
- ORCH-P1 through ORCH-P4 remain proposed, separately tracked workstreams and are not mandatory prerequisites for AGT-3.1.
- Groq first, NVIDIA NIM second, Mistral later if API access permits; one model initially.
- Full memory implementation deferred until official tasks complete.
- Docker from the beginning.
- Python 3.12, uv, Ruff, pytest, Pydantic Settings.
- User controls commits and pushes.

## Workspace actions and completed work

- Local project folder created and opened in Codex local environment.
- Root `AGENTS.md` created.
- AGT-1.1 implemented and verified: typed graph state, trusted user context, provider-independent Supervisor router, terminal routing graph and unit tests.
- AGT-1.1 security remediation: immutable trusted context, internal graph-input boundary, metadata-free routing input and credential sanitization.
- AGT-1.1 final security fixes: controlled graph-input construction, server-owned message identifiers and provider-error exception isolation.
- AGT-1.2 implemented and verified: async injected specialist nodes, role-only prompts, sanitized generation requests, safe failures and Supervisor-to-specialist-to-END integration.
- AGT-1.2 review hardening: JSON-delimited role metadata, explicit specialist state validation and strict specialist mapping validation.
- AGT-1.2 invocation contract: legacy graphs retain sync invocation; specialist-enabled graphs reject sync calls with a clear async-only error; async invocation remains available.
- ORCH-P1 implementation branch: `feature/orch-p1-request-analyzer`. The separate local branch `feature/AGT-2.1-rag-mcp-tool-wiring` contains the AGT-2.1 capability-dispatch foundation.
- Proposed ORCH-P1 — Request Analyzer completed separately from the official AGT deliverables:
  - P1.1 — Added the strict `RequestAnalysis` domain contract.
  - P1.2 — Added the provider-independent analyzer input and asynchronous port.
  - P1.3 — Added the application analyzer boundary with message sanitization and bounded conversation context.
  - P1.4 — Integrated analysis into LangGraph with private workflow state, Quick/Context routing, terminal Deep handling, and safe analyzer failure propagation.
  - Security corrections — Added common credential-assignment redaction, Human/AI-only prior-context filtering, and a bounded routing-message role length.
  - Verification — Full test suite: 153 passed; focused tests for the latest corrections: 84 passed; Ruff passed.
- Proposed ORCH-P2 — Deep Planner completed separately from the official AGT deliverables:
  - P2.1 — Added strict, immutable planning domain contracts.
  - P2.2 — Added provider-independent planning input and asynchronous Planner port.
  - P2.3 — Enabled reuse of the exact sanitized, bounded analyzer input.
  - P2.4 — Added deterministic task ID, dependency, cycle and depth validation.
  - P2.5 — Added the application PlanningService with safe disposition and failure handling.
  - P2.6 — Integrated planning into the graph and standardized public outcomes through `WorkflowResult`.
  - Scope — Deep requests return a validated plan, clarification outcome or safe unsupported outcome. Tasks are not executed; no scheduler, MCP/RAG adapter or external integration was added.
  - Verification — Complete test suite: 261 passed; Ruff lint and formatting checks on the changed Python files passed.
- Proposed ORCH-P3 — DAG Execution Engine completed separately from the official AGT deliverables (Commit `3875876` on branch `feature/ORCH-P3-dag-execution`, merged to `main`):
  - P3.1 — Added execution domain contracts (`domain/execution.py`): strict immutable models (`TaskResult`, `DagExecutionState`, `EvidenceRef`), validated state transitions via `ALLOWED_TRANSITIONS`, safe error codes, and blocker tracking.
  - P3.2 — Added specialist task execution contracts and dispatcher (`ports/execution.py`, `application/specialist_executor.py`): provider-independent port, bounded dependency summaries, untrusted dependency prompt boundaries, output truncation, provider failure mapping, and cancellation propagation.
  - P3.3 — Added deterministic DAG scheduler (`application/scheduler.py`): dependency resolution, bounded concurrency via semaphore, individual task timeouts, workflow deadlines, worker task cleanup on cancellation/timeout, and deterministic state transitions.
  - P3.4 — Integrated DAG execution into LangGraph workflow (`graph/workflow.py`, `domain/planning.py`): explicit dependency injection of `DagScheduler`, DAG executor node, routing from ready plans, private execution state isolation in `_WorkflowState`, terminal `DagExecutionState` extraction into `WorkflowResult`, and strict preservation of the four-field public `AgentState` (`messages`, `user_context`, `active_agent`, `approval_status`).
  - P3.5.1 — Added scheduler dependency resolution and concurrency boundary tests (`tests/unit/test_scheduler.py`): diamond DAGs with partial, simultaneous, and sequential failure combinations using deterministic `asyncio.Event` synchronization.
  - P3.5.2 — Added worker cancellation and end-to-end partial failure tests (`tests/unit/test_scheduler.py`, `tests/unit/test_specialist_workflow.py`): worker cancellation isolation with independent branch continuation and LangGraph partial-failure verification.
  - Verification & Audit — Comprehensive audit verdict: PASS with zero confirmed defects. Full unit test suite: 537 passed in 1.29s; Ruff check and formatting clean across all 64 files.
- Proposed ORCH-P4 — Aggregation and Reliability completed separately from the official AGT deliverables (merged in `30deca9`):
  - P4.1 — Added aggregation domain contracts (`domain/aggregation.py`): strict immutable models (`AggregatedExecutionOutcome`, `TaskOutcomeSummary`, `AggregatedEvidence`, `ExecutionDisposition`), invariant status validation, and evidence provenance tracking.
  - P4.2 — Added provider-independent aggregation port and deterministic application service (`ports/aggregation.py`, `application/aggregation.py`): `ResultAggregator` protocol, `AggregatorInput`, non-terminal execution rejection, plan ordering preservation, and programmatic disposition calculation (`completed`, `partial_failure`, `failed`, `cancelled`).
  - P4.3 — Integrated aggregation into LangGraph central workflow (`graph/workflow.py`, `domain/planning.py`, `application/response_synthesis.py`): keyword-only injected `ResultAggregator` and `ResponseSynthesizer` in `build_orchestration_graph`, `_aggregator_node`, rewired topology (`dag_executor -> aggregator -> END`), appended final customer `AIMessage`, and extended `WorkflowResult` with `aggregated_outcome` while preserving 4-field public `AgentState`.
  - P4.4 — Added citation validation and truthfulness safeguards (`application/response_synthesis.py`): structured citation marker validation against verified evidence sets, rejection of fabricated citations with fallback, preservation of multi-task provenance, and rejection of false-success completion claims on partial/failed executions.
  - P4.5 — Added multi-branch DAG reliability and end-to-end regression audit (`tests/unit/test_specialist_workflow.py`, `tests/unit/test_response_synthesis.py`): full-success diamond DAG, cascading failure diamond DAG, adversarial citation injection, and comprehensive invariant validation.
  - Verification Snapshot (historical, at completion) — Complete unit test suite: 607 passed; focused P4 reliability suites: 176 passed; Ruff check and formatting clean across all 71 files. ORCH-P4 has since been merged in `30deca9`.
- Production LLM, MCP and authenticated-ingress integration (working tree, uncommitted):
  - Composition root — `graph/production.py` constructs exactly one shared `BaseChatModel` through `ChatModelFactory` and wires six LangChain structured-output adapters (Request Analyzer, Supervisor Router, Execution Planner, three Specialist Generators, Conversational Generator, Response Synthesizer). `production_orchestration_lifespan` starts the MCP client, discovers tools and yields the graph.
  - Adapters — `LangChainRequestAnalyzer`, `LangChainSupervisorRouter` and `LangChainExecutionPlanner` use `with_structured_output(<wire model>)`; `LangChainSpecialistGenerator`, `LangChainConversationalGenerator` and the synthesis generator use `method="json_schema", include_raw=False`. Every component calls `ainvoke()`.
  - MCP — `ProductionMCPClient` (FastMCP stdio) with discovery, canonical-tool filtering, per-request JWT forwarding through `_meta={"authorization": "Bearer <JWT>"}`, application-owned error translation and sanitized failures. `SpecialistTaskDispatcher` keeps the specialist allowlists, rejects forbidden arguments, validates against the domain contract and enforces the refund gate.
  - Ingress — `ports/identity.py` (`IdentityResolver`) and `application/ingress.py` (`AuthenticatedRequestService`, `extract_bearer_token`, `identity_context_from_auth_me`, `RequestGraphInvoker`) implement Bearer extraction → identity resolution → trusted graph input → ContextVar binding → `ainvoke` → reset in `finally`. No HTTP transport and no live `/auth/me` client exists.
  - Boundaries — canonical tool schemas moved to `domain/tool_contract.py`; MCP errors and the `MCPToolClient` protocol to `ports/mcp.py`; `SupervisorRoutingError` to `ports/routing.py`. Application code no longer imports infrastructure adapters or `mock_mcp`; `tests/unit/test_architecture_boundaries.py` enforces the direction with AST checks.
  - Verification — 881 unit tests passed with 1 live MCP stdio smoke test deselected; 900 tests collected overall; Ruff check and format clean; `compileall` clean. All external calls are deterministic fakes: nothing was verified against live Groq, Backend, MCP or RAG.
- Task 2.1 — Added environment-backed PostgreSQL settings, an async engine/session lifecycle, and an isolated Alembic environment for the Agent schema. The original database-name assumption was `support_ai_db`; it is superseded by the approved separate database `orchestrator_db`. Added configuration, engine/session, and migration-policy tests. At Task 2.1 completion no database adapter or migration revision was included; the following Task 2.2 added those.
- Task 2.2 — Added the SQLAlchemy Core acceptance tables, the `orchestrator` migration revision, and a PostgreSQL implementation of `AtomicRequestAcceptor` with scoped uniqueness and conflict-safe insertion. Historical verification skipped integration tests before a live test URL was configured. The migration is now applied at `20261126_01`; see the closeout record below for current verification.
- Task 2.2 review correction — Request acceptance now acquires a PostgreSQL transaction-scoped advisory lock for the trusted `(org_id, user_id, conversation_id)` scope, resolves idempotency before checking active executions, and returns `conversation_busy` for a new request when the conversation is active. The existing global message identity is not a per-conversation chronological sequence; per-conversation ordering is deferred to the Session Memory phase. PostgreSQL concurrency behavior requires the integration suite and is not established by unit tests.
- Shared PostgreSQL test target — The Agent uses the existing PostgreSQL server but connects only to the separate `orchestrator_db.orchestrator`; no separate Agent PostgreSQL container is configured. Host applications use `localhost:5433`, mapped to container port `5432`. Integration tests load `TEST_DATABASE_URL` from the root `.env` and remain skipped when it is absent.
- Closeout — Fixed Alembic's read-only preflight transaction boundary: validation queries are rolled back before Alembic configures its migration transaction. This prevents DDL and the version record from being rolled back when the connection closes. Unit regression tests cover both valid and invalid preflight cleanup, and the PostgreSQL integration suite asserts the recorded revision.
- Closeout verification — Applied `20261126_01`; read-only checks confirmed the three acceptance tables and `orchestrator.alembic_version` exist in `orchestrator`, the recorded revision is correct, the schema owner is `orchestrator_user`, and no acceptance/Alembic tables exist in `public`. `support_ai_db` was not connected to or queried. The focused PostgreSQL suite passed 18 tests; the full suite passed 349 tests. Ruff checks and formatting passed for Orchestrator source, tests, and migrations. `uv lock --check` passed.
- Local environment — Runtime and migration settings load the ignored root `.env` through Pydantic Settings. Pytest loads it before integration modules inspect `os.environ`, without overriding exported shell variables. The file is mode `600`; templates contain placeholders only.

Historical test counts differ across progress snapshots and completion summaries. Preserve the detailed completion evidence in the relevant task/review history; do not treat those counts as a fresh test run.

**Latest verified snapshot (2026-12-02, this working tree):** `pytest tests/unit -k "not test_real_stdio_smoke_against_mcp_server"` → **881 passed, 1 deselected**; `pytest tests --collect-only` → **900 tests collected**; `ruff check src tests migrations` → clean; `ruff format --check src tests migrations` → 104 files formatted; `python -m compileall src tests` → exit 0. These counts cover deterministic fakes only. The PostgreSQL integration suite was not re-run for this documentation pass; its last recorded run was 18 passed.

## Official deliverables

| ID | Deliverable | Status |
|---|---|---|
| AGT-1.1 | LangGraph State & Supervisor Node | Complete |
| AGT-1.2 | Specialized Sub-Agent Nodes | Complete |
| AGT-2.1 | RAG & MCP Tool Wiring | Partially verified / external blocker — 8 canonical MCP tools over Streamable HTTP + `HttpKnowledgeRetriever` (`/v1/kb/retrieve`) implemented in Orchestrator; RAG server `/v1/kb/retrieve` endpoint and Backend `/api/v1/internal/invoices/{id}/refund` remain unimplemented externally |
| AGT-3.1 | Human-in-the-Loop (HITL) Refund Gate | Complete |
| AGT-3.2 | Graceful RBAC Refusal Handling | Complete |
| AGT-4.1 | Adversarial Red-Teaming Suite | Not started |
| AGT-4.2 | Interactive Demo UI | Not started |

## Proposed orchestration workstream

These are temporary planning labels, not official AGT task IDs. Team ownership/IDs have not been assigned.

| Proposed work | Scope | Status |
|---|---|---|
| ORCH-P1 | Request Analyzer and Conversational/Quick/Context/Deep routing | Complete |
| ORCH-P2 | Deep Planner and plan/DAG validation | Complete |
| ORCH-P3 | Execution state, scheduler and specialist task interface | Complete |
| ORCH-P4 | Aggregation, partial failures and reliability | Complete (merged in `30deca9`) |

## Not yet confirmed / not done

- Live Groq verification of the six adapters through the production graph.
- Live Backend `/auth/me` verification of the authenticated ingress service.
- Live combined LLM + MCP + Backend execution.
- RAG adapter, RAG authentication/context propagation, and capability registration for `retrieve_kb`.
- Formal team assignment/IDs for ORCH-P1–P4.
- Analyzer quality evaluation against the approved four-mode classification rules.
- Final RAG authentication/context propagation details with RAG owner.
- Final MCP transport/session lifecycle details with MCP owner.
- Final execution checkpoint retention/access policy.
- Cross-organization shared-knowledge behavior.
- Account-memory ownership and storage.
- Memory/checkpoint retention, deletion, access and audit policy.
- Exact checkpoint contents and sensitive-data boundaries.
- Durable worker lease, claim and restart-recovery semantics.
- Dockerfiles/Compose and deployment setup (verify current workspace before changing status).

Do not mark work complete unless actually implemented and verified.

## Immediate next steps

1. Verify the production graph against live Groq (all six adapters) and the ingress service against live Backend `/auth/me`; both are fakes-only today.
2. Confirm remaining team-owned decisions: RAG context propagation, confirmation that the implemented MCP transport/error behavior matches the served contract, the cross-repository discrepancies recorded in `docs/PROJECT_HANDOFF.md` §G.1, formal ORCH task ownership and the classification rubric.
3. Finish AGT-2.1 by implementing the external RAG adapter behind the existing `KnowledgeRetriever` port; do not expand it into the complete persistence or memory system.
4. Establish the approved PostgreSQL checkpointing and durable recovery foundation before AGT-3.1 depends on HITL interruption/resumption.
5. Review and commit the production-integration working tree described above; ORCH-P1 through ORCH-P4 are already merged in `30deca9`, and these proposed workstreams are not mandatory prerequisites for AGT-3.1.

## Update rule

For each completed deliverable/workstream record:
- implementation summary,
- changed files,
- tests actually run/results,
- integration blockers,
- unresolved decisions,
- suggested commit message.

The user commits and pushes manually.


## Memory Milestones (MEM-1 through MEM-2C) — Completed (2026-12-07)

| Milestone | Status | Key Artifacts |
|---|---|---|
| MEM-1 — Session Memory Foundation | **Complete** | `20261203_02_session_memory.py`, `ports/memory.py`, `infrastructure/memory.py`, `application/session_orchestration.py`, `application/ingress.py` (`handle_session_turn`), `graph/production.py` (`build_production_request_service`) |
| MEM-2A — Metadata & Historical Retrieval | **Complete** | `domain/memory.py` (`PersistedSessionMessage`), `load_messages_with_metadata()`, `search_conversation_messages()` |
| MEM-2B — Mode-Neutral Context Assembly | **Complete** | `application/context_assembly.py` (`ContextAssemblyService`, `extract_search_terms()`, limits: 6 recent / 3 historical / 9 max / 8,000 chars / 10 terms) |
| MEM-2B.1 — Test Coverage Completion | **Complete** | `tests/unit/test_context_assembly.py` (10 passed) |
| MEM-2C — Production Wiring | **Complete** | `SessionOrchestrationService` wired with `ContextAssemblyService` in `graph/production.py`; final test-coverage closure in `tests/unit/test_session_orchestration.py` |
| MEM-3 — Account-Level Long-Term Memory | **Complete** | MEM-3A–3D complete (`domain/account_memory.py`, `ports/account_memory.py`, `20261207_03_account_preferences.py`, `infrastructure/account_memory.py`, `application/account_memory.py`, `context_assembly.py`, `workflow.py`, `production.py`) |
| MEM-3A — Domain & Repository Contract | **Complete** | `domain/account_memory.py`, `ports/account_memory.py` (`TrustedAccountScope`, `AccountPreference`, `response_tone` & `preferred_language` only) |
| MEM-3B — PostgreSQL Repository & Migration | **Complete** | `20261207_03_account_preferences.py`, `infrastructure/account_memory.py` (`orchestrator.account_preferences`, atomic upsert, scoped delete) |
| MEM-3C — Account Memory Application Service | **Complete** | `application/account_memory.py` (`AccountMemoryService`, explicit `save_confirmed_preference()`, no LLM/graph dependency) |
| MEM-3D — Context & Graph Integration | **Complete** | `ContextAssemblyService.assemble_full_context()`, `InternalGraphInput`, private `_WorkflowState`, `format_account_preferences_context()`, `graph/production.py` |

**Latest verified snapshot (2026-12-07, AGT-3.2 Graceful RBAC Refusal Handling):**
- Offline unit suite (`tests/unit -k "not test_real_stdio_smoke_against_mcp_server"`): **1,003 passed, 1 deselected** (includes `tests/unit/test_rbac_refusal.py`: **14 passed**, `tests/unit/test_api_app.py`: **7 passed**, `tests/unit/test_specialists.py`, `tests/unit/test_specialist_executor.py`, `tests/unit/test_response_synthesis.py`, `tests/unit/test_prompts.py`)
- Ruff lint (`ruff check src tests migrations`): **Passed**
- Compileall (`python -m compileall -q src tests migrations`): **Passed**
- PostgreSQL & live integration (not re-run during AGT-3.2 Task 3; last verified 2026-12-07 during HTTP Security Remediation & AGT-3.1 live check): **32 passed** against isolated `orchestrator_test_db` (revision `20261207_04`), and earlier controlled live verification status remains `LIVE INTEGRATION VERIFIED — REFUND EXECUTION NOT TESTED` (`docs/AGT_3_1_LIVE_INTEGRATION_RESULTS.md`).

## Shared Team Contract v4.1 Orchestrator Migration — Implemented & Offline Verified (2026-12-11)

- **MCP Streamable HTTP & zero-JWT context propagation:** `infrastructure/adapters/mcp_client.py` replaces production STDIO with `fastmcp.client.transports.StreamableHttpTransport` (`/mcp`), injecting `X-User-Context`, `X-Internal-Service-Key`, and `Idempotency-Key` headers (plus `_meta` parity) via `ContextVar`-scoped `httpx2` hooks, session refcounting, probe filtering, and no raw JWT forwarding (`config/settings.py` defaults `MCP_TRANSPORT=streamable_http`). `STDIO` remains an explicit dev fallback (`MCP_TRANSPORT=stdio`).
- **8 canonical MCP tools & allowlists:** `domain/tool_contract.py` and `infrastructure/adapters/mock_mcp.py` define all eight v4.1 tools (`get_ticket_details`, `search_tickets`, `create_ticket`, `update_ticket_status`, `get_internal_notes`, `add_internal_note`, `add_ticket_message`, `issue_refund`). `SPECIALIST_TOOL_ALLOWLISTS["triage"]` includes `get_internal_notes` and `add_ticket_message`; `billing` remains `{"issue_refund"}`; `knowledge` remains `frozenset()`.
- **Operation-level idempotency:** `execution_idempotency_scope` and `derive_operation_idempotency_key` (`application/specialist_executor.py`) derive deterministic `{job_id}:{operation_id}` keys inside executions without fabricating random keys.
- **Redis Streams worker & atomic SSE events:** `domain/redis_jobs.py`, `ports/redis.py`, `infrastructure/adapters/redis_streams.py`, `application/worker.py`, `worker.py`, and `graph/production.py` (`production_worker_lifespan`) implement `stream:chat_jobs` (`orchestrator_workers`, `XAUTOCLAIM` >60s, `job:lock:{job_id}` NX/EX 120 with owner-checked Lua 30s heartbeat/release, `job:result:{job_id}` deduplication, `stream:chat_jobs:dlq` after >3 deliveries, atomic `MULTI/EXEC` event history + Pub/Sub publish + `XACK` after terminal events, and `hitl_required` events without raw JWTs).
- **Escalation handoff & copilot isolation:** `application/escalation.py` (`EscalationHandoffService`) creates escalation tickets once idempotently and copies public `customer`/`ai_agent` turns via `add_ticket_message`, while `domain/checkpointing.py`, `domain/redis_jobs.py`, `application/session_orchestration.py`, and `application/prompts.py` enforce permission-based copilot gating and isolate copilot DB scopes/checkpoints/threads from customer escalation.
- **External RAG HTTP client:** `infrastructure/adapters/rag_client.py` (`HttpKnowledgeRetriever`) forwards `X-Org-ID`, `X-Authorized-Tiers`, and `Bearer <RAG_SERVICE_TOKEN>` to `POST /v1/kb/retrieve`, filters widened tiers defensively, and fails closed when unconfigured or 404/503.
- **Added dependency:** `redis>=5.2.0` (`redis==8.2.0` in `.venv`) added to `pyproject.toml` and `uv.lock`.
- **External blockers (outside Orchestrator):** `mcp-server/config.py` defaults `INTERNAL_SERVICE_KEY=""` with `ALLOW_META_CONTEXT=true` (Orchestrator itself fails closed); `mcp-server/.venv` lacks `psycopg`; `support_ai-backend` lacks `POST /api/v1/internal/invoices/{id}/refund`; `Rag-pipeline-customer-support` does not yet expose `POST /v1/kb/retrieve`.
- **Note on local `docs/CONTRACTS.md`:** Left unmodified (`v3.0`) per repository ownership rules while aligning Orchestrator code to Shared Team Contract v4.1 (`support_ai-backend/docs/CONTRACTS.md`, `mcp-server/CONTRACTS.md`).

## AGT-3.2 — Graceful RBAC Refusal Handling — Complete (2026-12-07)

- **Task 1 — Downstream error sanitization & centralized refusal mapping:** Added `_CUSTOMER_SAFE_ERROR_MESSAGES` and `format_safe_error_message()` in `application/specialists.py`, with explicit `CONFLICT` (`409`) handling and generic safe fallback for unknown codes. Updated `SpecialistTaskDispatcher._execute_mcp_tool_call()` (`application/specialist_executor.py`) so raw downstream MCP/Backend messages never enter `TaskResult.summary`, while preserving structured `safe_error_code`. Focused unit tests: **146 passed**; Ruff clean.
- **Task 2 — Deep-mode synthesis & prompt hardening:** Updated `format_deterministic_fallback()` and `build_synthesis_prompt()` (`application/response_synthesis.py`) to reuse `format_safe_error_message()`, distinguish `FORBIDDEN`/`UNAUTHORIZED`/`NOT_FOUND`/`CONFLICT`/`REQUIRES_APPROVAL`/`VALIDATION_ERROR`/`*_UNAVAILABLE`, scrub failed task summaries before entering synthesis prompts, and separate succeeded vs failed tasks in `partial_failure`. Hardened `build_synthesis_system_instruction()` and `build_specialist_instruction()` (`application/prompts.py`) against retries, alternate-tool bypasses, internal-detail disclosure, and false-success claims. Focused unit tests: **92 passed**; Ruff clean.
- **Task 3 — Full negative authorization test suite:** Added `tests/unit/test_rbac_refusal.py` (**14 passed**) and extended `tests/unit/test_api_app.py` (**7 passed**, **21 passed** combined). Verified all eight `docs/CONTRACTS.md` §8 negative scenarios (cross-tenant ticket `404`, cross-tenant KB boundary, staff privilege escalation `403`, customer internal notes `403`, customer closing other's ticket `404`, customer reopening own ticket `403`, unapproved refund `> $100` `REQUIRES_APPROVAL`, tampered/replayed approval token `403`), Quick/Context/Deep mode behavior, API error envelopes (`401`/`403`/`404`/`409`/`422`/`500`/`503`), zero retries/alternate tools after `FORBIDDEN`, and zero raw-error leakage. No production files required changes during Task 3.
- **Known limitations:**
  1. `retrieve_kb` integration remains unimplemented under **AGT-2.1** (remains In progress); Contract §8 Scenario 2 was tested at the aggregation/fallback boundary with synthetic results, not end-to-end through a live RAG/MCP `retrieve_kb` adapter.
  2. Live Backend seed data currently grants `refund.issue` to `Bob`, whereas `docs/CONTRACTS.md` §8 expects `Bob` to lack it; tests use a permission-explicit `Bob` fixture without `refund.issue` (permission-based, never role-name-based).
  3. PostgreSQL (`orchestrator_test_db`) and live integration tests were not re-run during Task 3; live refund execution remains untested without a disposable `support_ai_test_db`.

## Orchestrator HTTP Security Remediation — Complete (2026-12-07)

- **HITL-1 (`FIXED`):** `SessionOrchestrationService.submit_refund_decision()` (`application/session_orchestration.py`) enforces `refund.issue` (or `*`) permission (`RefundApprovalAuthorizationError` -> `403 FORBIDDEN`), resolves the execution's original owner scope via `resolve_waiting_execution_scope()` (`ports/memory.py`, `infrastructure/memory.py`) scoped by `(execution_id, org_id, conversation_id)`, and derives `thread_id` from the execution owner's `user_id` while keeping the approver's `auth_token` request-scoped.
- **HITL-2 (`FIXED`):** `submit_refund_decision()` atomically claims `waiting_for_approval -> running` via `claim_waiting_for_approval()` **before** reading `aget_state()` or calling `HttpRefundApprovalClient.approve_refund()`. Any pre-resume failure releases the claim back to `waiting_for_approval` via `mark_waiting_for_approval(..., lease_owner=claim_owner)`.
- **REC-1 (`FIXED`):** Removed the unsafe public `POST /api/v1/executions/{execution_id}/recover` endpoint from `api/app.py`, `api/schemas.py`, and `AuthenticatedRequestService`. Internal recovery (`recover_abandoned_turn` + `resume_recovered_turn`) remains intact inside `SessionOrchestrationService`.
- **CONTRACT-1, CONTRACT-2, CONTRACT-3 & LIFE-1 (`FIXED`):** Added Contract v3.0 handlers for `RequestValidationError` (sanitized `details`) and `StarletteHTTPException`; sanitized `X-Request-ID` against `^[A-Za-z0-9._-]{1,64}$`; replaced the broad `ValueError` handler with `RefundApprovalDecisionError`; set `setup_checkpointer=False` in the API lifespan; and added checkpointer pool health to `/health/ready`.

## Orchestrator HTTP API & Production Backend Adapters — Complete (2026-12-07)

- **Backend HTTP adapters:** `infrastructure/adapters/backend_client.py` implements `create_backend_http_client`, `HttpIdentityResolver` (`GET /auth/me` via `IdentityResolver`), and `HttpRefundApprovalClient` (`POST /invoices/{invoice_id}/approve-refund` via `RefundApprovalClient`) with pooled `httpx.AsyncClient` lifecycle, configured timeouts, and strict error mapping (`401` -> `IdentityResolutionError`, `403` -> `BackendAuthorizationError`, `404` -> `BackendNotFoundError`, `400/422` -> `BackendValidationError`, `5xx`/network/timeout -> `BackendUnavailableError`).
- **Settings & env vars:** `config/settings.py` adds `BACKEND_BASE_URL` (default `http://localhost:8000/api/v1`) and `BACKEND_TIMEOUT_SECONDS` (default `10.0`), alongside existing `DATABASE_URL`, `GROQ_API_KEY`, and `MCP_SERVER_COMMAND`.
- **Application & composition wiring:** `SessionOrchestrationService` (`application/session_orchestration.py`) accepts optional `approval_client` to auto-fetch `approval_token` from Backend on `decision="approved"` when omitted, plus `get_turn_status()` (`SessionTurnStatusResult`). `AuthenticatedRequestService` (`application/ingress.py`) adds `get_execution_status()` and `recover_abandoned_turn()`, and propagates `BackendUnavailableError` cleanly without downgrading 503 to 401. `build_production_request_service()` (`graph/production.py`) accepts and wires `approval_client`.
- **FastAPI HTTP transport:** `api/schemas.py` and `api/app.py` (`create_app`, `app`) expose:
  - `GET /health/live` (`{"status": "alive"}`)
  - `GET /health/ready` (`{"status": "ready"}` or `503 SERVICE_UNAVAILABLE` when DB readiness check fails)
  - `POST /api/v1/sessions/turns`
  - `POST /api/v1/executions/{execution_id}/refund-decision`
  - `GET /api/v1/executions/{execution_id}?conversation_id=...`
  - `POST /api/v1/executions/{execution_id}/recover`
  Includes `X-Request-ID` correlation middleware and Contract v3.0 §3.A error envelopes (`{"error": {"code", "message", "details"}}`).
- **Run instructions:** `uv run uvicorn support_agent_orchestrator.api.app:app --host 0.0.0.0 --port 8001` (with `DATABASE_URL`, `GROQ_API_KEY`, `MCP_SERVER_COMMAND`, `BACKEND_BASE_URL`, `BACKEND_TIMEOUT_SECONDS` configured).
- **Known limitations:** Verified via `httpx.MockTransport` and `httpx.ASGITransport` against deterministic fakes and PostgreSQL `orchestrator_test_db`; live end-to-end execution against running Backend/MCP/Groq services was not performed, and no disposable `support_ai_test_db` exists for live refund testing.

## AGT-3.1 — Human-in-the-Loop (HITL) Refund Gate — Complete (2026-12-07)

- **Approval domain & ports:** `domain/approval.py` (`PendingRefundApproval`, `RefundApprovalDecision`, `REFUND_APPROVAL_THRESHOLD = Decimal("100.00")`), `ports/approval.py` (`ApprovedRefundToken`, `RefundApprovalClient`).
- **ContextVar token isolation:** `application/specialist_executor.py` adds `_REQUEST_APPROVAL_TOKEN` (`request_approval_token()`, `get_request_approval_token()`). `approval_token` remains in `FORBIDDEN_LLM_TOOL_ARGUMENTS`, never enters `AgentState`, `_WorkflowState`, LangGraph checkpoints, prompts, or logs, and is injected into `issue_refund` MCP arguments only from the ContextVar after resumption.
- **LangGraph interrupt & resume:** `application/specialists.py` (`SpecialistNode._execute_tool_decision`) interrupts via `langgraph.types.interrupt(...)` for `issue_refund` > `$100.00` when running inside a LangGraph runnable without an active approval token. Rejection returns a terminal non-refund message (`approval_status="rejected"`) without calling `issue_refund`.
- **Execution lease release & atomic claim:** `mark_waiting_for_approval()` releases the worker lease while awaiting human decision; `claim_waiting_for_approval()` atomically claims `waiting_for_approval -> running` under the conversation advisory lock with a new `approval:<uuid4>` lease owner, preventing concurrent duplicate approvals/resumes.
- **Ingress & session orchestration:** `SessionOrchestrationService.submit_refund_decision()` and `AuthenticatedRequestService.submit_refund_decision()` authenticate the caller, require a Backend-issued `approval_token` on approval, bind both `request_auth_token` and `request_approval_token`, resume via `OrchestrationGraph.aresume()`, and complete/fail/cancel with mandatory `lease_owner` fencing.
- **Backend & MCP:** Verified against existing `support_ai-backend/app/api/v1/invoices.py` (`POST /api/v1/invoices/{invoice_id}/approve-refund` + `POST /api/v1/invoices/{invoice_id}/refund` HMAC-SHA256 single-use consumption) and `mcp-server/tools/tickets.py` (`issue_refund`); no Backend or MCP code changes were required. Live Backend/MCP HTTP calls remain unexecuted in this offline/isolated test pass.

## PostgreSQL LangGraph Checkpointing & Execution Recovery Foundation (Pre-AGT-3.1) — Complete (2026-12-07)

- **Checkpointer adapter & lifecycle:** `infrastructure/checkpointing.py` (`PostgresCheckpointerManager`, `postgres_checkpointer_lifespan`, `create_checkpoint_pool`, `normalize_postgres_checkpoint_dsn`) using `langgraph-checkpoint-postgres==3.2.1` (`AsyncPostgresSaver`) and `psycopg-pool` pinned to `search_path=orchestrator` (`checkpoint_migrations`, `checkpoints`, `checkpoint_blobs`, `checkpoint_writes` in `orchestrator` schema only).
- **Thread identity & isolation:** `domain/checkpointing.py` (`derive_thread_id()`, `validate_thread_id_for_scope()`) derives opaque UUIDv5 `thread_id`s from `TrustedRequestScope(org_id, user_id, conversation_id)`.
- **Graph & production wiring:** `build_orchestration_graph(..., checkpointer=...)`, `OrchestrationGraph.ainvoke()` passing `config={"configurable": {"thread_id": ...}}` when checkpointing is enabled, `InternalGraphInput.thread_id` (excluded from 4-field `AgentState`), `SessionOrchestrationService` deriving `thread_id`, and `production_orchestration_lifespan()` / `build_production_request_service()` in `graph/production.py`.
- **Sensitive-data protection:** `request_auth_token` remains in ContextVar only; unit test `test_graph_with_checkpointer_requires_thread_id_and_excludes_secrets` verifies zero raw JWTs/credentials in persisted checkpoints or metadata.
- **Execution recovery & stale-worker fencing (CHK-F1–F4 resolved):** `migrations/versions/20261207_04_execution_recovery.py` adds `lease_owner`, `lease_expires_at`, `updated_at`, and `ix_executions_scope_status_lease` to `orchestrator.executions`. `mark_running()` assigns a unique `exec:<uuid4>` ownership token and PostgreSQL `NOW() + make_interval(...)` expiry (`DEFAULT_EXECUTION_LEASE_SECONDS = 150.0` = `workflow_deadline_seconds` + 30s buffer). `complete_turn()`, `mark_failed()`, `mark_cancelled()`, and `renew_lease()` enforce `lease_owner` atomically and raise `StaleLeaseError` on ownership loss. `SessionMemoryRepository` (`ports/memory.py`) and `SessionOrchestrationService.recover_abandoned_turn()` coordinate `recover_abandoned_execution()` under the conversation advisory lock (`ExecutionRecoveryResult`), atomically rotating `lease_owner` on `checkpoint_available` or marking `failed` when no checkpoint exists. `OrchestrationGraph.aget_state()` and `aresume()` support loading and resuming checkpointed executions without restarting `START`.
- **Unblocked:** **AGT-3.1 (HITL Refund Gate)** persistence prerequisite is now in place; AGT-3.1 itself remains **Not started**.

**MEM-3 implementation summary:**
- **Domain & validation:** Trusted `(org_id, user_id)` scope, only `response_tone` and `preferred_language`, deterministic validation, immutable models, and explicit confirmation invariant.
- **Persistence:** Dedicated `orchestrator.account_preferences` table in `orchestrator_db.orchestrator`, scoped uniqueness on `(org_id, user_id, preference_key)`, atomic upsert, scoped delete/delete-all, no embeddings/vectors.
- **Application service:** `AccountMemoryService` over `AccountMemoryRepository` with no graph or LLM dependency.
- **Context & graph integration:** Account preferences retrieved separately (max 10, 1,500-char budget) alongside unchanged session history (6 recent, 3 historical, 9 max, 8,000-char budget); carried on `InternalGraphInput` and private `_WorkflowState` (public `AgentState` remains strictly 4 fields); exposed as untrusted presentation-only data solely to conversational, specialist response, and Deep synthesis paths; account-memory retrieval fails open inside its isolated boundary while session-history failure behavior and completed duplicate replay skip remain unchanged; no autonomous preference persistence.

**MEM-3 closure audit verdict:** **PASS WITH MINOR GAPS — Closure acceptable with documented follow-ups** (non-blocking):
1. Optional hardening: project only public `AgentState` keys before passing state to `Supervisor.aroute()` in `_async_supervisor`, rather than passing the full private `_WorkflowState`.
2. Optional test coverage: add an explicit `SpecialistTaskDispatcher` / MCP tool-call spy assertion proving account preferences never enter tool arguments.
3. Optional test coverage: add a context-assembly test for corrupted or invalid preference data returned by the repository.
4. Deferred integration: user-facing preference confirmation UI/API.
5. Deferred integration: Backend-owned organization-offboarding purge contract and integration.

**MEM-2C test-coverage closure (complete):**
1. `test_context_assembly_failure_marks_execution_failed`: Simulates `ContextAssemblyService.assemble_context()` raising a `RuntimeError` after execution is marked running; verifies `mark_running()` and `mark_failed()` receive the exact execution ID and trusted request scope, the graph is not invoked, and the original exception propagates.
2. `test_completed_duplicate_replays_without_invoking_graph`: Explicitly spies on `ContextAssemblyService.assemble_context()`; verifies the persisted response is returned, context assembly and graph execution are not invoked, no additional AI response is persisted, and no status transitions occur.
