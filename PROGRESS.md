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
| AGT-2.1 | RAG & MCP Tool Wiring | In progress — MCP tool wiring implemented; RAG retrieval not implemented |
| AGT-3.1 | Human-in-the-Loop (HITL) Refund Gate | Not started |
| AGT-3.2 | Graceful RBAC Refusal Handling | Not started |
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
