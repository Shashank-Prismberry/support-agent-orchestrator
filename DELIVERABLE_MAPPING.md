# Deliverable Mapping — Support Agent Orchestrator

Official task IDs, titles, descriptions and order are preserved. Proposed workflow-orchestration work is listed separately and is not represented as an official AGT assignment.

## Official deliverables

### AGT-1.1 — LangGraph State & Supervisor Node

**Status:** Completed 2026-11-24.

**Official description:** Define `AgentState` (`messages`, `user_context`, `active_agent`, `approval_status`) and implement Supervisor intent router.

Implementation: typed state; message reducers; trusted user-context contract; Supervisor node; intent routing; central graph construction and transitions.

Tests: state creation/update; representative routing; unknown/ambiguous intent; missing/invalid context; raw credentials absent from state; deterministic mocked LLM routing.

Completion record: implemented a validated `TrustedUserContext`, typed `AgentState`, provider-independent Supervisor routing port, and central terminal routing graph. Tests cover required routes, fallback/failure paths, trusted-context validation, message reduction, graph termination and sensitive-context boundaries. Historical completion record reports 100% coverage.

### AGT-1.2 — Specialized Sub-Agent Nodes

**Status:** Completed 2026-11-24.

**Official description:** Implement Triage_Agent, Knowledge_Agent and Billing_Agent nodes with role-aware system instructions.

Implementation: individual specialist nodes; role-aware instruction construction from trusted context; common result/state conventions; injected ports; central graph routing.

Tests: each agent independently; expected state updates; missing context; agent/provider failures; role-aware instructions; specialists cannot freely invoke each other; no raw JWT/secrets in prompts.

Completion record: implemented independently injected asynchronous Triage, Knowledge and Billing nodes with role-only prompt framing, sanitized generation requests, safe output/provider failure handling, and Supervisor-to-one-specialist-to-END graph integration. No external tools, retrieval, authorization or approval behavior was added.

### AGT-2.1 — RAG & MCP Tool Wiring

**Status:** In progress — MCP tool wiring implemented; RAG retrieval not implemented.

**Official description:** Connect Knowledge_Agent to `retrieve_kb` and connect Triage_Agent and Billing_Agent to MCP using `langchain-mcp-adapters`.

Implementation:
- RAG port/HTTP adapter for `retrieve_kb(query, limit=5)`.
- MCP adapter using exactly the six canonical tools: `get_ticket_details`, `search_tickets`, `create_ticket`, `update_ticket_status`, `add_internal_note`, `issue_refund`.
- Configuration/dependency wiring, explicit capability registration and safe result/error mapping per shared contract.
- Proposed application-level specialist allowlists are documented in `docs/ORCHESTRATION_DESIGN.md`; Backend/MCP authorization remains authoritative.
- Do not invent additional tools or query Backend/RAG tables directly.
- Do not bypass the shared `issue_refund` approval workflow. AGT-3.1 owns HITL execution. Until AGT-3.1 exists, do not invoke refunds that require its approval.

Tests: mocked adapter contract tests; discovery/invocation; invalid inputs; timeouts/rate limits/unavailability; shared error mapping; explicit registration/allowlists; no direct SQL; no model-supplied tenant identity or KB filters.

Implementation record (MCP half, 2026-12-02): production FastMCP stdio client (`infrastructure/adapters/mcp_client.py`) with discovery limited to the six canonical tools, request-scoped JWT forwarding via JSON-RPC `_meta={"authorization": "Bearer <JWT>"}`, specialist allowlists, argument validation, application-owned error translation, evidence creation and the refund gate. Canonical schemas are production-owned in `domain/tool_contract.py`; the error hierarchy and `MCPToolClient` protocol live in `ports/mcp.py`. Verified against deterministic fakes only (`test_production_mcp_client.py`, `test_mock_mcp.py`, `test_mcp_error_boundary.py`, `test_specialist_mcp_integration.py`, `test_mcp_evidence_aggregation_e2e.py`, `test_tool_contract.py`); no live MCP call was made.

Architecture note: the provider-independent `KnowledgeRetriever` port and result contract remain a boundary only. No external RAG adapter exists and no HTTP/worker entry point exists, so the deliverable is not complete. Cross-repository schema discrepancies found during this work are recorded in `docs/PROJECT_HANDOFF.md` §G.1 and were not resolved by editing either contract.

### AGT-3.1 — Human-in-the-Loop (HITL) Refund Gate

**Status:** Complete (2026-12-07).

**Official description:** Add LangGraph interrupt/checkpoint behavior on `issue_refund` over `$100` requiring explicit Org_Admin approval.

Implementation: `domain/approval.py`, `ports/approval.py`, `application/specialist_executor.py` (`request_approval_token` ContextVar, `extract_pending_refund_approval`, `$100.00` gate), `application/specialists.py` (`interrupt` on high-value `issue_refund` + rejection path), `domain/planning.py` (`waiting_for_approval` disposition + `interrupt_payload`), `graph/workflow.py` (`__interrupt__` projection + `aresume()`), `ports/memory.py` & `infrastructure/memory.py` (`mark_waiting_for_approval`, `claim_waiting_for_approval`), `application/session_orchestration.py` & `application/ingress.py` (`submit_refund_decision`). Uses existing Backend `approve-refund` / `refund` HMAC-SHA256 single-use token contract.

Tests: `tests/unit/test_hitl_refund_gate.py` (4 passed), `tests/integration/test_postgres_hitl_refund_integration.py` (1 passed on `orchestrator_test_db` verifying interrupt, lease release, concurrent claim prevention, cross-instance resume, and zero token leakage). Live Backend/MCP execution was not run.

### AGT-3.2 — Graceful RBAC Refusal Handling

**Status:** Complete (2026-12-07).

**Official description:** Configure prompts/error handlers so 403 PermissionDenied yields polite refusal without exposing internal schema or data.

Implementation: `application/specialists.py` (`_CUSTOMER_SAFE_ERROR_MESSAGES`, `format_safe_error_message()`, explicit `CONFLICT` mapping), `application/specialist_executor.py` (sanitized `TaskResult.summary` on MCP/Backend failures while preserving `safe_error_code`), `application/response_synthesis.py` (`format_deterministic_fallback()`, `build_synthesis_prompt()` failed-summary scrubbing, `build_synthesis_system_instruction()`), and `application/prompts.py` (`build_specialist_instruction()` RBAC refusal & non-retry rules).

Tests: `tests/unit/test_rbac_refusal.py` (**14 passed** covering all eight `docs/CONTRACTS.md` §8 scenarios, Quick/Context/Deep modes, and zero-retry/zero-leakage guarantees), `tests/unit/test_api_app.py` (**7 passed** including API error-envelope non-leakage), `tests/unit/test_specialists.py`, `tests/unit/test_specialist_executor.py`, `tests/unit/test_response_synthesis.py`, and `tests/unit/test_prompts.py`. Full offline unit suite: **1,003 passed, 1 deselected**; Ruff & `compileall` clean. Limitations: `retrieve_kb` (AGT-2.1) remains unimplemented (Scenario 2 tested at the aggregation/fallback boundary), live Backend seed grants `Bob` `refund.issue` (tests use a permission-explicit fixture without `refund.issue`), and PostgreSQL/live integration tests were not re-run during Task 3.

### AGT-4.1 — Adversarial Red-Teaming Suite

**Status:** Not started.

**Official description:** Test prompt-injection and privilege-escalation attacks across `alice_admin`, `bob_support` and `charlie_cust`.

Implementation: reusable adversarial cases; malicious user/retrieved content; role escalation; cross-tenant attempts; tool misuse; approval bypass; regression suite.

Tests: exact identities/scopes from `docs/CONTRACTS.md`; Org A/Org B isolation; verify downstream authorization, not only prompts; no unauthorized data in messages, events, logs or state.

### AGT-4.2 — Interactive Demo UI

**Status:** Not started.

**Official description:** Build Streamlit or Chainlit chat app with user/role switcher and HITL approval controls.

Implementation: choose UI framework when this deliverable begins; approved test personas; chat; streaming; workflow progress; HITL controls; safe errors/refusals.

Checks: persona switch uses approved identity flow; streaming displays correctly; approval controls only for pending approvals; UI does not bypass Backend auth.

## Agent persistence foundation (separate engineering work; no official AGT ID)

**Status:** Initial acceptance persistence is implemented and locally integration-tested.

- SQLAlchemy 2.x async with `asyncpg`, Core tables, and an Agent-owned Alembic environment target only `orchestrator_db.orchestrator`.
- `AtomicRequestAcceptor` persists the inbound session message, accepted execution, scoped idempotency record, and dispatch eligibility in one transaction. A PostgreSQL advisory lock enforces one active execution per trusted conversation scope.
- Migration `20261126_01` is applied locally. It creates `session_messages`, `executions`, and `idempotency_records`; the Alembic version table is in `orchestrator`.
- Verification: 18 PostgreSQL acceptance integration tests and the full 349-test suite passed during closeout. These results establish local acceptance behavior, not an API, worker, checkpoint, SSE, or memory implementation.
- Deferred: durable job dispatch/claims, LangGraph checkpointing, conversation-history retrieval, Account Memory, Context Assembly, and the full memory lifecycle. These do not receive new official AGT IDs here.

## Proposed workflow-orchestration workstream (not official AGT tasks)

**Status:** Architectural direction approved by project user. ORCH-P1, ORCH-P2, ORCH-P3, and ORCH-P4 are implemented and verified; ORCH-P1 through ORCH-P4 are merged in `30deca9`. These are proposed workstreams, not official AGT deliverables or team-assigned tasks.

### ORCH-P1 — Request Analysis and Mode Routing

**Status:** Complete.

Scope:
- Implement and test the typed Conversational/Quick/Context/Deep analysis contract and graph routing for those mode values.
- Implement typed Request Analyzer over sanitized input/bounded relevant context.
- Route Conversational requests to a lightweight response path without Supervisor or specialist invocation.
- Preserve Quick/Context Supervisor → exactly one specialist route.
- Require all three specialist nodes and pass bounded, sanitized session history to specialist generation.
- Propagate malformed output and provider failures safely without silent fallback classification.

Acceptance:
- Analyzer cannot authorize, choose tenant filters or execute capabilities.
- Quick/Context invoke exactly one specialist.
- Conversational invokes no Supervisor or specialist.
- Specialist generation excludes System/Tool messages and applies explicit message and character bounds.
- Existing AGT-1.1/1.2 behavior remains covered by regression tests.
- Mode values are validated and routed without silent fallback classification.

Semantic classification quality evaluation remains deferred until a concrete Analyzer provider is available. The current implementation defines the classification contract and graph routing; it does not enforce message-to-mode semantics.

### ORCH-P2 — Deep Planning and Plan Validation

**Status:** Complete (P2.1–P2.6).

Scope:
- Define strict task and planning-result contracts. Each planned task contains an ID, specialist, objective, expected outputs and dependencies; it contains no capability names or capability arguments.
- Add the provider-independent asynchronous Planner port and application PlanningService.
- Reuse the exact sanitized and bounded request input prepared by the Request Analyzer.
- Validate task IDs, specialist names, dependencies, cycles, task count and dependency depth.
- Integrate plan-only Deep outcomes into the graph while preserving Quick/Context routing.

Acceptance:
- Invalid proposals and dependency graphs are rejected before a plan is returned.
- Planner cannot receive trusted identity/tenant/permission data or grant authorization.
- Deep requests currently return a validated plan, clarification outcome or fixed safe unsupported outcome; tasks are not executed or scheduled.
- ORCH-P2 does not implement or complete AGT-2.1 external MCP/RAG integration.

### ORCH-P3 — Workflow Execution and Specialist Task Contract

**Status:** Complete (P3.1–P3.5.2).

Implementation:
- P3.1 — Execution domain contracts: `domain/execution.py` (`TaskResult`, `DagExecutionState`, `EvidenceRef`, `ALLOWED_TRANSITIONS`, `SafeErrorCode`, `TaskStatus`).
- P3.2 — Specialist task execution port and dispatcher: `ports/execution.py` (`SpecialistTaskRequest`, `SpecialistTaskExecutor`), `application/specialist_executor.py` (`SpecialistTaskDispatcher`), prompt framing with untrusted dependency boundaries, output length truncation.
- P3.3 — DAG scheduler: `application/scheduler.py` (`DagScheduler`), dependency resolution, bounded concurrency via semaphore, task timeouts, workflow deadlines, worker task cleanup on cancellation/timeout.
- P3.4 — LangGraph integration: `graph/workflow.py`, `domain/planning.py`, private `_WorkflowState`, explicit `DagScheduler` dependency injection in `build_orchestration_graph`, DAG executor node, routing from ready plans, extraction of terminal `DagExecutionState` into `WorkflowResult`, preservation of 4-field `AgentState`.
- P3.5.1/P3.5.2 — Reliability and regression tests: diamond DAG partial/simultaneous/sequential failure combinations with deterministic `asyncio.Event` synchronization, worker cancellation isolation, and end-to-end LangGraph partial failure execution.

Tests:
- Domain contracts: `tests/unit/test_execution_domain.py`
- Specialist executor: `tests/unit/test_specialist_executor.py`
- Scheduler: `tests/unit/test_scheduler.py`
- LangGraph integration: `tests/unit/test_workflow.py`, `tests/unit/test_specialist_workflow.py`, `tests/unit/test_planning.py`

Acceptance:
- Specialists cannot invoke one another or mutate the plan.
- Dependencies execute in order; independent tasks can run concurrently within limits.
- Failed prerequisites block dependents; unrelated work may continue safely.
- State merging is deterministic and checkpoint data is bounded.
- Zero direct database access, zero MCP/RAG model leaks, and zero HITL refund gate bypass.
- Comprehensive audit verdict: PASS with zero confirmed defects.

### ORCH-P4 — Aggregation and Reliability

**Status:** Complete (P4.1–P4.5; merged in `30deca9`).

Implementation:
- P4.1 — Aggregation domain contracts: `domain/aggregation.py` (`AggregatedExecutionOutcome`, `TaskOutcomeSummary`, `AggregatedEvidence`, `ExecutionDisposition`).
- P4.2 — Result Aggregator port and application service: `ports/aggregation.py` (`ResultAggregator`, `AggregatorInput`), `application/aggregation.py` (`AggregationService`), deterministic disposition calculation, plan order preservation.
- P4.3 — LangGraph aggregator node and workflow integration: `graph/workflow.py`, `domain/planning.py`, `application/response_synthesis.py`, keyword-only injected aggregator/synthesizer in `build_orchestration_graph`, `_aggregator_node`, rewired topology (`dag_executor -> aggregator -> END`), projection of `dag_execution` and `aggregated_outcome` into `WorkflowResult`, preservation of 4-field `AgentState`.
- P4.4 — Partial failure, evidence attribution and conflict safeguards: `application/response_synthesis.py` (`ResponseSynthesisService`, `format_deterministic_fallback`, `validate_citations_in_response`), citation validation against authoritative evidence sets, rejection of false-success completion claims.
- P4.5 — Multi-branch reliability and end-to-end regression audit: `tests/unit/test_specialist_workflow.py`, `tests/unit/test_response_synthesis.py`, full-success diamond DAG, cascading failure diamond DAG, adversarial citation injection, and multi-task evidence provenance.

Tests:
- Aggregation domain: `tests/unit/test_aggregation_domain.py`
- Aggregation service: `tests/unit/test_aggregation_service.py`
- Response synthesis & citation verification: `tests/unit/test_response_synthesis.py`
- Workflow integration: `tests/unit/test_workflow.py`, `tests/unit/test_specialist_workflow.py`

Acceptance:
- Partial execution is never presented as complete.
- No unsupported capability result or evidence citation is invented.
- Exactly one customer-facing `AIMessage` is appended for Deep workflows.
- Public `AgentState` retains strictly the 4 canonical fields (`messages`, `user_context`, `active_agent`, `approval_status`).
- Conversational, Quick, Context, and clarification paths remain unaffected.
- Historical Verification Snapshot (at completion): 607 unit tests passed; focused P4 reliability suites: 176 passed; Ruff clean. Superseded counts are recorded in `PROGRESS.md`; the current full unit suite is 881 passed.

## Production LLM, MCP and ingress integration (separate engineering work; no official AGT ID)

**Status:** Implemented and verified against deterministic fakes; present in the working tree, not yet committed.

- Composition root `graph/production.py`: one shared `BaseChatModel` (Groq via `langchain-groq`) and six LangChain structured-output adapters, plus `production_orchestration_lifespan` for MCP connection lifecycle.
- Adapters: Request Analyzer, Supervisor Router and Execution Planner use `with_structured_output(<wire model>)`; the three Specialist Generators, the Conversational Generator and the Response Synthesizer use `method="json_schema", include_raw=False`. All invoke via `ainvoke()`.
- Authenticated ingress: `application/ingress.py` + `ports/identity.py` implement Bearer extraction, identity resolution through a port, `/auth/me` payload mapping, ContextVar binding and guaranteed reset. No HTTP endpoint and no live `/auth/me` client exist.
- Dependency boundaries: canonical MCP schemas (`domain/tool_contract.py`), MCP errors (`ports/mcp.py`) and `SupervisorRoutingError` (`ports/routing.py`); `test_architecture_boundaries.py` enforces the direction.
- Verification: 881 unit tests passed, 1 live MCP stdio smoke test deselected, 900 collected; Ruff and compile checks clean. This does not advance any official AGT status beyond AGT-2.1's partial progress.
- Deferred here: live Groq verification, live Backend verification, and the external RAG adapter.

## Cross-cutting requirements

- Tests for normal, edge, invalid and failure cases.
- Mock Backend/MCP/RAG/LLM in unit tests.
- Authorization and tenant-isolation tests where relevant.
- No secrets in source, prompts, logs or graph state.
- No direct SQL to Backend business tables or RAG tables.
- User reviews and commits.
- Full account-memory extraction/retrieval, summaries and compaction remain deferred until official deliverables are complete.


## Memory Deliverables Mapping

| Milestone | Implementation Files | Test Files | Status |
|---|---|---|---|
| **MEM-1** | `migrations/versions/20261203_02_session_memory.py`, `src/support_agent_orchestrator/ports/memory.py`, `src/support_agent_orchestrator/infrastructure/memory.py`, `src/support_agent_orchestrator/application/session_orchestration.py`, `src/support_agent_orchestrator/application/ingress.py`, `src/support_agent_orchestrator/graph/production.py` | `tests/unit/test_session_orchestration.py`, `tests/unit/test_production_composition.py`, `tests/integration/test_postgres_session_memory_integration.py`, `tests/integration/test_postgres_acceptance_integration.py` | **Complete** |
| **MEM-2A** | `src/support_agent_orchestrator/domain/memory.py`, `src/support_agent_orchestrator/ports/memory.py`, `src/support_agent_orchestrator/infrastructure/memory.py` | `tests/unit/test_session_memory_metadata.py`, `tests/integration/test_postgres_session_memory_integration.py` | **Complete** |
| **MEM-2B / 2B.1** | `src/support_agent_orchestrator/application/context_assembly.py` | `tests/unit/test_context_assembly.py` | **Complete** |
| **MEM-2C** | `src/support_agent_orchestrator/application/session_orchestration.py`, `src/support_agent_orchestrator/graph/production.py` | `tests/unit/test_session_orchestration.py`, `tests/unit/test_production_composition.py` | **Complete** |
| **MEM-3 (Overall)** | See MEM-3A–3D below | See MEM-3A–3D below | **Complete** (audit: **PASS WITH MINOR GAPS**) |
| **MEM-3A** | `src/support_agent_orchestrator/domain/account_memory.py`, `src/support_agent_orchestrator/ports/account_memory.py` | `tests/unit/test_account_memory.py` | **Complete** |
| **MEM-3B** | `migrations/versions/20261207_03_account_preferences.py`, `src/support_agent_orchestrator/infrastructure/account_memory.py` | `tests/integration/test_postgres_account_memory_integration.py` | **Complete** |
| **MEM-3C** | `src/support_agent_orchestrator/application/account_memory.py` | `tests/unit/test_account_memory_service.py` | **Complete** |
| **MEM-3D** | `src/support_agent_orchestrator/application/context_assembly.py`, `src/support_agent_orchestrator/application/session_orchestration.py`, `src/support_agent_orchestrator/domain/input.py`, `src/support_agent_orchestrator/application/prompts.py`, `src/support_agent_orchestrator/ports/agents.py`, `src/support_agent_orchestrator/application/conversational.py`, `src/support_agent_orchestrator/application/specialists.py`, `src/support_agent_orchestrator/application/response_synthesis.py`, `src/support_agent_orchestrator/infrastructure/adapters/conversational_generator.py`, `src/support_agent_orchestrator/infrastructure/adapters/specialist_generator.py`, `src/support_agent_orchestrator/infrastructure/adapters/response_synthesizer.py`, `src/support_agent_orchestrator/graph/workflow.py`, `src/support_agent_orchestrator/graph/production.py` | `tests/unit/test_account_memory_integration.py` | **Complete** |
| **Pre-AGT-3.1 Checkpointing & Recovery Foundation** | `src/support_agent_orchestrator/domain/checkpointing.py`, `src/support_agent_orchestrator/infrastructure/checkpointing.py`, `migrations/versions/20261207_04_execution_recovery.py`, `src/support_agent_orchestrator/infrastructure/acceptance_tables.py`, `src/support_agent_orchestrator/ports/memory.py`, `src/support_agent_orchestrator/infrastructure/memory.py`, `src/support_agent_orchestrator/domain/input.py`, `src/support_agent_orchestrator/application/session_orchestration.py`, `src/support_agent_orchestrator/graph/workflow.py`, `src/support_agent_orchestrator/graph/production.py` | `tests/unit/test_checkpointing.py`, `tests/integration/test_postgres_checkpointing_integration.py` | **Complete** |
| **Orchestrator HTTP API & Backend HTTP Adapters** | `src/support_agent_orchestrator/config/settings.py`, `src/support_agent_orchestrator/infrastructure/adapters/backend_client.py`, `src/support_agent_orchestrator/ports/memory.py`, `src/support_agent_orchestrator/infrastructure/memory.py`, `src/support_agent_orchestrator/application/session_orchestration.py`, `src/support_agent_orchestrator/application/ingress.py`, `src/support_agent_orchestrator/graph/production.py`, `src/support_agent_orchestrator/api/schemas.py`, `src/support_agent_orchestrator/api/app.py` | `tests/unit/test_backend_http_adapters.py`, `tests/unit/test_api_app.py`, `tests/unit/test_hitl_refund_gate.py`, `tests/unit/test_architecture_boundaries.py`, `tests/integration/test_postgres_hitl_refund_integration.py` | **Complete & Security-Remediated** (offline/mocked + `orchestrator_test_db`; live Backend/MCP/Groq unexecuted) |
| **Shared Team Contract v4.1 Orchestrator Migration** | `src/support_agent_orchestrator/config/settings.py`, `src/support_agent_orchestrator/domain/context.py`, `src/support_agent_orchestrator/domain/input.py`, `src/support_agent_orchestrator/domain/checkpointing.py`, `src/support_agent_orchestrator/domain/tool_contract.py`, `src/support_agent_orchestrator/domain/redis_jobs.py`, `src/support_agent_orchestrator/ports/mcp.py`, `src/support_agent_orchestrator/ports/redis.py`, `src/support_agent_orchestrator/application/specialist_executor.py`, `src/support_agent_orchestrator/application/specialists.py`, `src/support_agent_orchestrator/application/prompts.py`, `src/support_agent_orchestrator/application/session_orchestration.py`, `src/support_agent_orchestrator/application/escalation.py`, `src/support_agent_orchestrator/application/worker.py`, `src/support_agent_orchestrator/graph/workflow.py`, `src/support_agent_orchestrator/graph/production.py`, `src/support_agent_orchestrator/worker.py`, `src/support_agent_orchestrator/infrastructure/adapters/mcp_client.py`, `src/support_agent_orchestrator/infrastructure/adapters/mock_mcp.py`, `src/support_agent_orchestrator/infrastructure/adapters/redis_streams.py`, `src/support_agent_orchestrator/infrastructure/adapters/rag_client.py` | `tests/unit/test_v41_migration.py`, `tests/unit/test_tool_contract.py`, `tests/unit/test_mock_mcp.py`, `tests/unit/test_production_mcp_client.py`, `tests/unit/test_specialist_mcp_integration.py`, `tests/unit/test_mcp_error_boundary.py`, `tests/unit/test_mcp_evidence_aggregation_e2e.py`, `tests/unit/test_langchain_specialist_generator.py`, `tests/unit/test_production_llm_e2e.py`, `tests/unit/test_hitl_refund_gate.py`, `tests/unit/test_rbac_refusal.py`, `tests/unit/test_architecture_boundaries.py` | **Implemented & Offline Verified** (`tests/unit` offline; external RAG `/v1/kb/retrieve`, Backend internal refund endpoint, and live Redis/PostgreSQL E2E pending external teams) |
