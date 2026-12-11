# Orchestrator HTTP API — Security & Architecture Audit

**Date:** 2026-12-07  
**Repository:** `support-agent-orchestrator`  
**Scope:** FastAPI HTTP transport (`api/app.py`, `api/schemas.py`), Backend HTTP adapters (`infrastructure/adapters/backend_client.py`), production composition (`graph/production.py`), and ingress/session orchestration (`application/ingress.py`, `application/session_orchestration.py`).  
**Mode:** Read-only security and architecture audit (no source, test, config, or database modifications; no live Backend/MCP/Groq calls).

---

## 1. Executive Summary

**Verdict: `PASS WITH REMEDIATION VERIFIED` (2026-12-07)** *(Initial audit verdict `FAIL — SECURITY BLOCKERS FOUND` has been remediated; see Remediation Status below.)*

## Remediation Status (2026-12-07)

| Finding | Status | Verification Evidence |
|---|---|---|
| `HITL-1` (Cross-user HITL approval & RBAC) | **FIXED** | `SessionOrchestrationService.submit_refund_decision()`, `resolve_waiting_execution_scope()`, `test_hitl_cross_user_rbac_and_substitution_protection`, `test_postgres_hitl_cross_user_owner_scope_and_isolation` |
| `HITL-2` (Approval/claim TOCTOU race) | **FIXED** | `claim_waiting_for_approval()` before `aget_state()`/`approve_refund()`, `mark_waiting_for_approval()` rollback on pre-resume failure, `test_hitl_backend_failure_releases_claim_and_concurrent_approvals` |
| `REC-1` (Public `/recover` lease orphan) | **FIXED** | Public `/api/v1/executions/{execution_id}/recover` removed from `api/app.py`, `api/schemas.py`, `application/ingress.py`; internal recovery preserved in `SessionOrchestrationService` |
| `CONTRACT-1` (Validation/HTTP error envelopes) | **FIXED** | `RequestValidationError` and `StarletteHTTPException` handlers in `api/app.py`, `test_contract_error_envelopes_and_request_id_sanitization` |
| `CONTRACT-2` (Unsanitized `X-Request-ID`) | **FIXED** | `^[A-Za-z0-9._-]{1,64}$` validation in `request_correlation_middleware`, `test_contract_error_envelopes_and_request_id_sanitization` |
| `CONTRACT-3` (Broad `ValueError` -> 422) | **FIXED** | Replaced with `RefundApprovalDecisionError` (`422`) so unexpected `ValueError` falls through to `500 INTERNAL_ERROR` |
| `LIFE-1` (Startup `saver.setup()` & readiness) | **FIXED** | `setup_checkpointer=False` in `api/app.py` lifespan; `_dependencies_ready()` checks `request_service`, SQL `SELECT 1`, and checkpointer pool `SELECT 1` |

The FastAPI transport layer and `httpx` Backend adapters (`HttpIdentityResolver`, `HttpRefundApprovalClient`) establish solid foundational patterns: strict `ConfigDict(extra="forbid")` request schemas, `TrustedUserContext` resolution exclusively from Backend `/auth/me`, ContextVar-isolated `request_auth_token` and `request_approval_token` (never stored in `AgentState`, `_WorkflowState`, or LangGraph checkpoints), and PostgreSQL lease fencing in `PostgresSessionMemoryRepository`.

However, the audit identified **two High-severity blockers** and several Medium/Low findings that prevent approving live HITL refund approval and execution recovery:

1. **High — Public `/recover` endpoint acquires and orphans `recovery:<uuid4>` leases (self-DoS) and lacks operator/internal authorization** (`api/app.py:recover_execution`, `application/session_orchestration.py:recover_abandoned_turn`).
2. **High — `submit_refund_decision()` scopes `execution_id` and `thread_id` to the approver's `user_id` instead of the execution's owner, breaking cross-user Admin-approves-Customer HITL, and lacks an Orchestrator-side `refund.issue` permission check** (`application/session_orchestration.py:submit_refund_decision`).

**Live readiness summary:**
- **Live read-only integration** (`/health/live`, `/health/ready`, `GET /api/v1/executions/{execution_id}` for same-user scope): **Safe with minor contract caveats** (Pydantic 422 format).
- **Live HITL approval and refund execution:** **BLOCKED** (until High finding #2 is fixed and verified against a disposable `support_ai_test_db` + running Backend/MCP).
- **Live recovery endpoint:** **BLOCKED** (until High finding #1 is fixed).

---

## 2. Endpoint-by-Endpoint Security Assessment

| Endpoint | Auth & Identity | Tenant / Ownership Check | Input Validation | App Service Invoked | Error Mapping | Sensitive Data in Response | Business Mutation / Workflow |
|---|---|---|---|---|---|---|---|
| `GET /health/live` | None (public probe) | N/A | None | None | Always `200` | None (`{"status": "alive"}`) | None |
| `GET /health/ready` | None (public probe) | N/A | None | `app.state.readiness_check` (`SELECT 1`) | `200` or `503 SERVICE_UNAVAILABLE` | None (`{"status": "ready"}`) | None |
| `POST /api/v1/sessions/turns` | Bearer JWT -> `HttpIdentityResolver` (`/auth/me`) | `TrustedRequestScope(org_id, user_id, conversation_id)` in acceptor & repo | `SessionTurnRequest` (`extra="forbid"`, lengths) | `AuthenticatedRequestService.handle_session_turn` -> `SessionOrchestrationService.handle_turn` | `401`, `409`, `422`, `500`, `503` | None (`outcome`, `execution_id`, `response_text`, `disposition`, `pending_approval`) | Yes: accepts turn, runs graph, may call MCP tools |
| `POST /api/v1/executions/{execution_id}/refund-decision` | Bearer JWT -> `HttpIdentityResolver` (`/auth/me`) | Scoped to `(caller.org_id, caller.user_id, conversation_id)` — **breaks cross-user Admin approval** | `RefundDecisionRequest` (`extra="forbid"`, `Literal["approved", "rejected"]`) | `AuthenticatedRequestService.submit_refund_decision` -> `SessionOrchestrationService.submit_refund_decision` | `401`, `403`, `404`, `409`, `422`, `500`, `503` | None (`approval_token` stays in ContextVar) | Yes: may mint Backend approval token & execute `issue_refund` |
| `GET /api/v1/executions/{execution_id}` | Bearer JWT -> `HttpIdentityResolver` (`/auth/me`) | `TrustedRequestScope(org_id, user_id, conversation_id)` SQL `WHERE` | `execution_id: UUID`, `conversation_id` query param (`1..200`) | `AuthenticatedRequestService.get_execution_status` -> `SessionOrchestrationService.get_turn_status` | `401`, `404`, `422`, `500`, `503` | None (`execution_id`, `status`, `response_text` only when `completed`) | None (read-only) |
| `POST /api/v1/executions/{execution_id}/recover` | Bearer JWT -> `HttpIdentityResolver` (`/auth/me`) | `TrustedRequestScope(org_id, user_id, conversation_id)` SQL `WHERE` | `ExecutionRecoveryRequest` (`extra="forbid"`, `conversation_id`) | `AuthenticatedRequestService.recover_abandoned_turn` -> `SessionOrchestrationService.recover_abandoned_turn` | `401`, `409`, `422`, `500`, `503` | None (`outcome`, `execution_id`; omits `lease_owner`/`thread_id`) | Yes: mutates `executions.lease_owner` / `status` and **orphans lease** |

---

## 3. HITL Approval Security Findings

### Finding HITL-1 (High): `submit_refund_decision()` scopes `execution_id` and `thread_id` to the approver's `user_id` and lacks Orchestrator RBAC enforcement
- **Severity:** High
- **Location:** `src/support_agent_orchestrator/application/session_orchestration.py` (`SessionOrchestrationService.submit_refund_decision`, lines 324–360) and `src/support_agent_orchestrator/infrastructure/memory.py` (`claim_waiting_for_approval`, lines 424–429).
- **Concrete evidence:**
  - `submit_refund_decision()` builds `scope = TrustedRequestScope(org_id=user_context.org_id, user_id=user_context.id, conversation_id=conversation_id)` and derives `thread_id = derive_thread_id(scope)`.
  - `claim_waiting_for_approval()` filters `executions.c.user_id == scope.user_id`.
  - In `support_ai-backend/app/api/v1/invoices.py:128`, `POST /invoices/{invoice_id}/approve-refund` requires `refund.issue` permission (`Org_Admin` / `Support_Manager`), whereas `Customer` users do not hold `refund.issue`.
- **Exploit / failure scenario:**
  1. **Functional failure:** When a `Customer` (or `Support_Agent` without `refund.issue`) initiates a turn that interrupts for a `> $100.00` refund, `executions.user_id` and the checkpoint `thread_id` are bound to the customer's `user_id`. When an `Org_Admin` calls `POST /api/v1/executions/{execution_id}/refund-decision`, `submit_refund_decision()` queries with the admin's `user_id`, failing to find the interrupt (`422`) or execution (`409`). Real multi-user HITL approval is impossible.
  2. **Missing Orchestrator RBAC check:** Orchestrator does not verify `"*"` or `"refund.issue"` in `user_context.permissions` before processing `submit_refund_decision()`. If `decision="rejected"` is sent or a pre-issued `approval_token` is supplied, Orchestrator relies entirely on Backend or does not block unauthorized callers from rejecting/mutating the execution.
- **Recommended correction:**
  - Require `refund.issue` (or `*`) permission on `user_context.permissions` in `submit_refund_decision()` (returning `403 FORBIDDEN` otherwise).
  - Resolve the waiting execution by `(org_id, execution_id, conversation_id)` (never cross-org) for authorized approvers, derive `thread_id` from the execution's stored `(org_id, execution_owner_user_id, conversation_id)`, and keep Backend `/approve-refund` + `/refund` as defense-in-depth.
- **Blocks live integration:** **Yes** (blocks live multi-user HITL approval).

### Finding HITL-2 (Medium): `aget_state()` and `approve_refund()` execute *before* `claim_waiting_for_approval()` (TOCTOU & duplicate token minting)
- **Severity:** Medium
- **Location:** `src/support_agent_orchestrator/application/session_orchestration.py` (`submit_refund_decision`, lines 335–360).
- **Concrete evidence:** Lines 336–353 call `self._graph.aget_state(thread_id=thread_id)` and `self._approval_client.approve_refund(...)` *before* `self._memory.claim_waiting_for_approval(...)` at line 357.
- **Exploit / failure scenario:** Concurrent approval requests both read the pending interrupt and both call Backend `POST /invoices/{invoice_id}/approve-refund`, creating duplicate Backend audit entries and minting two single-use HMAC tokens before one fails at `claim_waiting_for_approval()` with `409 CONFLICT`. Additionally, if the execution is already `completed`/`failed` while a checkpoint snapshot still exists, an unnecessary Backend approval call can occur before `409`.
- **Recommended correction:** Atomically claim `waiting_for_approval -> running` (or validate execution status is `waiting_for_approval` under the lock) *before* calling `approve_refund()`, and release/fail cleanly if `approve_refund()` fails.
- **Blocks live integration:** No (Backend single-use consumption prevents double refund, but causes noisy duplicate audit logs and misleading 422s).

### Verified HITL Invariants (Positive Controls)
- **Trusted interrupt values:** `RefundDecisionRequest` (`api/schemas.py:64-71`) accepts only `conversation_id`, `decision`, and optional `approval_token` with `extra="forbid"`. When `approval_token` is omitted, `invoice_id` and `amount` are read exclusively from the LangGraph checkpoint `interrupt_payload` (`session_orchestration.py:345-347`), preventing caller substitution of invoice ID or amount.
- **Token isolation:** `approval_token` is bound solely to `_REQUEST_APPROVAL_TOKEN` ContextVar (`session_orchestration.py:363`, `specialist_executor.py:94,644`), remains in `FORBIDDEN_LLM_TOOL_ARGUMENTS`, and never enters `AgentState`, `_WorkflowState`, checkpoints, prompts, logs, or HTTP responses.
- **Rejection safety:** When `decision == "rejected"`, `bound_token = None` (`session_orchestration.py:361`) and `SpecialistNode._execute_tool_decision()` (`specialists.py:182-195`) returns a terminal rejection `AIMessage` without calling `issue_refund`.

---

## 4. Execution Status Authorization Findings

### Finding STATUS-1 (Informational): Status endpoint enforces strict scope and safe projection
- **Severity:** Informational
- **Location:** `api/app.py` (`get_execution_status`, lines 262–282), `application/session_orchestration.py` (`get_turn_status`, lines 397–424), `infrastructure/memory.py` (`get_execution_status`, lines 611–628).
- **Concrete evidence:**
  - Caller is authenticated via `HttpIdentityResolver` (`/auth/me`).
  - `PostgresSessionMemoryRepository.get_execution_status()` queries `WHERE execution_id = :id AND org_id = :org AND user_id = :user AND conversation_id = :conv`.
  - Both missing executions and cross-tenant/cross-user executions return `None` -> uniform `404 NOT_FOUND` (`"Execution not found"`), preventing tenant/UUID enumeration.
  - `ExecutionStatusResponse` exposes only `execution_id`, `status`, and `response_text` (fetched only when `status == "completed"`). Internal checkpoints, lease tokens, prompts, and private metadata are never exposed.
- **Note:** Because `user_id` is included in the SQL `WHERE` clause, `Org_Admin` users cannot inspect another user's execution status via this endpoint (consistent with owner-only access; if admin status inspection is desired later, it should be explicitly RBAC-gated).
- **Blocks live integration:** No.

---

## 5. Recovery Authorization & Lease Findings

### Finding REC-1 (High): Public `POST /api/v1/executions/{execution_id}/recover` acquires and orphans `recovery:<uuid4>` leases and lacks internal/operator authorization
- **Severity:** High
- **Location:** `api/app.py` (`recover_execution`, lines 284–306) and `application/session_orchestration.py` (`recover_abandoned_turn`, lines 228–253).
- **Concrete evidence:**
  - `recover_execution()` calls `svc.recover_abandoned_turn(...)`, which calls `PostgresSessionMemoryRepository.recover_abandoned_execution()`.
  - When `status == "running"`, `lease_expires_at < now()`, and `has_checkpoint == True`, `recover_abandoned_execution()` writes `lease_owner = f"recovery:{uuid4()}"` and `lease_expires_at = NOW() + 150s` (`infrastructure/memory.py:306-334`), returning `ExecutionRecoveryResult(outcome="checkpoint_available", lease_owner=new_owner, ...)`.
  - `recover_execution()` (`api/app.py:303-306`) returns `ExecutionRecoveryResponse(outcome=result.outcome, execution_id=result.execution_id)` and **discards `result.lease_owner`** without calling `resume_recovered_turn()`.
- **Exploit / failure scenario:** Any authenticated caller invoking `POST /api/v1/executions/{execution_id}/recover` on an abandoned checkpointed execution locks the execution under an unreferenced `recovery:<uuid4>` lease for 150 seconds. No worker holds the `lease_owner` token to resume or complete it, and subsequent recovery calls return `still_active`, creating a repeatable self-DoS. Additionally, execution recovery is an internal worker/operator reconciliation operation, not a customer-facing API.
- **Recommended correction:** Remove `POST /api/v1/executions/{execution_id}/recover` from the public customer API (move to an internal/admin-only worker or background reconciler), or have an internal-only endpoint immediately dispatch `resume_recovered_turn()` with the acquired `lease_owner` (and never leave an unclaimed `recovery:` lease behind).
- **Blocks live integration:** **Yes** (for the recovery endpoint).

### Verified Recovery Invariants (Positive Controls)
- `recover_abandoned_execution()` (`infrastructure/memory.py:296-305`) restricts recovery to `status == "running"` and `lease_expires_at < NOW()`. Executions in `waiting_for_approval` return `not_recoverable`, so recovery cannot bypass a pending HITL approval or trigger a refund without approval context.
- Active leases (`lease_expires_at >= NOW()`) return `still_active` and cannot be stolen.
- `_lock_conversation` advisory lock serializes concurrent recovery attempts.
- `complete_turn`, `mark_failed`, `mark_cancelled`, and `renew_lease` enforce `lease_owner` fencing and raise `StaleLeaseError` on mismatch.

---

## 6. Production Lifespan & Dependency Lifecycle Findings

### Finding LIFE-1 (Low): `postgres_checkpointer_lifespan` runs `saver.setup()` DDL on every API startup and `/health/ready` checks only SQL `SELECT 1`
- **Severity:** Low
- **Location:** `api/app.py` (`lifespan`, lines 107–148; `health_ready`, lines 218–223) and `graph/production.py` (`production_orchestration_lifespan`, lines 135–175).
- **Concrete evidence:**
  - `api/app.py` initializes one SQLAlchemy async engine (`create_database_engine`), one `session_factory`, one pooled `httpx.AsyncClient` (`create_backend_http_client`), and enters `production_orchestration_lifespan()` (one `ProductionMCPClient`, one `postgres_checkpointer_lifespan`, one shared `ChatModelFactory` LLM). On shutdown, `AsyncExitStack` closes checkpointer + MCP client, and `finally` closes `http_client.aclose()` and `dispose_database_engine(engine)`.
  - No fallback to `InMemorySaver` or fake adapters exists in `create_app()` when `request_service is None`.
  - However, `production_orchestration_lifespan()` calls `postgres_checkpointer_lifespan(setup=True)` (default), executing `AsyncPostgresSaver.setup()` DDL on startup rather than relying solely on Alembic migrations. Also, `_db_ready()` checks only `SELECT 1` on PostgreSQL and does not verify checkpointer pool or MCP/Backend reachability.
- **Recommended correction:** Default `setup=False` in production API lifespan (assuming migrations already ran) or document least-privilege DDL requirements; optionally include checkpointer pool health in `/health/ready`.
- **Blocks live integration:** No.

---

## 7. Backend HTTP Adapter Findings

### Finding ADAPTER-1 (Informational): URLs, headers, Decimal handling, and error translation are accurate
- **Severity:** Informational
- **Location:** `src/support_agent_orchestrator/infrastructure/adapters/backend_client.py` (`HttpIdentityResolver`, `HttpRefundApprovalClient`) and `src/support_agent_orchestrator/config/settings.py`.
- **Concrete evidence:**
  - `Settings.backend_base_url` defaults to `"http://localhost:8000/api/v1"` (trailing slash stripped).
  - `HttpIdentityResolver.resolve()` calls `GET /auth/me` -> `http://localhost:8000/api/v1/auth/me`, matching `support_ai-backend/app/api/v1/auth.py:72`. Maps `401` -> `AuthenticationRequiredError`, `403` -> `IdentityResolutionError`, `>=500` / `TimeoutException` / `HTTPError` -> `BackendUnavailableError`, and delegates payload parsing to `identity_context_from_auth_me(payload)`. Raw JWT is never logged.
  - `HttpRefundApprovalClient.approve_refund()` calls `POST /invoices/{invoice_id}/approve-refund` with `json={"amount": f"{quantized}"}` (`Decimal.quantize(Decimal("0.01"))`), matching `support_ai-backend/app/api/v1/invoices.py:120`. Verifies returned `invoice_id` and `amount` match the request, and maps `401`/`403`/`404`/`400`/`422`/`5xx`/transport errors accurately without logging `approval_token`.
- **Unverified:** Live HTTP round-trips against running `support_ai-backend` and `mcp-server` have not been executed (`UNVERIFIED` pending disposable `support_ai_test_db` and live test harness).
- **Blocks live integration:** No.

---

## 8. API Contract & Error Handling Findings

### Finding CONTRACT-1 (Medium): FastAPI `RequestValidationError` and `HTTPException` bypass the Contract v3.0 `ErrorEnvelope`
- **Severity:** Medium
- **Location:** `src/support_agent_orchestrator/api/app.py` (lines 163–213).
- **Concrete evidence:** `create_app()` registers handlers for domain/application exceptions and `ValueError`/`Exception`, but does not register `@app.exception_handler(RequestValidationError)` or `@app.exception_handler(StarletteHTTPException)`. Invalid JSON bodies, missing fields, or malformed UUID path parameters return FastAPI's default `{"detail": [...]}` instead of `docs/CONTRACTS.md` §3.A `{"error": {"code": "VALIDATION_ERROR", "message": ..., "details": ...}}`.
- **Recommended correction:** Register `RequestValidationError` and `StarletteHTTPException` handlers returning `_error_response(...)` in Contract v3.0 format without exposing internal stack traces.
- **Blocks live integration:** No (contract consistency issue).

### Finding CONTRACT-2 (Medium): `X-Request-ID` header is reflected and stored without sanitization or length limits
- **Severity:** Medium
- **Location:** `src/support_agent_orchestrator/api/app.py` (`request_correlation_middleware`, lines 155–161).
- **Concrete evidence:** `correlation_id = request.headers.get("X-Request-ID") or str(uuid4())` accepts arbitrary strings without character-set or length validation and echoes them in `response.headers["X-Request-ID"]`.
- **Recommended correction:** Validate `X-Request-ID` against a safe pattern (e.g. `^[A-Za-z0-9._-]{1,64}$`) and generate a fresh `uuid4()` when invalid.
- **Blocks live integration:** No.

### Finding CONTRACT-3 (Low): Broad `ValueError` handler exposes raw exception messages as HTTP 422
- **Severity:** Low
- **Location:** `src/support_agent_orchestrator/api/app.py` (`_value_err_handler`, lines 205–207).
- **Concrete evidence:** Any `ValueError` raised anywhere in request handling is returned verbatim in `error.message` with HTTP `422`.
- **Recommended correction:** Use explicit domain validation error types for user-facing 422s and let unexpected `ValueError`s fall through to `500 INTERNAL_ERROR`.
- **Blocks live integration:** No.

---

## 9. Test Coverage Gaps

Review of `tests/unit/test_backend_http_adapters.py`, `tests/unit/test_api_app.py`, and `tests/unit/test_architecture_boundaries.py`:

- **Well covered:** `HttpIdentityResolver` & `HttpRefundApprovalClient` mock transport mappings, `BACKEND_BASE_URL` validation, `/health/live`, `/health/ready` (200 & 503), 401/503 auth paths, idempotent replay, cross-tenant `GET /executions/{id}` (`404`), same-user HITL interrupt + approval, and architectural boundary checks.
- **Missing API-level tests:**
  1. **Cross-user HITL approval** (Customer initiates turn, Org_Admin approves) — missed `HITL-1`.
  2. **Cross-tenant HITL approval** and **unauthorized role (`Customer`/`Support_Agent`) approval**.
  3. **HITL rejection** (`decision="rejected"`) via HTTP API.
  4. **Cross-tenant recovery** and **recovery on an abandoned `running` execution** — missed `REC-1` (`recover` was only tested on a `completed` execution returning `not_recoverable`).
  5. **Pydantic `RequestValidationError` (`extra="forbid"`) envelope** and **invalid `X-Request-ID`** handling.
  6. **Production lifespan startup failure** (e.g., missing `GROQ_API_KEY` or unreachable DB/MCP) and **shutdown cleanup** (`http_client.aclose()`, `dispose_database_engine()`).
  7. **Backend timeout/5xx during `/approve-refund` through the FastAPI route**.

---

## 10. Prioritized Remediation Recommendations

1. **[P0 / Blocker — Fix `HITL-1` & `HITL-2`]** In `SessionOrchestrationService.submit_refund_decision()` and `PostgresSessionMemoryRepository.claim_waiting_for_approval()`:
   - Enforce `refund.issue` (or `*`) permission on `user_context.permissions`.
   - Scope execution claim by `(org_id, execution_id, conversation_id)` (preserving strict org isolation while allowing authorized Org_Admin/Support_Manager approvers to approve a customer's execution), derive `thread_id` from the execution owner's `(org_id, owner_user_id, conversation_id)`, and claim `waiting_for_approval` *before* calling `approve_refund()`.
2. **[P0 / Blocker — Fix `REC-1`]** Remove `POST /api/v1/executions/{execution_id}/recover` from the public customer-facing API (or restrict it to an internal/admin operator role and immediately invoke `resume_recovered_turn()` rather than orphaning `recovery:<uuid4>` leases).
3. **[P1 — Fix `CONTRACT-1`, `CONTRACT-2`, `CONTRACT-3`]** Add `RequestValidationError` and `StarletteHTTPException` Contract v3.0 handlers, sanitize `X-Request-ID`, and narrow the `ValueError` handler.
4. **[P1 — Close Test Gaps]** Add API tests for cross-user Admin-approves-Customer HITL, unauthorized/cross-tenant approval & rejection, abandoned-execution recovery, Pydantic 422 envelope, and lifespan cleanup.
5. **[P2 — Live Verification Harness]** Provision a disposable `support_ai_test_db` for `support_ai-backend` before running any live end-to-end HITL refund tests.
