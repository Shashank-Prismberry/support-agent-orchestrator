# AGT-3.1 — Live End-to-End Verification Plan

**Date:** 2026-12-07  
**Scope:** `support-agent-orchestrator`, `support_ai-backend`, `mcp-server`  
**Verdict:** `PARTIALLY READY — BLOCKERS REMAIN`

---

## 1. Executive Summary

The offline and isolated-PostgreSQL (`orchestrator_test_db`) components of **AGT-3.1 (HITL Refund Gate)** are implemented and verified (958 offline unit tests passing; 31 PostgreSQL integration tests passing). The local Backend (`support_ai_backend` on port `8000`), PostgreSQL (`support_ai_postgres` on port `5433`), and Redis (`support_ai_redis` on port `6379`) containers are running and healthy (`GET /health/ready` → `{"status":"ready"}`).

However, **live end-to-end verification against `support_ai_backend` + `mcp-server` is only partially ready** because:
1. Calling `POST /api/v1/invoices/{invoice_id}/refund` mutates `invoices.refunded_amount` and `invoices.status` in `support_ai_db` (seeded development DB); no disposable `support_ai_test_db` or rollback harness is configured for live Backend refund mutations.
2. `support-agent-orchestrator` does not yet include a live HTTP `IdentityResolver` (`/auth/me`) or HTTP `RefundApprovalClient` (`/approve-refund`) adapter (`httpx` / `fastapi` are not in `pyproject.toml`).
3. Live MCP stdio execution requires `MCP_SERVER_COMMAND` / `MCP_SERVER_ARGS` and matching `JWT_SECRET_KEY` across Orchestrator, MCP, and Backend.

---

## 2. Actual Implementation Call Flow

1. **Ingress (`application/ingress.py`):** `AuthenticatedRequestService.handle_session_turn()` extracts the Bearer JWT (`extract_bearer_token`), resolves `TrustedUserContext` via `IdentityResolver.resolve(token)`, and delegates to `SessionOrchestrationService.handle_turn()`.
2. **Acceptance & Lease (`application/session_orchestration.py`, `infrastructure/acceptance.py`, `infrastructure/memory.py`):** `RequestAcceptanceService.accept()` acquires `pg_advisory_xact_lock`, checks `idempotency_records`, inserts `executions` (`accepted`) + `session_messages` (`human`). `mark_running()` assigns a unique `exec:<uuid4>` `lease_owner` and DB-time `lease_expires_at` (`NOW() + 150s`).
3. **Graph Execution & Interrupt (`graph/workflow.py`, `application/specialists.py`, `application/specialist_executor.py`):**
   - `request_auth_token(auth_token)` binds the JWT in a ContextVar.
   - `OrchestrationGraph.ainvoke()` runs with `thread_id = derive_thread_id(scope)` and `AsyncPostgresSaver` (`orchestrator` schema).
   - **Amount $\le \$100.00$:** `SpecialistTaskDispatcher._execute_mcp_tool()` validates arguments, passes `_check_refund_gate()`, and calls `ProductionMCPClient.call_tool("issue_refund", ..., auth_token=auth_token)` over FastMCP stdio (`_meta={"authorization": "Bearer <JWT>"}`).
   - **Amount $> \$100.00$:** `SpecialistNode._execute_tool_decision()` calls `extract_pending_refund_approval()` and triggers `langgraph.types.interrupt(...)` with non-sensitive `PendingRefundApproval` metadata (`invoice_id`, `amount`, `reason`, `idempotency_key`).
4. **Waiting State & Lease Release (`application/session_orchestration.py`, `infrastructure/memory.py`):** `OrchestrationGraph._build_workflow_result()` returns `disposition="waiting_for_approval"`. `handle_turn()` calls `mark_waiting_for_approval()`, transitioning `executions.status` to `waiting_for_approval` and releasing `lease_owner = NULL, lease_expires_at = NULL`.
5. **Backend Approval (`support_ai-backend/app/api/v1/invoices.py`):** Admin calls `POST /api/v1/invoices/{invoice_id}/approve-refund` with `{"amount": "..."}`. Backend verifies `refund.issue` permission, org scope, and remaining balance, mints `approval_token = f"{expires_at}.{user_id}.{hmac_sha256}"` (15-min TTL), and records `AuditLog(action="refund.approve")`.
6. **Resume & Execution (`application/ingress.py`, `application/session_orchestration.py`, `graph/workflow.py`):**
   - `AuthenticatedRequestService.submit_refund_decision()` → `SessionOrchestrationService.submit_refund_decision()` atomically calls `claim_waiting_for_approval()` (`waiting_for_approval -> running`, new `approval:<uuid4>` `lease_owner`).
   - **Rejected:** `request_approval_token(None)` + `OrchestrationGraph.aresume(thread_id=..., resume_value={"decision": "rejected"})` returns refusal `AIMessage` without calling `issue_refund`.
   - **Approved:** `request_auth_token(auth_token)` + `request_approval_token(approval_token)` + `OrchestrationGraph.aresume(thread_id=..., resume_value={"decision": "approved"})` re-enters `SpecialistNode` → `SpecialistTaskDispatcher` injects `approval_token` + quantized `amount` (`0.01`) into `issue_refund` MCP call → `complete_turn(..., lease_owner=claim_owner)`.

---

## 3. Backend and MCP API Contracts Verified from Source

- **Backend `POST /api/v1/invoices/{invoice_id}/approve-refund`** (`support_ai-backend/app/api/v1/invoices.py`, `app/schemas/billing.py`):
  - Auth: `require_permission("refund.issue")`, org-scoped (`Invoice.org_id == current_user.org_id`).
  - Request: `ApproveRefundRequest(amount: Decimal > 0.00)`.
  - Response: `ApproveRefundResponse(invoice_id, amount, approval_token, expires_at)`.
- **Backend `POST /api/v1/invoices/{invoice_id}/refund`** (`support_ai-backend/app/api/v1/invoices.py`, `app/schemas/billing.py`):
  - Auth: `require_permission("refund.issue")`, org-scoped, `SELECT ... FOR UPDATE` on `Invoice`.
  - Request: `RefundRequest(amount: Decimal > 0.00, reason: str[3..500], idempotency_key: str[8..128], approval_token: Optional[str])`.
  - Defense-in-depth: Idempotency check FIRST (Redis + `AuditLog`), balance check, and for `amount > 100.00`: validates `approval_token` format, expiry, HMAC-SHA256 signature (`invoice.id:payload.amount:org_id:approver_uuid:expires_at`), and single-use (`AuditLog` `approval_signature` check).
- **MCP `issue_refund`** (`mcp-server/tools/tickets.py`, `mcp-server/services/ticket_service.py`):
  - Enforces `refund.issue` permission from `_meta.authorization` JWT and delegates to `POST /api/v1/invoices/{invoice_id}/refund`.

---

## 4. Environment Readiness Assessment

- **Running & Healthy:** `support_ai_postgres` (`localhost:5433`), `support_ai_backend` (`localhost:8000`, `GET /health/ready` → `{"status":"ready"}`), `support_ai_redis` (`localhost:6379`).
- **Orchestrator Isolated DB:** `orchestrator_test_db` is provisioned at Alembic revision `20261207_04` with LangGraph checkpoint tables in `orchestrator` schema.
- **Missing / Blockers:**
  1. No disposable `support_ai_test_db` for live Backend refund mutations (running live refunds against `support_ai_db` mutates seeded invoices).
  2. No live HTTP `IdentityResolver` (`/auth/me`) or HTTP `RefundApprovalClient` (`/approve-refund`) in `support-agent-orchestrator`.
  3. `MCP_SERVER_COMMAND` / `MCP_SERVER_ARGS` and `JWT_SECRET_KEY` must be configured in the live test runner.

---

## 5. Test Scenario Matrix

| Scenario | Identity / Permissions | Service Path | Expected HTTP / MCP Outcome | Expected DB State | Safe in Current Env? |
|---|---|---|---|---|---|
| Refund `$50.00` | Alice (`Org_Admin`, `*`) | Orchestrator → MCP → Backend `/refund` | `200 OK`; no interrupt | `invoice.refunded_amount += 50`; `executions=completed` | **Unsafe on `support_ai_db`** (mutates seeded invoice); use disposable Backend DB |
| Refund `$100.00` | Alice (`Org_Admin`) | Orchestrator → MCP → Backend `/refund` | `200 OK`; no interrupt | `invoice.refunded_amount += 100`; `executions=completed` | **Unsafe on `support_ai_db`**; use disposable Backend DB |
| Refund `$100.01` | Alice (`Org_Admin`) | Orchestrator `interrupt()` | `waiting_for_approval`; no MCP call | `executions=waiting_for_approval`, `lease_owner=NULL`; checkpoint saved | **Safe** (no Backend mutation; uses `orchestrator_test_db` + fake/scripted LLM) |
| High-value rejected | Alice (`Org_Admin`) | `submit_refund_decision("rejected")` | Refusal `AIMessage`; no MCP call | `executions=completed`; no Backend refund | **Safe** (uses `orchestrator_test_db`) |
| High-value approved | Alice (`Org_Admin`) | `/approve-refund` → `submit_refund_decision("approved")` → MCP → `/refund` | `200 OK` on both; 1 refund | `AuditLog` has `refund.approve` + `refund.issue`; `executions=completed` | **Unsafe on `support_ai_db`**; requires disposable Backend DB |
| Invalid approval token | Alice (`Org_Admin`) | `submit_refund_decision("approved", "bad.tok.sig")` → MCP → `/refund` | Backend `403 FORBIDDEN` | No invoice mutation; execution marked `failed` | **Safe on disposable Backend DB** (read-only failure, no mutation) |
| Expired approval token | Alice (`Org_Admin`) | Expired `expires_at` → MCP → `/refund` | Backend `403 FORBIDDEN` (`"Approval token has expired"`) | No invoice mutation | **Safe on disposable Backend DB** |
| Replayed approval token | Alice (`Org_Admin`) | Reuse consumed token with new `idempotency_key` | Backend `403 FORBIDDEN` (`"Approval token has already been consumed"`) | Second refund blocked | **Requires disposable Backend DB** (first call mutates) |
| Concurrent approvals | Alice (`Org_Admin`) | `asyncio.gather` on `submit_refund_decision` | 1 succeeds; 1 raises `ExecutionTransitionError` | Exactly 1 `issue_refund` call | **Safe** (verified on `orchestrator_test_db` with mock MCP) |
| Duplicate refund request | Alice (`Org_Admin`) | Same `idempotency_key` replayed | Backend `200 OK` cached replay | `refunded_amount` incremented once | **Requires disposable Backend DB** |
| Cross-tenant approval | Dave (`Org_Admin`, Org B) on Org A invoice | `POST /invoices/{org_a_inv}/approve-refund` | Backend `404 NOT_FOUND` | No `AuditLog` or token | **Safe** (no mutation; read-only denial) |
| Unauthorized approver | Charlie (`End_Customer`) | `POST /invoices/{id}/approve-refund` | Backend `403 FORBIDDEN` | No `AuditLog` or token | **Safe** (no mutation; read-only denial) |
| Crash/retry around execution | Alice (`Org_Admin`) | Crash after `claim_waiting_for_approval` / stale worker | `StaleLeaseError` on stale worker; Backend idempotency prevents double refund | At most 1 refund; single AI message | **Safe** (Orchestrator side verified on `orchestrator_test_db`) |

---

## 6. Safe Test Data & Identity Requirements

- Use only `docs/CONTRACTS.md` §1 identities (`Alice` Org A `Org_Admin`, `Dave` Org B `Org_Admin`, `Charlie` Org A `End_Customer`).
- Never use production customer data or modify seeded records in `support_ai_db` without a disposable DB/snapshot.
- Synthetic `idempotency_key` values must be >= 8 chars and uniquely prefixed per test run (e.g., `hitl-test-<uuid>`).

---

## 7. Verification Invocation Commands (Offline / Isolated Verified)

```bash
# Offline AGT-3.1 unit suite
.venv/bin/python -m pytest tests/unit/test_hitl_refund_gate.py -v

# Isolated PostgreSQL HITL & Checkpointing suites (against orchestrator_test_db)
TEST_DATABASE_URL="postgresql+asyncpg://orchestrator_user:<pw>@localhost:5433/orchestrator_test_db" \
  .venv/bin/python -m pytest \
  tests/integration/test_postgres_hitl_refund_integration.py \
  tests/integration/test_postgres_checkpointing_integration.py -v
```

---

## 8. Safety Boundaries & Mocked vs. Live Split

- **Must remain mocked or run on a disposable Backend DB:** Any test that executes `POST /api/v1/invoices/{invoice_id}/refund` with valid approval/amount (since it permanently increments `invoices.refunded_amount` and writes `AuditLog`).
- **Safe against running local Backend (read-only/rejection):** `GET /health/ready`, `POST /approve-refund` negative tests (Charlie `403`, Dave `404`), and Orchestrator `waiting_for_approval` / rejection tests against `orchestrator_test_db`.

---

## 9. Evidence & Pass/Fail Criteria

- **Pass:** Low-value ($\le \$100$) executes once; high-value ($> \$100$) interrupts with `waiting_for_approval` and `lease_owner=NULL`; `approve-refund` + `submit_refund_decision("approved")` executes `issue_refund` once and marks `completed`; replay/expired/invalid/cross-tenant/unauthorized attempts return `403`/`404` with zero invoice mutation; zero tokens in checkpoints or logs.

---

## 10. Known Gaps, Blockers, & Recommendations

1. **Disposable Backend Test DB:** Provision a disposable `support_ai_test_db` (or transactional rollback fixture) before running live mutating `/refund` E2E tests.
2. **Live HTTP Adapters in Orchestrator:** Implement `HttpIdentityResolver` (`/auth/me`) and `HttpRefundApprovalClient` (`/approve-refund`) in `support-agent-orchestrator` when HTTP ingress (`api/`) is authorized.
3. **Bob `refund.issue` Note:** `support_ai-backend/docs/HANDOFF.md` lists `refund.issue` on seeded `Bob` (`Support_Agent`), whereas `docs/CONTRACTS.md` §6 specifies `Org_Admin` (`Alice`) for HITL approval. Verify intended RBAC policy with Backend owner before live RBAC/AGT-3.2 testing.
