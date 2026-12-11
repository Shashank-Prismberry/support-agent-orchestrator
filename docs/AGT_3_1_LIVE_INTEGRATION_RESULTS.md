# AGT-3.1 — Controlled Live Integration Verification Results

**Date:** 2026-12-07  
**Primary Repository:** `support-agent-orchestrator`  
**Related Services:** `support_ai-backend` (`http://localhost:8000/api/v1`), `mcp-server` (stdio), PostgreSQL (`localhost:5433`, `orchestrator_test_db`), Redis (`localhost:6379`)  
**Verdict:** **`LIVE INTEGRATION VERIFIED — REFUND EXECUTION NOT TESTED`**

> [!NOTE]
> All Backend HTTP calls (`/health/ready`, `/auth/login`, `/auth/me`, `/tickets/*`), MCP stdio tool discovery and read-only tool calls, FastAPI endpoints, and PostgreSQL persistence (`orchestrator_test_db`) were executed against the **real** running services. To prevent uncontrolled Groq inference and avoid business mutations, deterministic LLM test doubles (`_Analyzer`, `_Router`, `_Planner`, `_Gen`) were used for model decisions, and live `issue_refund` / `approve-refund` execution was **not** performed.

---

## 1. Environment Readiness

| Component | Status | Observed Details |
|---|---|---|
| Docker `support_ai_postgres` | **Healthy** | `0.0.0.0:5433->5432/tcp` |
| Docker `support_ai_backend` | **Healthy** | `0.0.0.0:8000->8000/tcp`, `GET /health/ready` -> `200 {"status":"ready"}` |
| Docker `support_ai_redis` | **Healthy** | `0.0.0.0:6379->6379/tcp` |
| `Settings.backend_base_url` | **Ready** | `http://localhost:8000/api/v1`, timeout `10.0s` |
| `JWT_SECRET_KEY` / `JWT_ALGORITHM` | **Consistent** | `HS256`; Backend and `mcp-server` defaults aligned (`sha256[:8]=36a5a4ec`) |
| `MCP_SERVER_COMMAND` / `MCP_SERVER_ARGS` | **Env Note** | Not set in `.env`; supplied in process env (`/home/shashank/customer-support-ai/mcp-server/.venv/bin/python`, `server.py`) |
| `orchestrator_db` vs `orchestrator_test_db` | **Env Note** | `orchestrator_db` is at Alembic `20261203_02` (8 tables, missing `account_preferences` and lease columns). `orchestrator_test_db` is at `20261207_04` (9 tables) and was used for this verification without running migrations. |

---

## 2. Backend Identity Resolution (`HttpIdentityResolver`)

| Scenario | Status | Evidence |
|---|---|---|
| Backend `/health/ready` | `PASS` | `GET http://127.0.0.1:8000/health/ready` -> `200 {"status":"ready"}` |
| Alice (`alice@orga.com`) `/auth/me` | `PASS` | `id=aaaaaaa1-...`, `org_id=11111111-...`, `role=Org_Admin`, `permissions=('*',)` |
| Bob (`bob@orga.com`) `/auth/me` | `PASS` | `id=bbbbbbb1-...`, `org_id=11111111-...`, `role=Support_Agent`, `permissions` includes `refund.issue` |
| Charlie (`charlie@customer.com`) `/auth/me` | `PASS` | `id=ccccccc1-...`, `org_id=11111111-...`, `role=End_Customer`, no `refund.issue` |
| Dave (`dave@orgb.com`) `/auth/me` | `PASS` | `id=ddddddd2-...`, `org_id=22222222-...`, `role=Org_Admin`, `permissions=('*',)` |
| Invalid JWT rejection | `PASS` | Raised `AuthenticationRequiredError` (`Invalid or expired authentication token`) |
| Malformed credential rejection | `PASS` | Raised `AuthenticationRequiredError` (`A Bearer credential is required`) |
| Backend unavailability mapping | `PASS` | Unreachable port `127.0.0.1:59999` raised `BackendUnavailableError` (maps to HTTP `503`) |

---

## 3. Orchestrator Startup & Health (`uvicorn`)

Started via `.venv/bin/python -m uvicorn support_agent_orchestrator.api.app:app --host 127.0.0.1 --port 8001` (with `DATABASE_URL` pointing to `orchestrator_test_db` and `MCP_SERVER_COMMAND`/`MCP_SERVER_ARGS` set in process env):

| Scenario | Status | Evidence |
|---|---|---|
| Startup & production lifespan | `PASS` | Opened `ProductionMCPClient` (`ListToolsRequest`), `AsyncPostgresSaver` (`setup=False`), `httpx.AsyncClient`, and `ChatModelFactory`; `Application startup complete.` |
| `GET /health/live` | `PASS` | `200 {"status": "alive"}` with generated UUIDv4 `X-Request-ID` |
| `GET /health/ready` | `PASS` | `200 {"status": "ready"}` (verifies `request_service`, SQLAlchemy `SELECT 1`, and checkpointer pool `SELECT 1`) |
| Graceful shutdown | `PASS` | `SIGTERM` -> `Application shutdown complete.` -> `Finished server process` |

---

## 4. Authenticated Session Ingress (`POST /api/v1/sessions/turns`)

*(Real FastAPI routes + real Backend `/auth/me` + real `orchestrator_test_db` + real `ProductionMCPClient`; deterministic LLM doubles.)*

| Scenario | Status | Evidence |
|---|---|---|
| Missing Bearer token | `PASS` | `401 UNAUTHORIZED` |
| Invalid JWT | `PASS` | `401 UNAUTHORIZED` |
| Charlie authenticated turn + MCP call | `PASS` | `200 executed`, `execution_id=4d82d111-6e3f-4741-9c43-26c27b5be33c` |
| Idempotency replay (`r1`, same payload) | `PASS` | `200 replayed`, same `execution_id=4d82d111-6e3f-4741-9c43-26c27b5be33c`, no duplicate execution |
| Cross-tenant isolation (Dave, same `conv_id`/`req_id`) | `PASS` | `200 executed`, separate `ORG_B` `execution_id=025cd11c-d9e8-4f4e-9582-0def9f8c027c` |

---

## 5. Actual MCP Integration (`ProductionMCPClient` + stdio `mcp-server`)

| Scenario | Status | Evidence |
|---|---|---|
| Connection & tool discovery | `PASS` | Discovered `['get_ticket_details', 'search_tickets', 'create_ticket', 'update_ticket_status', 'add_internal_note', 'issue_refund', 'check_health', 'check_liveness', 'check_readiness']` |
| `get_ticket_details` (Alice, Org A ticket `769a2504-...`) | `PASS` | `success=True`, `is_error=False`, returned `id=769a2504-7c6c-5950-88f9-6382cfeafd12` |
| `search_tickets` (Alice, query `"Copilot"`) | `PASS` | `success=True`, `is_error=False` |
| Invalid JWT forwarding (`_meta.authorization`) | `PASS` | `success=False`, `is_error=True`, `code=UNAUTHORIZED` |
| Cross-tenant read (Alice reading Org B `ddddddd3-...`) | `PASS` | `success=False`, `is_error=True`, `code=NOT_FOUND` (`Ticket not found`) |
| Charlie `End_Customer` read via Orchestrator | `PASS` | Backend returned `404 Not Found` (`ticket.read:own`); Orchestrator returned safe message without leaking record |
| Mutating MCP tools (`create_ticket`, `update_ticket_status`, `add_internal_note`, `issue_refund`) | `NOT EXECUTED — SAFETY BLOCKED` | Prohibited by Section 11 safety constraints |

---

## 6. HITL Interruption (`POST /api/v1/sessions/turns`, `$250.00`)

| Scenario | Status | Evidence |
|---|---|---|
| High-value refund interrupts cleanly | `PASS` | `200`, `outcome=waiting_for_approval`, `disposition=waiting_for_approval`, `execution_id=0c7830ee-...` (see DB below) |
| Pending approval metadata | `PASS` | `{'invoice_id': '769a2504-7c6c-5950-88f9-6382cfeafd12', 'amount': '250.00', 'reason': 'Live HITL interrupt verification', 'idempotency_key': 'live-hitl-6e389497'}` (no `approval_token`) |
| `executions` row state while waiting | `PASS` | `org_id=11111111-...`, `user_id=ccccccc1-...`, `status=waiting_for_approval`, `lease_owner=None`, `lease_expires_at=None` |
| Checkpoint persisted & secret-free | `PASS` | `orchestrator.checkpoints` scanned (`5` rows, `secret_hits=0`: no `Bearer`, `approval_token`, or `hmac`) |
| `issue_refund` not called | `PASS` | Zero `issue_refund` calls occurred |

---

## 7. HITL Rejection (`POST /api/v1/executions/{execution_id}/refund-decision`)

| Scenario | Status | Evidence |
|---|---|---|
| Bob (`Support_Agent`, `refund.issue`) rejects Charlie's execution | `PASS` | `200`, `outcome=executed`, `response_text="The refund request was rejected and will not be processed."` |
| Owner thread & persistence preserved | `PASS` | Resumed Charlie's `thread_id`; final `executions.status=completed`, `lease_owner=None`, `msgs=2` under Charlie's `user_id` |
| Zero approval token / zero refund mutation | `PASS` | No Backend `/approve-refund` or MCP `issue_refund` call occurred |

---

## 8. Cross-User Approval Authorization

| Scenario | Status | Evidence |
|---|---|---|
| Charlie (`End_Customer`, no `refund.issue`) submits `approved` | `PASS` | `403 FORBIDDEN` |
| Charlie (`End_Customer`, no `refund.issue`) submits `rejected` | `PASS` | `403 FORBIDDEN` |
| Dave (`ORG_B`, cross-tenant `Org_Admin`) submits `approved` | `PASS` | `409 CONFLICT` (execution invisible across orgs) |
| Authorized `approved` decision triggering `issue_refund` | `NOT EXECUTED — SAFETY BLOCKED` | Prohibited by Section 11 (no disposable `support_ai_test_db`; would mutate real Backend invoice/audit state) |

---

## 9. Execution Status & Tenant Isolation (`GET /api/v1/executions/{execution_id}`)

| Scenario | Status | Evidence |
|---|---|---|
| Owner (Charlie) status lookup | `PASS` | `200`, `status=completed` |
| Cross-tenant (Dave) status lookup | `PASS` | `404 NOT_FOUND` |
| Unauthenticated status lookup | `PASS` | `401 UNAUTHORIZED` |
| Unknown `execution_id` lookup | `PASS` | `404 NOT_FOUND` |
| Removed public `/recover` endpoint | `PASS` | Not called (removed in security remediation) |

---

## 10. Database Persistence Evidence (Read-Only `orchestrator_test_db`)

- **MCP ticket lookup turn:** `execution_id=4d82d111-6e3f-4741-9c43-26c27b5be33c` (`ORG_A`, `CHARLIE_ID`), replayed identically on duplicate `r1`.
- **Cross-tenant Dave turn:** `execution_id=025cd11c-d9e8-4f4e-9582-0def9f8c027c` (`ORG_B`, `DAVE_ID`).
- **HITL interrupt -> rejection:**
  - While waiting: `org_id=11111111-1111-1111-1111-111111111111`, `user_id=ccccccc1-1111-1111-1111-111111111111`, `status=waiting_for_approval`, `lease_owner=None`, `lease_expires_at=None`.
  - After Bob's rejection: `status=completed`, `lease_owner=None`, `checkpoints=5` (for Charlie's `thread_id`), `session_messages=2` (for Charlie's `user_id` & `conversation_id`), `secret_hits=0`.

---

## 11. Failures, Blockers & Environment Notes

1. **`orchestrator_db` migration lag (Operational Note):** `orchestrator_db` is currently at Alembic `20261203_02`, whereas `20261207_03` (`account_preferences`) and `20261207_04` (`lease_owner`, `lease_expires_at`, `updated_at`) are required by the current Orchestrator. Run `alembic upgrade head` on `orchestrator_db` before serving live traffic against it.
2. **`.env` MCP configuration (Operational Note):** `MCP_SERVER_COMMAND` and `MCP_SERVER_ARGS` are not present in `.env` and must be configured in the runtime environment for `uvicorn`.
3. **Live Refund Execution Blocker:** A disposable `support_ai_test_db` is not yet provisioned for `support_ai-backend`, blocking safe end-to-end verification of `POST /invoices/{id}/approve-refund` + MCP `issue_refund` + `POST /invoices/{id}/refund`.

---

## 12. Tests Not Executed for Safety Reasons

- `POST /api/v1/executions/{execution_id}/refund-decision` with `decision="approved"` -> `NOT EXECUTED — SAFETY BLOCKED`
- MCP `issue_refund` -> `NOT EXECUTED — SAFETY BLOCKED`
- MCP `create_ticket`, `update_ticket_status`, `add_internal_note` -> `NOT EXECUTED — SAFETY BLOCKED`
- Live Groq LLM inference -> `NOT EXECUTED — SAFETY BLOCKED` (deterministic doubles used instead)
