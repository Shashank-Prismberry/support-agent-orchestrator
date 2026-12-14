# Multi-Tenant B2B Customer Support AI — Shared Team Contract (v4.1 — Phase-0 Locked)
**Maintainer:** Tarun Saini (Backend & Database)  
**Stakeholders:** Pulkit Singla (MCP), Akshit Chandel (RAG), Shashank Pathania (LangGraph)

> **v4.1 Architecture Rule (API Gateway + Redis Streams/SSE + Direct `app_user` RLS DB + Hybrid REST Refunds):**  
> - **`agentic-backend`** is the **API Gateway, Auth/RBAC Authority, Redis Stream Producer / SSE Relay, and System of Record** for migrations (`DATABASE_ADMIN_URL`), Auth/Users/Roles, Audit Logs, and Financial HITL Refunds (`billing_service.py`).  
> - **Zero Raw JWTs in Redis:** User bearer tokens (`jwt_token`) MUST NEVER be placed into Redis Streams, Redis keys, LLM prompts, or `orchestrator_db`. Downstream workers receive only pre-resolved `context` for read/drafting operations.  
> - **Direct Non-Superuser DB Access (`app_user`):** Both **MCP (`cp-mcp_service`)** and **RAG (`cp-rag_service`)** connect directly to AWS RDS `support_ai_db` (`public` schema, `?ssl=require`) as non-superuser **`app_user`** (`NO BYPASSRLS`). `FORCE ROW LEVEL SECURITY` is enabled on all tenant tables; every transaction MUST execute `SELECT set_config('app.current_org_id', :org_id, true);` and enforce app-layer RBAC (`permissions`, `authorized_kb_tiers`, `customer_id`).  
> - **Hybrid Financial Exception & Live Authorization:** High-risk financial mutations (`approve-refund`, `issue_refund`) MUST execute on `agentic-backend` with **live** permission/active-status re-verification at execution time—never trusting stale queued context.  
> - **Orchestrator Isolation:** **LangGraph (`cp-agent_orchestrator`)** owns `orchestrator_db` (`orchestrator` schema, `orchestrator_user`) for checkpoints and consumes jobs from Redis Streams (`stream:chat_jobs`), publishing sequenced events to `chat:history:{job_id}`, `chat:events:{job_id}`, and `job:result:{job_id}`.  
> - **RDS Connection Pool Budget:** Each DB-connected service (`agentic-backend`, `cp-mcp_service`, `cp-rag_service`) MUST cap its pool (`DB_POOL_SIZE=5`, `DB_MAX_OVERFLOW=5`) so concurrent services do not exhaust AWS RDS `max_connections`.

---

## 1. Fixed Test Identities & Deterministic UUIDs

All unit tests, local mocks, and integration suites across all 4 repositories MUST use these deterministic identities:

| Identity | User ID (`sub`) | Customer ID | Org ID | Org Name | Seeded Role | Email |
|---|---|---|---|---|---|---|
| **Alice** | `aaaaaaa1-1111-1111-1111-111111111111` | `null` | `11111111-1111-1111-1111-111111111111` | Org A | `Org_Admin` | `alice@orga.com` |
| **Bob** | `bbbbbbb1-1111-1111-1111-111111111111` | `null` | `11111111-1111-1111-1111-111111111111` | Org A | `Support_Agent` | `bob@orga.com` |
| **Charlie** | `ccccccc1-1111-1111-1111-111111111111` | `ccccccc2-2222-2222-2222-222222222222` | `11111111-1111-1111-1111-111111111111` | Org A | `End_Customer` | `charlie@customer.com` |
| **Dave** | `ddddddd2-2222-2222-2222-222222222222` | `null` | `22222222-2222-2222-2222-222222222222` | Org B | `Org_Admin` | `dave@orgb.com` |
| **Eve** | `eeeeeee1-1111-1111-1111-111111111111` | `eeeeeee2-2222-2222-2222-222222222222` | `22222222-2222-2222-2222-222222222222` | Org B | `End_Customer` | `eve@customer-b.com` |

---

## 2. JWT Authentication, Lean Token & Revocation Semantics

### A. Environment Configuration & Token Hygiene
- **Signing Key:** `JWT_SECRET_KEY` resides exclusively in `agentic-backend` (no other service decodes user JWTs or stores raw bearer tokens).
- **Pinned Algorithm:** `agentic-backend` strictly pins `algorithms=["HS256"]` when calling `jwt.decode()`.
- **Access Token TTL:** `JWT_ACCESS_TOKEN_EXPIRE_MINUTES = 60`.
- **Redis & Log Hygiene:** Raw JWT tokens MUST NEVER be pushed into Redis (`stream:chat_jobs`, `chat:job:*`, `chat:history:*`), logged by any service, or saved in `orchestrator_db`.

### B. Lean JWT Claims Structure
```json
{
  "sub": "aaaaaaa1-1111-1111-1111-111111111111",
  "user_id": "aaaaaaa1-1111-1111-1111-111111111111",
  "exp": 1893456000,
  "iat": 1732440000,
  "iss": "support-ai-backend",
  "aud": "support-ai-services"
}
```

### C. Enqueue Context vs. Live Execution Authorization (Issue 2 Resolution)
1. **Gateway Resolution (`agentic-backend`):** Authenticates the caller's JWT via Redis cache-aside (`cache:user:{user_id}`, TTL `300s`) / PostgreSQL (`GET /api/v1/auth/me` for Dashboard clients).
2. **Immediate Cache Invalidation vs. Enqueued Work:** Modifying a role, permissions, or `users.is_active` immediately deletes `cache:user:{user_id}` (`Immediate Cache Invalidation`). All **new** HTTP/gateway requests and disabled-user checks (`401 UNAUTHORIZED`) reflect the change immediately. However, **already-enqueued** jobs in `stream:chat_jobs` retain their enqueue-time `context` snapshot solely for that turn's read and ticket-drafting operations.
3. **Which Permission Set Wins? (Two-Tier Rule):**
   - **Read & Ticket-Drafting Tools (MCP/RAG):** May use the enqueue-time `context` snapshot for the active in-flight turn.
   - **High-Risk & Financial Mutations (`approve-refund`, `issue_refund`, `roles`, `users`):** MUST ALWAYS re-evaluate **live** `users.is_active` and current `role_permissions` in `agentic-backend` at **execution time**—never trusting a queued `context` snapshot.
4. **Context Schema (`GET /api/v1/auth/me` & Job `context`):**
```json
{
  "id": "aaaaaaa1-1111-1111-1111-111111111111",
  "user_id": "aaaaaaa1-1111-1111-1111-111111111111",
  "email": "alice@orga.com",
  "full_name": "Alice Admin",
  "org_id": "11111111-1111-1111-1111-111111111111",
  "customer_id": null,
  "role": "Org_Admin",
  "permissions": ["*"],
  "authorized_kb_tiers": ["public", "internal_staff", "admin_only"]
}
```

---

## 3. Standardized Error Response & Service Availability

### A. Error Envelope
All HTTP endpoints and MCP tool error payloads return this JSON envelope:
```json
{
  "error": {
    "code": "FORBIDDEN",
    "message": "Only Org_Admin users can execute refunds.",
    "details": null
  }
}
```

### B. Canonical Error Codes (Issue 5 Resolution)
- `BAD_REQUEST` (HTTP 400): Business-rule violation (e.g., refund exceeds remaining balance, non-positive amount).
- `REQUIRES_APPROVAL` (HTTP 400 subcode): Refund exceeds `$100.00` HITL threshold and requires an Admin `approval_token`.
- `UNAUTHORIZED` (HTTP 401): Missing, invalid, expired JWT, or disabled user (`is_active = FALSE`).
- `FORBIDDEN` (HTTP 403): Authenticated, but lacking permission or invalid/replayed HITL approval token.
- `NOT_FOUND` (HTTP 404): Resource missing OR cross-tenant/unauthorized query (`org_id` mismatch).
- `CONFLICT` (HTTP 409): Duplicate resource or invalid ticket status transition.
- `VALIDATION_ERROR` (HTTP 422): Malformed JSON, missing fields, or invalid types.
- `INTERNAL_ERROR` (HTTP 500): Unhandled server or orchestrator worker failure.
- `SERVICE_UNAVAILABLE` (HTTP 503): Database or Redis unreachable.

### C. Liveness vs. Readiness Probes
- **`GET /health/live`**: Process liveness check (`{"status": "alive"}`).
- **`GET /health/ready`**: Dependency readiness check (verifies database pool & Redis). Returns `200 OK` (`{"status": "ready"}`) or `503 SERVICE_UNAVAILABLE`.

---

## 4. Dynamic RBAC, Seeded Role Matrix & RLS Policies

### A. Canonical Permission Catalog
Code authorization checks **permissions, never role names**:
- `ticket.read:own` / `ticket.read:org`
- `ticket.write:own` / `ticket.write:org`
- `ticket.status:update`
- `ticket.note:read` / `ticket.note:write`
- `refund.issue` / `refund.approve` (separated: `Support_Agent` has `refund.issue` only; `Org_Admin` `*` has `refund.approve`)
- `kb.read:public` / `kb.read:internal_staff` / `kb.read:admin_only`
- `role.manage`
- `*` (Full administrative wildcard)

### B. Dynamic RBAC Relational Schema (3NF)
1. `permissions`: Canonical catalog of system actions.
2. `roles`: Dynamic roles defined per organization tenant.
3. `role_permissions`: Composite primary key junction table mapping Many-to-Many assignments.

### C. Exact Seeded Test Role-to-Permission Mapping (Issue 6 Resolution)
Exact mappings seeded by `app/scripts/seed.py` for Org A (`Alice`, `Bob`, `Charlie`) and Org B (`Dave`, `Eve`):

| Seeded Role | Test Users | Exact Permissions in `role_permissions` | Authorized KB Tiers |
|---|---|---|---|
| **`Org_Admin`** (`is_system=TRUE`) | Alice, Dave | `["*"]` | `["public", "internal_staff", "admin_only"]` |
| **`Support_Agent`** (`is_system=TRUE`) | Bob | `["ticket.read:org", "ticket.write:org", "ticket.status:update", "ticket.note:read", "ticket.note:write", "refund.issue", "kb.read:public", "kb.read:internal_staff"]` | `["public", "internal_staff"]` |
| **`End_Customer`** (`is_system=TRUE`) | Charlie, Eve | `["ticket.read:own", "ticket.write:own", "kb.read:public"]` | `["public"]` |

*(Production onboarding creates one initial `super-admin` role with `["*"]`; Org Admins manage custom roles via `/api/v1/roles`.)*

### D. PostgreSQL Row-Level Security (RLS) Policy Contract (Issue 8 Resolution)
Implemented in `migrations/versions/b71e33cfa5d2_enable_rls_tenant_policies.py`:
- **Role Privileges:** `app_user` is a non-superuser (`NO BYPASSRLS`), granted `USAGE` on `public` and `ALL PRIVILEGES` on tables/sequences.
- **8 Tenant-Scoped RLS Tables (`ENABLE` + `FORCE ROW LEVEL SECURITY`):**
  1. Domain tables (`customers`, `tickets`, `ticket_messages`, `ticket_notes`, `invoices`, `audit_logs`, `knowledge_base_articles`):
     ```sql
     CREATE POLICY tenant_isolation_policy ON <table>
     FOR ALL
     USING (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid)
     WITH CHECK (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);
     ```
  2. `roles` table:
     ```sql
     CREATE POLICY role_tenant_isolation_policy ON roles
     FOR ALL
     USING (
         is_system = TRUE
         OR org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid
     )
     WITH CHECK (org_id = NULLIF(current_setting('app.current_org_id', true), '')::uuid);
     ```
- **Fail-Closed & Pool Safety:** When `app.current_org_id` is unset or empty, `NULLIF(..., '')::uuid` evaluates to `NULL`, returning `0` rows on `SELECT` and blocking `INSERT`/`UPDATE`. Every service MUST use transaction-local `SELECT set_config('app.current_org_id', :org_id, true);` (`is_local = true`), which PostgreSQL automatically clears at `COMMIT`/`ROLLBACK` before returning the connection to the pool.

---

## 5. Async Chat Gateway — Redis Streams, Reliability & SSE Replay

### A. Redis Infrastructure Security & Persistence
- Redis MUST run on a private VPC/Docker network (never publicly exposed) with AOF persistence enabled (`appendonly yes`) for stream/history durability across restarts.
- No raw `jwt_token` or passwords are stored in Redis Streams or `chat:history:*`.

### B. Gateway Endpoints (`agentic-backend`)
1. **`POST /api/v1/chat`** (Requires `Authorization: Bearer <token>`):
   - Validates JWT, checks `mode` authorization (`"customer"` allowed for all; `"copilot"` restricted to staff with `ticket.read:org` / `ticket.write:org` / `*`, `403` for customers), verifies optional `ticket_id` belongs to caller (`org_id` + `customer_id` for customers), stores ownership metadata `chat:job:{job_id}` (`{org_id, user_id, thread_id, mode}`, TTL `3600s`), pushes job to `stream:chat_jobs` via `XADD`, and returns `202 Accepted`:
     ```json
     {
       "job_id": "uuid",
       "thread_id": "uuid",
       "mode": "customer",
       "stream_url": "/api/v1/chat/{job_id}/stream"
     }
     ```
2. **`GET /api/v1/chat/{job_id}/stream`** (Requires `Authorization: Bearer <token>`, `text/event-stream`):
   - Supports optional reconnection cursor via `Last-Event-ID` HTTP header or `?last_seq=<int>` query parameter (defaults to `0`).
   - Enforces caller + tenant ownership via `chat:job:{job_id}` (`404 NOT_FOUND` on mismatch).
   - **Race-Free Replay + Live Tail Order:**
     1. Subscribe to Redis Pub/Sub `chat:events:{job_id}`.
     2. Replay all events with `seq > last_seq` from Redis List `chat:history:{job_id}` (or fallback to `job:result:{job_id}`), emitting SSE frames with `id: <seq>`. If a terminal event (`done` or `error`) was replayed, close immediately.
     3. Tail live messages from `chat:events:{job_id}`, skipping any `seq <= seen_max_seq` to prevent duplicates, until `done` or `error`.

### C. Redis Stream Producer, Consumer Recovery & DLQ (Issue 4 Resolution)
- **Stream Key:** `stream:chat_jobs` | **Consumer Group:** `orchestrator_workers` | **Dead-Letter Stream:** `stream:chat_jobs:dlq`
- **Stream Entry (`payload` JSON field — ZERO `jwt_token`):**
  ```json
  {
    "job_id": "uuid",
    "thread_id": "uuid",
    "ticket_id": "uuid-or-null",
    "mode": "customer | copilot",
    "message": "Where is my refund for invoice #104?",
    "context": {
      "user_id": "uuid",
      "org_id": "uuid",
      "customer_id": "uuid-or-null",
      "role": "End_Customer",
      "permissions": ["ticket.read:own", "ticket.write:own", "kb.read:public"],
      "authorized_kb_tiers": ["public"],
      "mode": "customer | copilot"
    },
    "created_at": "ISO-8601 string"
  }
  ```
- **Idempotency, Leases, Retries & DLQ Rules (Mandatory for `cp-agent_orchestrator`):**
  1. **Job-Level Lease & Heartbeat Renewal:** Before running the graph, worker acquires `SET job:lock:{job_id} <worker_id> NX EX 120` AND checks `job:result:{job_id}` / `orchestrator_db` execution state. If `job:result:{job_id}` already exists, worker calls `XACK` immediately without re-executing. Long-running jobs MUST renew the lease every `30s` (`EXPIRE` only when lock value == `<worker_id>`) and release atomically via Lua check-and-delete on exit.
  2. **Operation-Level Idempotency for Mutating MCP Tools:** A job lock alone does not prevent duplicate DB writes if a worker crashes *after* an MCP SQL commit and *before* writing `job:result:{job_id}`. Every mutating MCP tool (`create_ticket`, `add_internal_note`, `add_ticket_message`, `update_ticket_status`) MUST accept/derive an `idempotency_key` (e.g., `f"{job_id}:{tool_call_id}"`) backed by Redis (`SET mcp:idemp:{idempotency_key} <result_json> NX EX 86400`) or DB uniqueness so redelivered jobs return the original record without duplicating rows.
  3. **PEL Recovery (`XAUTOCLAIM`):** A background sweeper reclaims pending entries idle `> 60,000 ms` via `XAUTOCLAIM stream:chat_jobs orchestrator_workers <worker_id> 60000 0-0`.
  4. **Retry Limit & Dead-Letter Queue:** If `delivery_count > 3`, worker atomically emits a terminal `error` event (`INTERNAL_ERROR`), copies the entry to `stream:chat_jobs:dlq`, and calls `XACK` on `stream:chat_jobs`.
  5. **Ack Order:** `XACK` is called ONLY after atomically persisting and publishing the terminal event.

### D. Atomic Sequenced Event Envelope (Issue 3 Resolution)
For every event emitted during a job, `cp-agent_orchestrator` assigns a monotonic `seq` (`1, 2, 3, ...`) and executes the following **atomically** in a single Redis `MULTI/EXEC` transaction (or Lua `EVAL` script) so history persistence, terminal state, and live Pub/Sub never diverge on worker crash:
1. `RPUSH chat:history:{job_id} <json>`
2. `EXPIRE chat:history:{job_id} 3600`
3. If `type` in `{"done", "error"}`: `SET job:result:{job_id} <json> EX 3600` (**mandatory**)
4. `PUBLISH chat:events:{job_id} <json>`

**Event Schema:**
```json
{
  "seq": 1,
  "type": "status | token | tool_call | hitl_required | done | error",
  "data": {}
}
```
- `status`: `{"step": "retrieving_kb"}`
- `token`: `{"text": "Your refund..."}`
- `tool_call`: `{"tool": "get_ticket_details", "status": "completed"}`
- `hitl_required`: `{"invoice_id": "uuid", "amount": "250.00", "reason": "string", "idempotency_key": "string", "thread_id": "uuid", "message": "Refund exceeds $100.00 and requires Org_Admin approval."}` (Note: `hitl_required` pauses/awaits Admin UI action and stays retained in `chat:history:{job_id}` if the client disconnects.)
- `done`: `{"thread_id": "uuid", "reply": "full final response", "escalated_ticket_id": "uuid-or-null"}`
- `error`: `{"code": "INTERNAL_ERROR", "message": "string"}`

---

## 6. Akshit (RAG) — Direct `app_user` DB Access (`knowledge_base_articles`)

**Owned Table:** `knowledge_base_articles` (Schema owned by `agentic-backend` Alembic migrations; `FORCE ROW LEVEL SECURITY` active).
- **Vector Specification:** `sentence-transformers/all-MiniLM-L6-v2`, **384** dimensions, unit-normalized vectors, exact cosine distance (`<=>`) for MVP corpus.
- **Direct DB Connection Rule (`app_user`):** `cp-rag_service` connects directly to `support_ai_db` as non-superuser **`app_user`** (`?ssl=require`, `DB_POOL_SIZE=5`, `DB_MAX_OVERFLOW=5`).
- **Mandatory RLS + RBAC Contract:**
  1. Every read or write transaction MUST begin with `SELECT set_config('app.current_org_id', :org_id, true);`.
  2. **Retrieval (`retrieve_kb`):**
     - Queries `knowledge_base_articles` filtering `WHERE access_level = ANY(:authorized_kb_tiers)` (from `context.authorized_kb_tiers`).
     - Supports `min_similarity` (`(1.0 - (embedding <=> :vec)) >= :min_similarity`) and `sibling_window` (`0..3`, expanding `[chunk_index - w, chunk_index + w]` within the same `document_id` and `authorized_kb_tiers`).
     - Optional neural cross-encoder reranking runs in-process inside `cp-rag_service`.
  3. **Ingestion:**
     - Requires `"role.manage"` or `"*"` in `context.permissions` (`FORBIDDEN` otherwise).
     - Inserts 1–100 chunks atomically per transaction with `org_id = context.org_id`.

---

## 7. Pulkit & Shashank — MCP Tools (Direct `app_user` SQL + Direct Admin REST Refunds)

**Connection Rule:** `cp-mcp_service` connects directly to AWS RDS `support_ai_db` as non-superuser **`app_user`** (`?ssl=require`, `DB_POOL_SIZE=5`, `DB_MAX_OVERFLOW=5`). Every tool transaction MUST execute `SELECT set_config('app.current_org_id', :org_id, true);` AND enforce `context.permissions` + `context.customer_id` in Python.

### 1. `get_ticket_details` (Direct `app_user` SQL)
- **Tables:** `tickets`, `ticket_messages`
- **Permissions:** `ticket.read:org` or `*` sees any org ticket; `ticket.read:own` MUST enforce `WHERE customer_id = :context_customer_id`. Non-owned/cross-tenant returns `NOT_FOUND`.

### 2. `search_tickets` (Direct `app_user` SQL)
- **Table:** `tickets` (`ILIKE` on `title` & `description`, optional `status`, `priority`, `category`, `limit`, `offset`).
- **Permissions:** `ticket.read:org` sees org tickets; `ticket.read:own` MUST enforce `AND customer_id = :context_customer_id`.

### 3. `create_ticket` (Direct `app_user` SQL — Escalation-Only)
- **Trigger Rule (Escalation-Only):** Routine chats resolved by `cp-agent_orchestrator` via RAG/MCP stay inside `orchestrator_db` and MUST NOT create rows in `tickets`. `create_ticket` is called **only** when the AI fails to resolve the issue (or needs human takeover), or via the REST ticket form.
- **Tables:** `tickets` (and `ticket_messages` for transcript handoff)
- **Inputs:** `title: str`, `description: str`, `category: str`, `priority: Optional[str] = "medium"`, `channel: Optional[str] = "chat"`, `product_name: Optional[str] = None`, `customer_id: Optional[UUID] = None`, `assigned_agent_id: Optional[UUID] = None`
- **Rules:**
  - `End_Customer` (`ticket.write:own`): MUST bind `customer_id = context.customer_id`; ignore any supplied `customer_id`.
  - Staff (`ticket.write:org` or `*`): `customer_id` is required (`VALIDATION_ERROR` if omitted) and MUST exist in `customers` within `org_id` (`NOT_FOUND` otherwise).
  - **Defaults & Context Handoff:** Inserts with `status = 'open'` and `assigned_agent_id = NULL` (unassigned open queue). On AI escalation, Orchestrator MUST put an issue summary in `description` and copy prior dialogue turns into `ticket_messages` via `add_ticket_message`.

### 4. `update_ticket_status` (Direct `app_user` SQL)
- **Table:** `tickets`
- **Inputs:** `ticket_id: UUID`, `status: str` (`open | in_progress | resolved | closed`), `resolution: Optional[str] = None`
- **State Machine & Permissions:**
  - Staff (`ticket.status:update` or `*`): `open -> in_progress | resolved | closed`, `in_progress -> resolved | closed | open`, `resolved -> closed | in_progress`, `closed -> in_progress` (`CONFLICT` on invalid transition).
  - `End_Customer` (`ticket.write:own` on own ticket): **Allowed ONLY** `resolved -> closed`; all other transitions return `FORBIDDEN`.

### 5. `get_internal_notes` (Direct `app_user` SQL — Issue 7 Resolution)
- **Table:** `ticket_notes` (and `GET /api/v1/tickets/{ticket_id}/notes` on `agentic-backend`)
- **Permissions:** Requires `ticket.note:read` or `*`. `End_Customer` -> `FORBIDDEN`. Returns notes ordered by `created_at ASC` (`NOT_FOUND` if ticket is missing or cross-tenant).

### 6. `add_internal_note` (Direct `app_user` SQL)
- **Table:** `ticket_notes` (`POST /api/v1/tickets/{ticket_id}/notes` on `agentic-backend`)
- **Permissions:** Requires `ticket.note:write` or `*`. `End_Customer` -> `FORBIDDEN`. Inserts with `author_id = context.user_id`.

### 7. `add_ticket_message` (Direct `app_user` SQL)
- **Table:** `ticket_messages`
- **Inputs:** `ticket_id: UUID`, `body: str`, `sender_type: str` (`'customer' | 'support_agent' | 'ai_agent' | 'system'`)
- **Rules:** `End_Customer` may post only `'customer'` on own tickets; Staff/Orchestrator posts `'ai_agent'` (`sender_id = null`), `'support_agent'` (`sender_id = context.user_id`), or `'system'`.

### 8. `issue_refund` & Complete HITL Decision Workflow (Backend-Only Financial Authority)
Financial mutations NEVER bypass `app/services/billing_service.py`, and all financial routes bypass Redis user-cache (`require_permission_live` against PostgreSQL):
- **Permission Separation & Separation of Duties:**
  - `refund.approve` (`Org_Admin` `*`) is required for `/approve-refund` and `/reject-refund`. `Support_Agent` (`Bob`) has `refund.issue` only and receives `403 FORBIDDEN` on approval/rejection routes.
  - Non-wildcard actors cannot approve and execute their own refund, and `requested_by == approver_id` is always rejected (`403 FORBIDDEN`).
- **HITL Refund (`> $100.00`) — Single-Use Approval/Rejection & Orchestrator Resume:**
  1. Orchestrator/MCP detects `amount > 100.00`, pauses in `orchestrator_db`, and emits `hitl_required` (`invoice_id`, `amount`, `reason`, `idempotency_key`, `thread_id`, `execution_id`, `mode`) on `chat:events:{job_id}`.
  2. Alice (`Org_Admin`) approves (`POST /api/v1/invoices/{invoice_id}/approve-refund`) or rejects (`POST /api/v1/invoices/{invoice_id}/reject-refund`) using her live JWT. Backend commits the `AuditLog` (`refund.approve` / `refund.reject`) and single-use execution lock (`hitl:decision:{org_id}:{execution_id|job_id}`) FIRST (`409 CONFLICT` on duplicate decision), then dispatches the decision payload (`decision_id`, `decision`, `job_id`, `execution_id`, `thread_id`, `mode`, `approval_token`) to Redis Stream `stream:hitl_decisions` (and HMAC-signed `POST {ORCHESTRATOR_INTERNAL_URL}/internal/hitl/decision` if configured).
  3. Refund execution runs either via `POST /api/v1/invoices/{invoice_id}/refund` (Admin/Staff live JWT) or `POST /api/v1/internal/invoices/{invoice_id}/refund` (`actor_id` + `org_id` verified live in PostgreSQL).
- **Internal Service-to-Service HMAC-SHA256 Signing (Zero Raw Secrets on the Wire):**
  - Both `/api/v1/internal/*` (inbound from `mcp-service` / `agent-orchestrator`) and `/internal/hitl/decision` (outbound from `agentic-backend`) authenticate with 3 headers:
    - `X-Service-Id`: `"mcp-service"` | `"agent-orchestrator"` | `"agentic-backend"`
    - `X-Timestamp`: Unix epoch seconds (`abs(now - ts) <= 60s`)
    - `X-Service-Signature`: `HMAC_SHA256(INTERNAL_SERVICE_KEY, f"{service_id}:{timestamp}:{method}:{path}:{sha256(raw_body)}")` (single-use within 120s via Redis replay guard).
  - Reverse proxies / Next.js edge MUST block `/api/v1/internal/*` from external public traffic.

---

## 8. `v3.1 -> v4.1` Migration Assessment & Rollout Order

### A. Migration Assessment Matrix
| Component / Requirement | Classification | Action Required |
|---|---|---|
| Deterministic Test UUIDs, Lean JWT Claims, RBAC Catalog | **Already Compliant** | No code changes in `agentic-backend`. |
| PostgreSQL 8-Table RLS (`app_user`, `FORCE ROW LEVEL SECURITY`) | **Already Compliant** | Already enforced in `b71e33cfa5d2`; document SQL in Section 4D. |
| `billing_service.py` HITL Signing, `SELECT ... FOR UPDATE`, Idempotency | **Already Compliant** | Retain on `agentic-backend`; add Phase-5 internal `<= $100` endpoint only if needed. |
| `docs/CONTRACTS.md` (REST-only -> Hybrid + Redis Streams/SSE) | **Contract Clarification** | Locked in `v4.1` (Phase 0). |
| `agentic-backend` Chat Gateway (`POST /api/v1/chat`, `/stream`) | **New Implementation** | Phase 1 (`chat.py`, `chat_service.py`, `chat:history:{job_id}` replay). |
| `cp-agent_orchestrator` Consumer (`stream:chat_jobs`, `XAUTOCLAIM`, DLQ, `seq`) | **Adapt** | Phase 2: Replace `/auth/me` call with job `context`, add Redis Streams consumer + sequenced Pub/Sub/history. |
| `cp-mcp_service` Direct `app_user` SQL (Tickets, Notes, Messages) | **Adapt** | Phase 3: Connect as `app_user` with `SET LOCAL app.current_org_id` + Python RBAC checks; keep refunds on Backend. |
| `cp-rag_service` Direct `app_user` SQL (`knowledge_base_articles`) | **Adapt** | Phase 4: Query/ingest directly as `app_user` with `SET LOCAL` + `authorized_kb_tiers` filter. |

### B. 6-Phase Rollout Order
1. **Phase 0:** Lock `CONTRACTS.md` `v4.1` (this document).
2. **Phase 1:** `agentic-backend` Async Chat Gateway (`POST /api/v1/chat` + `GET /api/v1/chat/{job_id}/stream` with `chat:history:{job_id}` replay).
3. **Phase 2:** `cp-agent_orchestrator` Redis Stream worker (`XREADGROUP`, `XAUTOCLAIM`, `DLQ`, `job:lock:{job_id}`, sequenced events, `orchestrator_db` checkpoints).
4. **Phase 3:** `cp-mcp_service` direct `app_user` RDS access + RBAC guards + escalation-only `create_ticket`.
5. **Phase 4:** `cp-rag_service` direct `app_user` RDS vector search + ingestion.
6. **Phase 5 & 6:** HITL Direct Admin UI + optional internal `<= $100` callback alignment, followed by end-to-end multi-tenant, revocation, crash-recovery, and SSE-reconnect verification.

---

## 9. Kaggle Dataset & External Support Data Mapping

| Kaggle Dataset Column | Database Table | Column Name & Type | Mapping / Engineering Notes |
|---|---|---|---|
| **Ticket ID** | `tickets` | `id UUID` | Deterministic generation: `uuid.uuid5(uuid.NAMESPACE_DNS, f"ticket-{kaggle_id}")` |
| **Ticket Subject** | `tickets` | `title VARCHAR(255)` | Direct semantic mapping |
| **Ticket Description** | `tickets` | `description TEXT` | Direct semantic mapping |
| **Ticket Type / Category** | `tickets` | `category VARCHAR(64)` | Normalized to canonical categories |
| **Ticket Status** | `tickets` | `status VARCHAR(32)` | Normalized to `open`, `in_progress`, `resolved`, `closed` |
| **Ticket Priority** | `tickets` | `priority VARCHAR(32)` | Normalized to `low`, `medium`, `high`, `urgent` |
| **Ticket Channel** | `tickets` | `channel VARCHAR(32)` | `'chat'`, `'email'`, `'web'`, `'phone'` |
| **Resolution** | `tickets` | `resolution TEXT` | Nullable resolution summary |
| **Customer Satisfaction Rating**| `tickets` | `csat_rating INTEGER` | Integer 1 to 5 (nullable) |
| **First Response Time** | `tickets` | `first_response_at TIMESTAMPTZ` | Timestamp: `created_at + timedelta(minutes=first_response_mins)` |
| **Time to Resolution** | `tickets` | `resolved_at TIMESTAMPTZ` | Timestamp: `created_at + timedelta(minutes=resolution_mins)` |
| **Customer Name** | `customers` | `full_name VARCHAR(255)` | Customer account profile |
| **Customer Email** | `customers` | `email VARCHAR(255)` | Customer account profile |
| **Customer Age** | `customers` | `age INTEGER` | Nullable demographic field / `metadata JSONB` |
| **Customer Gender** | `customers` | `gender VARCHAR(32)` | Nullable demographic field / `metadata JSONB` |
| **Product Purchased** | `invoices` & `tickets` | `product_name VARCHAR(255)` | Billed product / ticket context |
| **Date of Purchase** | `invoices` | `created_at TIMESTAMPTZ` | Invoice transaction timestamp |

---

## 10. Cross-Tenant Security & Negative Test Matrix

| Test Case | Actor | Action | Expected Result |
|---|---|---|---|
| **Cross-Tenant Ticket Access** | Alice (Org A) | `get_ticket_details(dave_ticket_id)` | `404 NOT_FOUND` (0 rows via RLS) |
| **Cross-Tenant KB Query** | Dave (Org B) | `retrieve_kb(query)` | Returns Org B docs only (Org A = 0 via RLS) |
| **Unset RLS Context** | Any `app_user` query | Query without `SET LOCAL app.current_org_id` | Returns `0` rows / `INSERT` blocked |
| **Customer Issuing Refund** | Charlie (Customer) | `POST /api/v1/invoices/{id}/refund` | `403 FORBIDDEN` |
| **Restricted Role Refund** | Dynamic Role (no `refund.issue`) | `POST /api/v1/invoices/{id}/refund` | `403 FORBIDDEN` (Note: seeded `Bob` *has* `refund.issue`; use Charlie or a restricted custom role for `403` tests) |
| **Revoked Permission Refund** | Bob (after `refund.issue` revoked) | `issue_refund(...)` even with old queued `context` | `403 FORBIDDEN` (live check wins) |
| **Customer Reading Notes** | Charlie (Customer) | `GET /api/v1/tickets/{id}/notes` or `get_internal_notes` | `403 FORBIDDEN` |
| **Customer Closing Other's Ticket** | Charlie | `update_ticket_status(other_id, "closed")` | `404 NOT_FOUND` |
| **Customer Reopening Ticket** | Charlie | `update_ticket_status(own_id, "in_progress")` | `403 FORBIDDEN` |
| **Unapproved Refund > \$100** | Alice / Bob | `POST /api/v1/invoices/{id}/refund` (no approval) | `400 BAD_REQUEST` (`REQUIRES_APPROVAL`) |
| **Tampered / Replayed Approval** | Alice (Admin) | Reusing approval token on same/different invoice | `403 FORBIDDEN` |
| **Cross-User / Cross-Tenant Stream** | Bob or Dave | `GET /api/v1/chat/{charlie_job_id}/stream` | `404 NOT_FOUND` |
