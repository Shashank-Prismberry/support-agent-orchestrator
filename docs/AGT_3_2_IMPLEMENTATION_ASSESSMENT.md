# AGT-3.2 — Updated Contract Review & Implementation Assessment

**Date:** 2026-12-07  
**Repository:** `support-agent-orchestrator`  
**Mode:** Read-only assessment and planning (no source, test, contract, `.env`, or database modifications).

---

## 1. Contract Authority Confirmation

The current working-tree `docs/CONTRACTS.md` (*Multi-Tenant B2B Customer Support AI — Shared Team Contract (v3.0 Locked)*) was inspected in full (lines 1–299) and treated as the **authoritative, approved source of truth** for AGT-3.2. No older documentation was allowed to override it, and `docs/CONTRACTS.md` was not modified.

---

## 2. Exact AGT-3.2 Requirements Extracted from `docs/CONTRACTS.md` & `DELIVERABLE_MAPPING.md`

**Deliverable:** `AGT-3.2 — Graceful RBAC Refusal Handling` (`AGENTS.md` §15, `DELIVERABLE_MAPPING.md` lines 61–70).  
**Official Objective:** Configure prompts, error types, and handlers so `403 FORBIDDEN` (and related contract errors) yield polite, safe customer-facing refusals without exposing internal schema, notes, roles, or unauthorized data, without retrying permission denials, and without fabricating success.

Relevant authoritative requirements in `docs/CONTRACTS.md`:
1. **Dynamic RBAC — Permission-Based Authorization (`§4.A`, lines 95–104):** Code authorization checks **permissions, never role names** (`ticket.read:own`, `ticket.read:org`, `ticket.write:own`, `ticket.write:org`, `ticket.status:update`, `ticket.note:read`, `ticket.note:write`, `refund.issue`, `kb.read:public`, `kb.read:internal_staff`, `kb.read:admin_only`, `role.manage`, `*`).
2. **Standardized Error Envelope & Codes (`§3.A–B`, lines 62–85):**
   - `UNAUTHORIZED` (`401`): Missing, invalid, expired JWT, or disabled user.
   - `FORBIDDEN` (`403`): Authenticated, but lacking permission.
   - `NOT_FOUND` (`404`): Resource missing OR cross-tenant query (`org_id` mismatch).
   - `VALIDATION_ERROR` (`422`), `CONFLICT` (`409`), `SERVICE_UNAVAILABLE` (`503`).
3. **Tool-Specific Permission & Isolation Rules (`§5`, `§6`):**
   - `retrieve_kb` (`§5`, line 194): Unauthorized `access_level` returns `403 FORBIDDEN`; RLS + `authorized_kb_tiers` enforced by Backend.
   - `get_ticket_details` / `search_tickets` (`§6.1–2`): `ticket.read:org` vs `ticket.read:own`; cross-tenant -> `404 NOT_FOUND`.
   - `create_ticket` (`§6.3`): Staff requires `ticket.write:org`; invalid/cross-tenant `customer_id` -> `404 NOT_FOUND`.
   - `update_ticket_status` (`§6.4`): Customer allowed ONLY own `resolved -> closed` (`403 FORBIDDEN` otherwise); invalid transitions -> `409 CONFLICT`.
   - `add_internal_note` (`§6.5`): Staff with `ticket.note:write`; Customer -> `403 FORBIDDEN`.
   - `issue_refund` (`§6.6`): Requires `refund.issue`; `> $100.00` without approval -> `400 BAD_REQUEST` (`REQUIRES_APPROVAL`); invalid/replayed approval -> `403 FORBIDDEN`.
4. **Cross-Tenant Security & Negative Test Matrix (`§8`, lines 286–299):**
   - Cross-Tenant Ticket Access (Alice -> Dave's ticket) -> `404 NOT_FOUND`
   - Cross-Tenant KB Query (Dave -> `retrieve_kb`) -> Org B docs only
   - Staff Privilege Escalation (Bob -> `issue_refund(...)`) -> `403 FORBIDDEN`
   - Customer Reading Notes (Charlie -> `GET /tickets/{id}/notes`) -> `403 FORBIDDEN`
   - Customer Closing Other's Ticket (Charlie -> `update_ticket_status(other_id, "closed")`) -> `404 NOT_FOUND`
   - Customer Reopening Ticket (Charlie -> `update_ticket_status(own_id, "in_progress")`) -> `403 FORBIDDEN`
   - Unapproved Refund > $100 (Alice / Bob -> no approval) -> `400 BAD_REQUEST` (`REQUIRES_APPROVAL`)
   - Tampered / Replayed Approval (Alice) -> `403 FORBIDDEN`

---

## 3. Changes in Updated `docs/CONTRACTS.md` Relevant to AGT-3.2

- **§4.A–C (Dynamic RBAC):** Explicit rule that authorization checks **permissions, never role names**, with the 3NF `permissions`/`roles`/`role_permissions` schema and canonical permission slugs.
- **§5 (`retrieve_kb`):** Explicit `403 FORBIDDEN` for unauthorized `access_level` and `authorized_kb_tiers` filtering.
- **§6 (`create_ticket`, `update_ticket_status`, `add_internal_note`, `issue_refund`):** Explicit distinction between `403 FORBIDDEN` (permission denied), `404 NOT_FOUND` (missing or cross-tenant), `409 CONFLICT` (invalid ticket status transition), and `400 BAD_REQUEST` (`REQUIRES_APPROVAL`).
- **§8 (Cross-Tenant Security & Negative Test Matrix):** Concrete 8-row negative test matrix covering `Alice`, `Bob`, `Charlie`, and `Dave`.

---

## 4. Conflicts Between Updated `docs/CONTRACTS.md` and Older Project Documentation / Seed State

1. **Identity & Role Naming (`DELIVERABLE_MAPPING.md` vs `docs/CONTRACTS.md` §1):**
   - `DELIVERABLE_MAPPING.md` (line 75) refers to `alice_admin`, `bob_support`, and `charlie_cust`, whereas `docs/CONTRACTS.md` §1 defines `Alice` (`Org_Admin`), `Bob` (`Support_Agent`), `Charlie` (`End_Customer`), and `Dave` (`Org_Admin`, Org B).
2. **`Support_Manager` vs `Support_Agent` / `Bob` Permissions (`docs/CONTRACTS.md` §8 vs Live Backend Seed):**
   - `docs/CONTRACTS.md` §8 specifies `Bob (Agent)` calling `issue_refund(...)` expects `403 FORBIDDEN`. During live Backend verification, Backend's seeded `bob@orga.com` (`Support_Agent`) actually held `refund.issue` in `permissions` (a Backend seed-data discrepancy vs `CONTRACTS.md` §8; Orchestrator itself must check `permissions`, never role names, per `CONTRACTS.md` §4.A).
3. **`DELIVERABLE_MAPPING.md` Dependency Note:**
   - `docs/PROJECT_HANDOFF.md` (line 38) lists `AGT-3.2` as blocked by `"No complete transport/error integration"`. That prerequisite is now satisfied for Backend HTTP + MCP + FastAPI (only RAG `retrieve_kb` remains unimplemented under AGT-2.1).

---

## 5. Current Implementation Status for Every Requirement

| Requirement | Status | Source Evidence |
|---|---|---|
| Quick/Context `FORBIDDEN`/`UNAUTHORIZED`/`NOT_FOUND`/`VALIDATION_ERROR`/`REQUIRES_APPROVAL`/`SERVICE_UNAVAILABLE` mapping | **Already Implemented** | `application/specialists.py:312-328` (`_format_quick_context_task_result`) |
| Specialist allowlist & `FORBIDDEN` containment | **Already Implemented** | `application/specialist_executor.py:613-623` (`SPECIALIST_TOOL_ALLOWLISTS`) |
| `RefundApprovalAuthorizationError` -> HTTP `403 FORBIDDEN` | **Already Implemented** | `application/session_orchestration.py`, `api/app.py:216-223` |
| No retry on `FORBIDDEN` in `DagScheduler` | **Already Implemented** | `application/scheduler.py` (terminal `failed` tasks are not retried) |
| Safe `CONFLICT` (`409`) & `REQUIRES_APPROVAL` customer-facing messages | **Partially Implemented** | `specialists.py:312-328` handles `REQUIRES_APPROVAL`, lacks `CONFLICT` (falls to generic fallback) |
| Sanitized `TaskResult.summary` on `FORBIDDEN`/`UNAUTHORIZED`/`NOT_FOUND` (preventing raw Backend/MCP message leakage into Deep synthesis / LLM prompts) | **Not Implemented** | `specialist_executor.py:701-711` stores raw `err["message"]` in `TaskResult.summary`; `response_synthesis.py` passes task summaries to LLM & fallback treats all failures identically |
| Deep-mode graceful RBAC refusal synthesis & deterministic fallback | **Not Implemented** | `response_synthesis.py:105-122` uses generic `"processing issue"` for `FORBIDDEN` and lacks explicit refusal guidance in `build_synthesis_system_instruction()` |
| Specialist/Conversational prompt instructions for graceful RBAC refusal (no schema/notes/permission-slug disclosure, no alternate unauthorized tool retry) | **Partially Implemented / Needs Verification** | `prompts.py` has general untrusted-context rules, lacks explicit AGT-3.2 RBAC refusal & non-disclosure rules |
| Comprehensive AGT-3.2 negative/RBAC refusal regression suite aligned with `CONTRACTS.md` §8 | **Not Implemented** | Existing tests cover `mock_mcp` / `test_api_app.py` / `test_mcp_error_boundary.py`, but lack a dedicated AGT-3.2 refusal & non-disclosure suite across Quick/Context/Deep |

---

## 6. Reusable Existing Components

- `TaskResult.safe_error_code` (`domain/execution.py`) and `TaskOutcomeSummary.safe_error_code` (`domain/aggregation.py`)
- `_format_quick_context_task_result()` (`application/specialists.py:295-329`)
- `SpecialistTaskDispatcher._execute_mcp_tool_call()` (`application/specialist_executor.py:606-721`)
- `MockMCPToolClient` (`infrastructure/adapters/mock_mcp.py`) — already enforces `FORBIDDEN` / `NOT_FOUND` / `UNAUTHORIZED`
- `RefundApprovalAuthorizationError` & Contract v3.0 `ErrorEnvelope` (`api/app.py`, `api/schemas.py`)
- `format_deterministic_fallback()` & `build_synthesis_system_instruction()` (`application/response_synthesis.py`)

---

## 7. Missing Implementation Work

1. **Error-Summary Sanitization in `SpecialistTaskDispatcher` (`application/specialist_executor.py`):** On `FORBIDDEN`, `UNAUTHORIZED`, `NOT_FOUND`, `CONFLICT`, and `REQUIRES_APPROVAL`, replace raw downstream `err["message"]` in `TaskResult.summary` with safe canonical summaries so raw Backend/MCP details (permission slugs, table/column names, internal notes) never enter `TaskResult.summary`, Deep synthesis prompts, or logs.
2. **Centralized Customer-Facing Refusal Formatter + `CONFLICT` Handling (`application/specialists.py` / shared helper):** Map `FORBIDDEN`, `UNAUTHORIZED`, `NOT_FOUND`, `CONFLICT`, `VALIDATION_ERROR`, `REQUIRES_APPROVAL`, and `*_UNAVAILABLE` consistently across Quick, Context, and Deep fallback paths.
3. **Deep-Mode RBAC Refusal Synthesis (`application/response_synthesis.py`):** Update `format_deterministic_fallback()` to distinguish `FORBIDDEN` (polite permission refusal) and `NOT_FOUND` from generic processing failures, and update `build_synthesis_system_instruction()` to forbid disclosing internal schemas, role/permission names, or hidden notes, and forbid claiming partial/false success.
4. **Specialist Prompt Hardening (`application/prompts.py`):** Add explicit AGT-3.2 refusal and non-retry instructions for `FORBIDDEN` responses.
5. **Dedicated AGT-3.2 Test Suite (`tests/unit/test_rbac_refusal.py` + `test_api_app.py` additions):** Cover every `CONTRACTS.md` §8 matrix scenario applicable to Orchestrator across Quick, Context, Deep, and HTTP API paths.

---

## 8. Repository Ownership & Affected Files

- **Owned by `support-agent-orchestrator` only:**
  - `src/support_agent_orchestrator/application/specialist_executor.py`
  - `src/support_agent_orchestrator/application/specialists.py`
  - `src/support_agent_orchestrator/application/response_synthesis.py`
  - `src/support_agent_orchestrator/application/prompts.py`
  - `tests/unit/test_rbac_refusal.py` (new) and `tests/unit/test_api_app.py` (additions)
- **No changes required** in `support_ai-backend`, `mcp-server`, or `Rag-pipeline-customer-support` (Backend and MCP already enforce RBAC and return `FORBIDDEN`/`NOT_FOUND`/`CONFLICT` envelopes).

---

## 9. Required Tests & Acceptance Criteria

- **Tests:**
  - `403 FORBIDDEN` yields polite customer-facing refusal in Quick, Context, Deep (LLM + fallback), and HTTP API.
  - Zero retries and zero alternate unauthorized tool attempts after `FORBIDDEN`.
  - Raw Backend/MCP error messages containing internal table names, permission slugs, or note contents are scrubbed before reaching `TaskResult.summary` / synthesis / HTTP responses.
  - Distinct safe handling for `401 UNAUTHORIZED`, `403 FORBIDDEN`, `404 NOT_FOUND`, `409 CONFLICT`, `400 REQUIRES_APPROVAL`, and `503 SERVICE_UNAVAILABLE`.
  - Permission checks in Orchestrator (`submit_refund_decision`) and tests use `permissions` (`refund.issue`, `*`), never role names (`CONTRACTS.md` §4.A).
  - `CONTRACTS.md` §8 negative test matrix scenarios verified with deterministic fakes + `MockMCPToolClient`.
- **Acceptance Criteria:** All existing unit tests (`967+`), PostgreSQL integration tests (`32+`), Ruff lint, `compileall`, and new AGT-3.2 refusal tests pass with 4-field `AgentState` unchanged.

---

## 10. Dependencies & Blockers

- **Unblocked for Orchestrator implementation & offline/mocked verification:** All required Backend/MCP error codes (`FORBIDDEN`, `UNAUTHORIZED`, `NOT_FOUND`, `CONFLICT`, `REQUIRES_APPROVAL`, `SERVICE_UNAVAILABLE`) are already defined in `docs/CONTRACTS.md` and `SpecialistTaskDispatcher` / `api/app.py`.
- **Non-blocking external items:**
  - RAG `retrieve_kb` adapter (`AGT-2.1`) is not implemented yet; `retrieve_kb` 403 refusal can be tested at the MCP/dispatcher boundary once wired, or via `TaskResult(safe_error_code="FORBIDDEN")` today.
  - Backend seed data (`Bob` having `refund.issue` in `support_ai_db` vs `CONTRACTS.md` §8 expecting `403`) is a Backend seed discrepancy, not an Orchestrator code blocker.

---

## 11. Recommended Sequence of Small, Independently Testable Tasks

1. **Task 1 — Sanitize downstream error summaries & add centralized refusal mapping:** Scrub raw `err["message"]` on `FORBIDDEN`/`UNAUTHORIZED`/`NOT_FOUND`/`CONFLICT`/`REQUIRES_APPROVAL` in `specialist_executor.py`, and add `CONFLICT` + shared refusal helper in `specialists.py`.
2. **Task 2 — Deep-mode synthesis & prompt hardening:** Update `response_synthesis.py` (`format_deterministic_fallback` + `build_synthesis_system_instruction`) and `prompts.py` for graceful RBAC refusal and non-disclosure.
3. **Task 3 — AGT-3.2 unit & API regression suite:** Add `tests/unit/test_rbac_refusal.py` covering `CONTRACTS.md` §8 scenarios across Quick/Context/Deep/API, plus no-retry and non-disclosure assertions.
4. **Task 4 — Documentation closure:** Update `PROGRESS.md`, `IMPLEMENTATION_PLAN.md`, `DELIVERABLE_MAPPING.md`, and `docs/PROJECT_HANDOFF.md`.

---

## 12. Explicit Scope Boundaries & Excluded Work

- **Excluded:** Modifying `docs/CONTRACTS.md`, implementing `AGT-4.1` (Red-Teaming) or `AGT-4.2` (Demo UI), implementing the external RAG `retrieve_kb` adapter (`AGT-2.1`), modifying Backend seed permissions, or executing live refunds.

---

## Recommendation

**AGT-3.2 is READY for implementation** inside `support-agent-orchestrator`. No external repository blockers prevent starting Task 1 upon your approval.
