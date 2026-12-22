"""v4.1 Redis Streams worker and sequenced SSE event publisher."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import socket
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from typing import Any, Literal
from uuid import UUID, uuid4

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from support_agent_orchestrator.application.acceptance import RequestAcceptanceConflictError
from support_agent_orchestrator.application.conversational import ConversationalResponseError
from support_agent_orchestrator.application.escalation import (
    EscalationHandoffError,
    EscalationHandoffService,
    should_escalate_workflow,
)
from support_agent_orchestrator.application.hitl_decisions import (
    DEFAULT_HITL_DECISION_TTL_SECONDS,
    HITL_JOB_CTX_PREFIX,
    HitlCorrelationError,
    HitlDecisionCoordinator,
    HitlDecisionInProgressError,
    HitlDecisionValidationError,
    build_hitl_job_context_record,
    parse_hitl_decision_stream_fields,
)
from support_agent_orchestrator.application.ingress import (
    RequestGraphInvoker,
    SessionTurnOrchestrator,
)
from support_agent_orchestrator.application.planning import (
    InvalidPlanProposalError,
    PlannerProviderError,
    PlannerStructuredOutputError,
    PlanValidationError,
)
from support_agent_orchestrator.application.request_analysis import RequestAnalyzerProviderError
from support_agent_orchestrator.application.session_orchestration import (
    DuplicateExecutionNotReplayableError,
    MissingAssistantResponseError,
    SessionTurnResult,
)
from support_agent_orchestrator.application.specialist_executor import execution_idempotency_scope
from support_agent_orchestrator.application.specialists import (
    SpecialistExecutionError,
    format_safe_error_message,
)
from support_agent_orchestrator.application.supervisor import SupervisorRoutingError
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.domain.redis_jobs import (
    CopilotAuthorizationError,
    InvalidRedisJobError,
    RedisChatEvent,
    RedisEventType,
    RedisJobPayload,
)
from support_agent_orchestrator.ports.redis import RedisStreamTransport

logger = logging.getLogger(__name__)


def build_process_consumer_id(base_id: str | None = None, *, role: str = "chat") -> str:
    """Build a process-unique, per-role Redis consumer identifier stable within one process."""
    clean_base = (
        base_id.strip()
        if isinstance(base_id, str) and base_id.strip()
        else f"orchestrator-{socket.gethostname()}"
    )
    clean_role = role.strip() or "worker"
    return f"{clean_base}-{clean_role}-{os.getpid()}-{uuid4().hex[:8]}"


def default_worker_id() -> str:
    """Return a unique worker identifier for lease ownership."""
    return build_process_consumer_id(role="chat")


def _extract_raw_job_id(fields: Mapping[Any, Any]) -> str | None:
    raw_payload: Any = fields.get("payload") if "payload" in fields else fields.get(b"payload")
    if isinstance(raw_payload, bytes):
        raw_payload = raw_payload.decode("utf-8", errors="ignore")
    if isinstance(raw_payload, str):
        try:
            decoded = json.loads(raw_payload)
        except json.JSONDecodeError:
            return None
    elif isinstance(raw_payload, Mapping):
        decoded = raw_payload
    else:
        return None
    if not isinstance(decoded, Mapping):
        return None
    raw_job = decoded.get("job_id")
    if raw_job is None:
        return None
    try:
        return str(UUID(str(raw_job)))
    except ValueError:
        return None


def _extract_reply_text(
    *,
    turn_result: SessionTurnResult | None = None,
    workflow_result: WorkflowResult | None = None,
) -> str:
    if turn_result is not None and isinstance(turn_result.response_text, str):
        if turn_result.response_text.strip():
            return turn_result.response_text.strip()
        wf = turn_result.workflow_result
    else:
        wf = workflow_result

    if wf is not None and isinstance(wf.state, Mapping):
        messages = wf.state.get("messages")
        if isinstance(messages, list):
            for msg in reversed(messages):
                if (
                    isinstance(msg, AIMessage)
                    and isinstance(msg.content, str)
                    and msg.content.strip()
                ):
                    return msg.content.strip()
        if wf.clarification_question:
            return wf.clarification_question

    raise ValueError("Workflow completed without a customer-facing response")


def _extract_completed_tools(
    workflow_result: WorkflowResult | None,
    *,
    turn_result: SessionTurnResult | None = None,
) -> list[str]:
    tools: list[str] = []
    if turn_result is not None and isinstance(turn_result.tool_used, str) and turn_result.tool_used:
        tools.append(turn_result.tool_used)
    if workflow_result is None:
        return list(dict.fromkeys(tools))
    outcome = workflow_result.aggregated_outcome
    if outcome is not None and getattr(outcome, "evidence", None):
        for ref in outcome.evidence:
            src = getattr(ref, "source_type", None)
            ref_summary = str(getattr(ref, "summary", "") or "")
            if src == "invoice":
                if ref_summary.startswith("Refund "):
                    tools.append("issue_refund")
                else:
                    tools.append("invoice_lookup")
            elif src == "ticket":
                tools.append("ticket_lookup")
            elif src == "system":
                if ref_summary.startswith("Queue summary:"):
                    tools.append("get_ticket_summary")
                elif ref_summary.startswith("Customer"):
                    tools.append("customer_lookup")
                else:
                    tools.append("system_lookup")
    if not tools and isinstance(workflow_result.state, Mapping):
        active = workflow_result.state.get("active_agent")
        if isinstance(active, str) and active:
            tools.append(active)
    return list(dict.fromkeys(tools))


def _extract_ticket_id_from_evidence(workflow_result: WorkflowResult) -> str | None:
    last_task = getattr(workflow_result, "last_task_result", None)
    if last_task is not None:
        for ref in getattr(last_task, "evidence", ()) or ():
            if getattr(ref, "source_type", None) == "ticket" and getattr(ref, "identifier", None):
                return str(ref.identifier)
    outcome = getattr(workflow_result, "aggregated_outcome", None)
    if outcome is not None:
        for ref in getattr(outcome, "evidence", ()) or ():
            if getattr(ref, "source_type", None) == "ticket" and getattr(ref, "identifier", None):
                return str(ref.identifier)
    return None


def _extract_created_ticket_id_from_evidence(workflow_result: WorkflowResult) -> str | None:
    """Detect a ticket newly created via direct `create_ticket` tool execution."""
    sources = []
    last_task = getattr(workflow_result, "last_task_result", None)
    if last_task is not None:
        sources.extend(getattr(last_task, "evidence", ()) or ())
    outcome = getattr(workflow_result, "aggregated_outcome", None)
    if outcome is not None:
        sources.extend(getattr(outcome, "evidence", ()) or ())
    for ref in sources:
        summary = str(getattr(ref, "summary", "") or "")
        if (
            getattr(ref, "source_type", None) == "ticket"
            and getattr(ref, "identifier", None)
            and summary.startswith("MCP create_ticket result for ticket ")
        ):
            return str(ref.identifier)
    return None


def _chunk_reply_tokens(text: str, *, words_per_chunk: int = 8) -> list[str]:
    """Split a completed reply into SSE `token` frames post-inference.

    Note: Current structured-output LLM adapters use non-streaming `.ainvoke()`,
    so this emits post-completion compatibility chunks rather than live tokens.
    """
    words = text.split(" ")
    chunks: list[str] = []
    for idx in range(0, len(words), words_per_chunk):
        piece = " ".join(words[idx : idx + words_per_chunk])
        if idx + words_per_chunk < len(words):
            piece += " "
        chunks.append(piece)
    return chunks or [text]


class RedisChatJobProcessor:
    """Process single `stream:chat_jobs` entries with leases, heartbeats, DLQ, and atomic SSE."""

    def __init__(
        self,
        *,
        transport: RedisStreamTransport,
        graph: RequestGraphInvoker | None = None,
        session_orchestrator: SessionTurnOrchestrator | None = None,
        escalation_service: EscalationHandoffService | None = None,
        stream_key: str = "stream:chat_jobs",
        dlq_stream_key: str = "stream:chat_jobs:dlq",
        consumer_group: str = "orchestrator_workers",
        worker_id: str | None = None,
        max_delivery_attempts: int = 3,
        lock_ttl_seconds: int = 120,
        lock_renew_interval_seconds: float = 30.0,
        event_ttl_seconds: int = 3600,
    ) -> None:
        if graph is None and session_orchestrator is None:
            raise ValueError("Either graph or session_orchestrator must be provided.")
        self._transport = transport
        self._graph = graph
        self._session_orchestrator = session_orchestrator
        self._escalation_service = escalation_service
        self._stream_key = stream_key
        self._dlq_stream_key = dlq_stream_key
        self._consumer_group = consumer_group
        self._worker_id = worker_id or build_process_consumer_id(role="hitl")
        self._max_delivery_attempts = max_delivery_attempts
        self._lock_ttl_seconds = lock_ttl_seconds
        self._lock_renew_interval_seconds = lock_renew_interval_seconds
        self._event_ttl_seconds = event_ttl_seconds
        self._escalated_jobs: set[str] = set()

    @property
    def worker_id(self) -> str:
        return self._worker_id

    async def process_entry(self, entry_id: str, fields: Mapping[Any, Any]) -> str:
        """Process one stream entry cleanly and safely."""
        try:
            job = RedisJobPayload.from_stream_fields(fields)
        except InvalidRedisJobError:
            raw_job_id = _extract_raw_job_id(fields)
            if raw_job_id is not None and not await self._transport.has_terminal_result(raw_job_id):
                seq = await self._transport.get_history_length(raw_job_id) + 1
                await self._emit_event(
                    raw_job_id,
                    seq,
                    "error",
                    {"code": "VALIDATION_ERROR", "message": "Malformed chat job payload."},
                )
            await self._transport.add_to_dlq(
                self._dlq_stream_key,
                {
                    "entry_id": entry_id,
                    "job_id": raw_job_id or "unknown",
                    "error": "VALIDATION_ERROR",
                },
            )
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "invalid_dlq"

        job_id = str(job.job_id)
        if await self._transport.has_terminal_result(job_id):
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "already_completed"

        delivery_count = await self._transport.get_delivery_count(
            self._stream_key,
            self._consumer_group,
            entry_id,
        )
        if delivery_count > self._max_delivery_attempts:
            if not await self._transport.has_terminal_result(job_id):
                seq = await self._transport.get_history_length(job_id) + 1
                await self._emit_event(
                    job_id,
                    seq,
                    "error",
                    {"code": "INTERNAL_ERROR", "message": "Max retries exceeded; moved to DLQ."},
                )
            await self._transport.add_to_dlq(
                self._dlq_stream_key,
                {
                    "entry_id": entry_id,
                    "job_id": job_id,
                    "thread_id": str(job.thread_id),
                    "delivery_count": str(delivery_count),
                    "error": "Max retries exceeded",
                },
            )
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "dlq"

        acquired = await self._transport.acquire_job_lock(
            job_id,
            self._worker_id,
            self._lock_ttl_seconds,
        )
        if not acquired:
            return "locked_by_other"

        lease_lost = asyncio.Event()
        current_task = asyncio.current_task()
        heartbeat_task = asyncio.create_task(self._heartbeat_loop(job_id, lease_lost, current_task))
        try:
            return await self._execute_locked_job(entry_id, job)
        except asyncio.CancelledError:
            if lease_lost.is_set():
                logger.warning("Job execution aborted after losing Redis lock (%s)", job_id)
                return "lease_lost"
            raise
        finally:
            heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat_task
            try:
                await self._transport.release_job_lock(job_id, self._worker_id)
            except Exception as exc:
                logger.warning("Failed releasing Redis lock (%s)", type(exc).__name__)

    async def _heartbeat_loop(
        self,
        job_id: str,
        lease_lost: asyncio.Event,
        target_task: asyncio.Task[Any] | None,
    ) -> None:
        while True:
            await asyncio.sleep(self._lock_renew_interval_seconds)
            renewed = await self._transport.renew_job_lock(
                job_id,
                self._worker_id,
                self._lock_ttl_seconds,
            )
            if not renewed:
                lease_lost.set()
                if target_task is not None and not target_task.done():
                    target_task.cancel()
                return

    async def _execute_locked_job(self, entry_id: str, job: RedisJobPayload) -> str:
        job_id = str(job.job_id)
        seq = await self._transport.get_history_length(job_id)

        async def emit(event_type: RedisEventType, data: dict[str, Any]) -> None:
            nonlocal seq
            seq += 1
            await self._emit_event(job_id, seq, event_type, data)

        try:
            channel: ConversationChannel = job.resolve_conversation_channel()
        except CopilotAuthorizationError:
            await emit(
                "error",
                {"code": "FORBIDDEN", "message": format_safe_error_message("FORBIDDEN")},
            )
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "forbidden"

        async def emit_terminal_error_and_ack(code: str, message: str) -> str:
            if not await self._transport.has_terminal_result(job_id):
                await emit("error", {"code": code, "message": message})
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "failed"

        if seq == 0:
            await emit("status", {"step": "processing"})

        turn_result: SessionTurnResult | None = None
        workflow_result: WorkflowResult | None = None

        try:
            if self._session_orchestrator is not None:
                raw_turn = await self._session_orchestrator.handle_turn(
                    user_context=job.context,
                    auth_token=None,
                    conversation_id=str(job.thread_id),
                    request_id=f"job-{job_id}",
                    message_text=job.message,
                    conversation_channel=channel,
                    ticket_id=str(job.ticket_id) if job.ticket_id is not None else None,
                    job_id=job_id,
                )
                assert isinstance(raw_turn, SessionTurnResult)
                turn_result = raw_turn
                workflow_result = turn_result.workflow_result
            else:
                assert self._graph is not None
                graph_input = create_internal_graph_input(
                    user_context=job.context,
                    messages=[HumanMessage(content=job.message)],
                    thread_id=str(job.thread_id),
                    conversation_channel=channel,
                    ticket_id=str(job.ticket_id) if job.ticket_id is not None else None,
                )
                with execution_idempotency_scope(job_id):
                    workflow_result = await self._graph.ainvoke(graph_input)
        except DuplicateExecutionNotReplayableError as exc:
            if exc.execution_status in {"failed", "cancelled"}:
                logger.warning(
                    "Redelivered chat job (%s) targets terminal execution (%s); "
                    "completing terminal error recovery",
                    job_id,
                    exc.execution_status,
                )
                return await emit_terminal_error_and_ack(
                    "INTERNAL_ERROR",
                    format_safe_error_message("INTERNAL_ERROR"),
                )
            raise
        except RequestAcceptanceConflictError:
            logger.warning("Chat job (%s) failed with permanent acceptance conflict", job_id)
            return await emit_terminal_error_and_ack(
                "CONFLICT",
                format_safe_error_message("CONFLICT"),
            )
        except (
            SpecialistExecutionError,
            PlannerStructuredOutputError,
            InvalidPlanProposalError,
            PlanValidationError,
            MissingAssistantResponseError,
            ValueError,
            TypeError,
        ) as exc:
            if isinstance(exc, SpecialistExecutionError) and "RateLimitError" in str(exc):
                logger.warning(
                    "Chat job (%s) failed due to upstream LLM rate limit (%s); emitting RATE_LIMITED",
                    job_id,
                    type(exc).__name__,
                )
                return await emit_terminal_error_and_ack(
                    "RATE_LIMITED",
                    format_safe_error_message("RATE_LIMITED"),
                )
            logger.warning(
                "Chat job (%s) failed permanently (%s); emitting terminal error",
                job_id,
                type(exc).__name__,
            )
            return await emit_terminal_error_and_ack(
                "INTERNAL_ERROR",
                format_safe_error_message("INTERNAL_ERROR"),
            )
        except (
            RequestAnalyzerProviderError,
            PlannerProviderError,
            ConversationalResponseError,
            SupervisorRoutingError,
        ) as exc:
            if "RateLimitError" in str(exc):
                logger.warning(
                    "Chat job (%s) failed due to upstream LLM rate limit (%s); emitting RATE_LIMITED",
                    job_id,
                    type(exc).__name__,
                )
                return await emit_terminal_error_and_ack(
                    "RATE_LIMITED",
                    format_safe_error_message("RATE_LIMITED"),
                )
            raise

        if turn_result is not None and turn_result.outcome == "in_progress":
            return "in_progress"

        if (turn_result is not None and turn_result.outcome == "waiting_for_approval") or (
            workflow_result is not None and workflow_result.disposition == "waiting_for_approval"
        ):
            if workflow_result is None and await self._transport.get_history_length(job_id) > 0:
                # Duplicate stream delivery of an already paused HITL execution: avoid
                # re-emitting a blank hitl_required event while keeping job:result unset.
                await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
                return "waiting_for_approval"
            payload = (workflow_result.interrupt_payload if workflow_result else None) or {}
            hitl_data: dict[str, Any] = {
                "invoice_id": str(payload.get("invoice_id", "")),
                "amount": str(payload.get("amount", "")),
                "reason": str(payload.get("reason", "")),
                "idempotency_key": str(payload.get("idempotency_key", "")),
                "thread_id": str(job.thread_id),
                "mode": channel,
                "message": "Refund exceeds $100.00 and requires Org_Admin approval.",
            }
            if turn_result is not None and turn_result.execution_id is not None:
                hitl_data["execution_id"] = str(turn_result.execution_id)
                await self._transport.set_key(
                    f"{HITL_JOB_CTX_PREFIX}{job_id}",
                    build_hitl_job_context_record(
                        job_id=job_id,
                        execution_id=str(turn_result.execution_id),
                        thread_id=str(job.thread_id),
                        org_id=str(job.context.org_id),
                        mode=channel,
                        invoice_id=hitl_data["invoice_id"],
                        amount=hitl_data["amount"],
                    ),
                    ttl_seconds=DEFAULT_HITL_DECISION_TTL_SECONDS,
                )
            await emit("hitl_required", hitl_data)
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "waiting_for_approval"

        if turn_result is not None and turn_result.outcome == "conversation_busy":
            await emit(
                "error",
                {
                    "code": "CONFLICT",
                    "message": (
                        "This conversation is waiting for a pending approval or active turn. "
                        "Please approve/reject the pending request or start a new chat."
                    ),
                },
            )
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "failed"

        for tool_name in _extract_completed_tools(workflow_result, turn_result=turn_result):
            await emit("tool_call", {"tool": tool_name, "status": "completed"})

        raw_created_id = _extract_created_ticket_id_from_evidence(workflow_result)
        escalated_ticket_id = await self._maybe_escalate(
            job=job,
            channel=channel,
            workflow_result=workflow_result,
        )
        is_direct_creation = (
            workflow_result is not None
            and raw_created_id is not None
            and escalated_ticket_id == raw_created_id
            and not should_escalate_workflow(workflow_result, conversation_channel=channel)[0]
        )

        reply = _extract_reply_text(turn_result=turn_result, workflow_result=workflow_result)
        for chunk in _chunk_reply_tokens(reply):
            await emit("token", {"text": chunk})

        done_payload: dict[str, Any] = {
            "thread_id": str(job.thread_id),
            "reply": reply,
            "created_ticket_id": raw_created_id if is_direct_creation else None,
            "escalated_ticket_id": None if is_direct_creation else escalated_ticket_id,
            "ticket_action": (
                "created"
                if is_direct_creation
                else ("escalated" if escalated_ticket_id else None)
            ),
        }
        structured_result = turn_result.structured_result if turn_result is not None else None
        citations = list(turn_result.citations) if turn_result is not None and turn_result.citations else []
        if not citations and workflow_result is not None and workflow_result.aggregated_outcome is not None:
            for ref in getattr(workflow_result.aggregated_outcome, "evidence", ()) or ():
                citations.append(
                    {
                        "source_type": str(getattr(ref, "source_type", None) or "system"),
                        "identifier": str(getattr(ref, "identifier", None) or ""),
                        "summary": str(getattr(ref, "summary", None) or ""),
                    }
                )
        if structured_result is not None or citations:
            done_payload["metadata"] = {
                "structured_result": structured_result,
                "citations": citations,
                "tool_used": turn_result.tool_used if turn_result is not None else None,
                "fast_path": bool(turn_result.fast_path) if turn_result is not None else False,
            }
            if structured_result is not None:
                done_payload["structured_result"] = structured_result
            if citations:
                done_payload["citations"] = citations

        await emit("done", done_payload)
        # Ack ONLY after terminal done event + job:result are durably written & published.
        await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
        return "completed"

    async def resume_hitl_decision(
        self,
        *,
        job_id: UUID | str,
        approver_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        decision: Literal["approved", "rejected"],
        auth_token: str | None = None,
        approval_token: str | None = None,
        conversation_channel: ConversationChannel | None = None,
    ) -> SessionTurnResult:
        """Resume a paused HITL job via SessionOrchestrationService and publish SSE events."""
        if self._session_orchestrator is None:
            raise RuntimeError("SessionOrchestrationService is required to resume HITL jobs")
        clean_job_id = str(job_id).strip()
        if not clean_job_id:
            raise ValueError("job_id is required to resume a paused HITL job")
        if await self._transport.has_terminal_result(clean_job_id):
            raise RuntimeError("HITL job has already completed")

        acquired = await self._transport.acquire_job_lock(
            clean_job_id,
            self._worker_id,
            self._lock_ttl_seconds,
        )
        if not acquired:
            raise RuntimeError("HITL job is currently locked by another worker")

        lease_lost = asyncio.Event()
        current_task = asyncio.current_task()
        heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(clean_job_id, lease_lost, current_task)
        )
        try:
            turn_result = await self._session_orchestrator.submit_refund_decision(
                user_context=approver_context,
                conversation_id=conversation_id,
                execution_id=execution_id,
                decision=decision,
                auth_token=auth_token,
                approval_token=approval_token,
                conversation_channel=conversation_channel,
            )
            if await self._transport.has_terminal_result(clean_job_id):
                return turn_result

            seq = await self._transport.get_history_length(clean_job_id)

            async def emit(event_type: RedisEventType, data: dict[str, Any]) -> None:
                nonlocal seq
                seq += 1
                await self._emit_event(clean_job_id, seq, event_type, data)

            workflow_result = turn_result.workflow_result
            if decision == "approved" and turn_result.outcome != "replayed":
                for tool_name in _extract_completed_tools(workflow_result):
                    await emit("tool_call", {"tool": tool_name, "status": "completed"})

            reply = _extract_reply_text(turn_result=turn_result, workflow_result=workflow_result)
            for chunk in _chunk_reply_tokens(reply):
                await emit("token", {"text": chunk})

            await emit(
                "done",
                {
                    "thread_id": conversation_id,
                    "execution_id": str(execution_id),
                    "decision": decision,
                    "reply": reply,
                    "escalated_ticket_id": None,
                },
            )
            return turn_result
        except asyncio.CancelledError:
            if lease_lost.is_set():
                logger.warning(
                    "HITL resume aborted after losing Redis job lock (%s)",
                    clean_job_id,
                )
                raise HitlDecisionInProgressError(
                    "HITL job lock lease was lost during resumption"
                ) from None
            raise
        finally:
            heartbeat_task.cancel()
            with suppress(asyncio.CancelledError):
                await heartbeat_task
            try:
                await self._transport.release_job_lock(clean_job_id, self._worker_id)
            except Exception as exc:
                logger.warning("Failed releasing HITL resume Redis lock (%s)", type(exc).__name__)

    async def _maybe_escalate(
        self,
        *,
        job: RedisJobPayload,
        channel: ConversationChannel,
        workflow_result: WorkflowResult | None,
    ) -> str | None:
        if self._escalation_service is None or workflow_result is None:
            return None
        clean_job_id = str(job.job_id)
        if clean_job_id in self._escalated_jobs:
            return None
        raw_messages = workflow_result.state.get("messages", [])
        turns: list[AnyMessage] = [
            msg for msg in raw_messages if isinstance(msg, (HumanMessage, AIMessage))
        ]
        if not turns:
            turns = [HumanMessage(content=job.message)]

        created_ticket_id = (
            _extract_created_ticket_id_from_evidence(workflow_result)
            if channel == "customer"
            else None
        )
        if created_ticket_id is not None:
            try:
                esc = await self._escalation_service.handoff_transcript_to_ticket(
                    job_id=clean_job_id,
                    ticket_id=created_ticket_id,
                    user_context=job.context,
                    conversation_channel=channel,
                    messages=turns,
                )
                self._escalated_jobs.add(clean_job_id)
                if len(self._escalated_jobs) > 2048:
                    self._escalated_jobs.clear()
                return esc.ticket_id
            except EscalationHandoffError as exc:
                logger.warning(
                    "Direct create_ticket transcript handoff failed (%s)",
                    type(exc).__name__,
                )
                return created_ticket_id

        should_escalate, _reason = should_escalate_workflow(
            workflow_result,
            conversation_channel=channel,
        )
        if not should_escalate:
            return None

        source_ticket_id = str(job.ticket_id) if job.ticket_id is not None else None
        if source_ticket_id is None:
            source_ticket_id = _extract_ticket_id_from_evidence(workflow_result)

        try:
            esc = await self._escalation_service.escalate_conversation(
                job_id=clean_job_id,
                user_context=job.context,
                conversation_channel=channel,
                title=f"Support escalation: {job.message[:80]}",
                summary_description=job.message,
                messages=turns,
                customer_id=str(job.context.customer_id) if job.context.customer_id else None,
                source_ticket_id=source_ticket_id,
            )
            self._escalated_jobs.add(clean_job_id)
            if len(self._escalated_jobs) > 2048:
                self._escalated_jobs.clear()
            return esc.ticket_id
        except EscalationHandoffError as exc:
            logger.warning("Escalation handoff skipped/failed (%s)", type(exc).__name__)
            return None

    async def _emit_event(
        self,
        job_id: str,
        seq: int,
        event_type: RedisEventType,
        data: dict[str, Any],
    ) -> None:
        event = RedisChatEvent(seq=seq, type=event_type, data=data)
        await self._transport.emit_atomic_event(
            job_id,
            event,
            ttl_seconds=self._event_ttl_seconds,
        )


class HitlDecisionStreamProcessor:
    """Consume `stream:hitl_decisions` entries via the shared HitlDecisionCoordinator."""

    def __init__(
        self,
        *,
        transport: RedisStreamTransport,
        coordinator: HitlDecisionCoordinator,
        stream_key: str = "stream:hitl_decisions",
        dlq_stream_key: str = "stream:hitl_decisions:dlq",
        consumer_group: str = "orchestrator_hitl_workers",
        worker_id: str | None = None,
        max_delivery_attempts: int = 3,
    ) -> None:
        self._transport = transport
        self._coordinator = coordinator
        self._stream_key = stream_key
        self._dlq_stream_key = dlq_stream_key
        self._consumer_group = consumer_group
        self._worker_id = worker_id or build_process_consumer_id(role="hitl")
        self._max_delivery_attempts = max_delivery_attempts

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def stream_key(self) -> str:
        return self._stream_key

    @property
    def consumer_group(self) -> str:
        return self._consumer_group

    async def process_entry(self, entry_id: str, fields: Mapping[Any, Any]) -> str:
        """Process one `stream:hitl_decisions` entry safely without duplicating resumes."""
        try:
            payload = parse_hitl_decision_stream_fields(fields)
        except HitlDecisionValidationError:
            logger.warning("Malformed HITL decision stream entry (%s); routing to DLQ", entry_id)
            await self._transport.add_to_dlq(
                self._dlq_stream_key,
                {"entry_id": entry_id, "error": "VALIDATION_ERROR"},
            )
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "invalid_dlq"

        delivery_count = await self._transport.get_delivery_count(
            self._stream_key,
            self._consumer_group,
            entry_id,
        )
        if delivery_count > self._max_delivery_attempts:
            await self._transport.add_to_dlq(
                self._dlq_stream_key,
                {
                    "entry_id": entry_id,
                    "decision_id": str(payload.decision_id),
                    "execution_id": str(payload.execution_id),
                    "delivery_count": str(delivery_count),
                    "error": "Max retries exceeded",
                },
            )
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "dlq"

        try:
            outcome = await self._coordinator.process_decision(payload)
        except HitlDecisionInProgressError:
            # Another delivery holds the claim; keep unacked in PEL until completed or reclaimed.
            return "in_progress"
        except HitlCorrelationError as exc:
            logger.warning(
                "HITL decision correlation mismatch (%s); routing to DLQ",
                type(exc).__name__,
            )
            await self._transport.add_to_dlq(
                self._dlq_stream_key,
                {
                    "entry_id": entry_id,
                    "decision_id": str(payload.decision_id),
                    "execution_id": str(payload.execution_id),
                    "error": "CONFLICT",
                },
            )
            await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
            return "correlation_rejected"

        await self._transport.ack_message(self._stream_key, self._consumer_group, entry_id)
        return outcome.status


class RedisChatWorker:
    """Async polling loop reclaiming idle PEL entries and consuming `stream:chat_jobs`."""

    def __init__(
        self,
        *,
        transport: RedisStreamTransport,
        processor: RedisChatJobProcessor,
        hitl_processor: HitlDecisionStreamProcessor | None = None,
        stream_key: str = "stream:chat_jobs",
        consumer_group: str = "orchestrator_workers",
        read_count: int = 5,
        read_block_ms: int = 2000,
        reclaim_idle_ms: int = 60000,
        max_concurrency: int = 3,
    ) -> None:
        self._transport = transport
        self._processor = processor
        self._hitl_processor = hitl_processor
        self._stream_key = stream_key
        self._consumer_group = consumer_group
        self._read_count = read_count
        self._read_block_ms = read_block_ms
        self._reclaim_idle_ms = reclaim_idle_ms
        self._semaphore = asyncio.Semaphore(max(1, max_concurrency))

    async def startup(self) -> None:
        """Ensure the consumer group(s) exist before polling."""
        await self._transport.ensure_consumer_group(self._stream_key, self._consumer_group)
        if self._hitl_processor is not None:
            await self._transport.ensure_consumer_group(
                self._hitl_processor.stream_key,
                self._hitl_processor.consumer_group,
            )

    async def _poll_stream(
        self,
        *,
        stream_key: str,
        consumer_group: str,
        worker_id: str,
        handler: Callable[[str, Mapping[Any, Any]], Awaitable[str]],
    ) -> int:
        reclaimed = await self._transport.autoclaim(
            stream_key,
            consumer_group,
            worker_id,
            min_idle_ms=self._reclaim_idle_ms,
            start_id="0-0",
            count=max(1, self._read_count * 2),
        )
        fresh = await self._transport.read_group(
            stream_key,
            consumer_group,
            worker_id,
            count=self._read_count,
            block_ms=self._read_block_ms,
        )
        entries = [*reclaimed, *fresh]
        if not entries:
            return 0

        async def _run_entry(entry_id: str, fields: Mapping[Any, Any]) -> None:
            async with self._semaphore:
                try:
                    await handler(entry_id, fields)
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    # Leave entry in PEL for XAUTOCLAIM retry and eventual DLQ after >3 deliveries.
                    logger.warning(
                        "Stream entry execution failed (%s); keeping entry in PEL for retry",
                        type(exc).__name__,
                    )

        await asyncio.gather(*(_run_entry(eid, flds) for eid, flds in entries))
        return len(entries)

    async def run_once(self) -> int:
        """Execute one reclaim + read pass across configured streams and return entry count."""
        tasks = [
            self._poll_stream(
                stream_key=self._stream_key,
                consumer_group=self._consumer_group,
                worker_id=self._processor.worker_id,
                handler=self._processor.process_entry,
            )
        ]
        if self._hitl_processor is not None:
            tasks.append(
                self._poll_stream(
                    stream_key=self._hitl_processor.stream_key,
                    consumer_group=self._hitl_processor.consumer_group,
                    worker_id=self._hitl_processor.worker_id,
                    handler=self._hitl_processor.process_entry,
                )
            )
        counts = await asyncio.gather(*tasks)
        return sum(counts)

    async def run_forever(
        self,
        stop_event: asyncio.Event,
        *,
        sleep_on_error: float = 1.0,
    ) -> None:
        """Consume stream:chat_jobs continuously until stop_event is set."""
        await self.startup()
        while not stop_event.is_set():
            try:
                await self.run_once()
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.warning("Redis worker loop error (%s)", type(exc).__name__)
                if "NOGROUP" in str(exc):
                    with suppress(Exception):
                        await self.startup()
                await asyncio.sleep(sleep_on_error)


RunnerFactory = Callable[[], Awaitable[None]]
