"""Application-level coordinator for persistent session memory and graph execution."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass, field
from decimal import Decimal
import inspect
from typing import Any, Literal
from uuid import UUID

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver

from support_agent_orchestrator.application.acceptance import (
    ConversationBusyError,
    RequestAcceptanceService,
)
from support_agent_orchestrator.application.context_assembly import ContextAssemblyService
from support_agent_orchestrator.application.ingress import RequestGraphInvoker
from support_agent_orchestrator.application.pagination_router import ConversationalPaginationRouter
from support_agent_orchestrator.application.specialist_executor import (
    execution_idempotency_scope,
    request_approval_token,
    request_auth_token,
)
from support_agent_orchestrator.domain.acceptance import InboundRequest, TrustedRequestScope
from support_agent_orchestrator.domain.checkpointing import (
    derive_thread_id,
    resolve_scoped_conversation_channel,
)
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.input import create_internal_graph_input
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.ports.approval import RefundApprovalClient
from support_agent_orchestrator.ports.memory import (
    DEFAULT_EXECUTION_LEASE_SECONDS,
    ExecutionInProgressError,
    ExecutionRecoveryResult,
    ExecutionTransitionError,
    SessionMemoryRepository,
)

_TRANSIENT_RESUME_EXCEPTIONS: tuple[type[BaseException], ...] = (
    ConnectionError,
    TimeoutError,
    OSError,
)

SessionTurnOutcome = Literal[
    "executed",
    "replayed",
    "in_progress",
    "conversation_busy",
    "waiting_for_approval",
]

_ACTIVE_STATUSES = frozenset(
    {"accepted", "running", "waiting_for_approval", "cancellation_requested"}
)


class SessionOrchestrationError(RuntimeError):
    """Base error for session orchestration lifecycle failures."""


class DuplicateExecutionNotReplayableError(SessionOrchestrationError):
    """Raised when a duplicate request targets a failed or cancelled execution."""

    def __init__(
        self,
        message: str,
        *,
        execution_id: UUID | None = None,
        execution_status: str | None = None,
    ) -> None:
        super().__init__(message)
        self.execution_id = execution_id
        self.execution_status = execution_status


class MissingAssistantResponseError(SessionOrchestrationError):
    """Raised when graph execution completes without a usable customer-facing AIMessage."""


class RefundApprovalAuthorizationError(SessionOrchestrationError):
    """Raised when a caller lacks refund.issue permission for HITL approval/rejection."""


class RefundApprovalDecisionError(ValueError):
    """Raised when an HITL refund decision request or pending state is invalid."""


@dataclass(frozen=True)
class SessionTurnStatusResult:
    """Safe execution status projection without internal checkpoint or lease details."""

    execution_id: UUID
    status: str | None
    response_text: str | None = None


@dataclass(frozen=True)
class SessionTurnResult:
    """Outcome of a single session turn, distinguishing new execution from replay."""

    outcome: SessionTurnOutcome
    execution_id: UUID | None = None
    response_text: str | None = None
    disposition: str | None = None
    workflow_result: WorkflowResult | None = None
    structured_result: dict[str, Any] | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    tool_used: str | None = None
    fast_path: bool = False


def _accepts_kwarg(fn: Callable[..., Any], kwarg_name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return True
    return kwarg_name in sig.parameters


def _extract_evidence_citations(workflow_result: WorkflowResult | None) -> list[dict[str, Any]]:
    if workflow_result is None or workflow_result.aggregated_outcome is None:
        return []
    citations: list[dict[str, Any]] = []
    for ref in getattr(workflow_result.aggregated_outcome, "evidence", ()) or ():
        source_type = getattr(ref, "source_type", None)
        identifier = getattr(ref, "identifier", None)
        summary = getattr(ref, "summary", None)
        if identifier or summary:
            citations.append(
                {
                    "source_type": str(source_type or "system"),
                    "identifier": str(identifier or ""),
                    "summary": str(summary or ""),
                }
            )
    return citations


def extract_final_assistant_response(result: WorkflowResult) -> str:
    """Extract and validate the final customer-facing AIMessage text from WorkflowResult."""
    messages = result.state.get("messages") if isinstance(result.state, dict) else None
    if not messages:
        raise MissingAssistantResponseError("Graph completed without any messages")

    last_msg = messages[-1]
    if not isinstance(last_msg, AIMessage):
        raise MissingAssistantResponseError(
            f"Final graph message must be AIMessage, got {type(last_msg).__name__}"
        )
    if not isinstance(last_msg.content, str) or not last_msg.content.strip():
        raise MissingAssistantResponseError("Final AIMessage content is empty")
    return last_msg.content


class SessionOrchestrationService:
    """Coordinate request acceptance, history loading, graph execution, and AI persistence."""

    def __init__(
        self,
        *,
        acceptance_service: RequestAcceptanceService,
        memory_repository: SessionMemoryRepository,
        context_assembler: ContextAssemblyService,
        graph: RequestGraphInvoker,
        approval_client: RefundApprovalClient | None = None,
        pagination_router: ConversationalPaginationRouter | None = None,
    ) -> None:
        self._acceptance = acceptance_service
        self._memory = memory_repository
        self._context_assembler = context_assembler
        self._graph = graph
        self._approval_client = approval_client
        self._pagination_router = pagination_router

    async def handle_turn(
        self,
        *,
        user_context: TrustedUserContext,
        auth_token: str | None = None,
        conversation_id: str,
        request_id: str,
        message_text: str,
        conversation_channel: ConversationChannel = "customer",
        ticket_id: str | None = None,
        job_id: str | None = None,
    ) -> SessionTurnResult:
        """Execute or replay one authenticated conversation turn."""
        scoped_conversation_id, resolved_channel = resolve_scoped_conversation_channel(
            conversation_id, conversation_channel
        )
        scope = TrustedRequestScope(
            org_id=user_context.org_id,
            user_id=user_context.id,
            conversation_id=scoped_conversation_id,
        )
        parsed_ticket_id = (
            ticket_id
            if isinstance(ticket_id, UUID)
            else (
                UUID(ticket_id.strip())
                if isinstance(ticket_id, str) and ticket_id.strip()
                else None
            )
        )
        inbound = InboundRequest(
            scope=scope,
            request_id=request_id,
            message=message_text,
            ticket_id=parsed_ticket_id,
        )
        try:
            acceptance = await self._acceptance.accept(inbound)
        except ConversationBusyError:
            return SessionTurnResult(outcome="conversation_busy")

        if acceptance.duplicate:
            exec_status = await self._memory.get_execution_status(
                execution_id=acceptance.execution_id,
                scope=scope,
            )
            if exec_status == "completed":
                replayed_text = await self._memory.get_assistant_response(
                    execution_id=acceptance.execution_id,
                    scope=scope,
                )
                if replayed_text is None:
                    raise MissingAssistantResponseError(
                        "Completed duplicate execution has no persisted assistant response"
                    )
                meta_loader = getattr(self._memory, "get_assistant_metadata", None)
                raw_meta = (
                    await meta_loader(execution_id=acceptance.execution_id, scope=scope)
                    if callable(meta_loader)
                    else None
                )
                replayed_structured = (
                    raw_meta.get("structured_result") if isinstance(raw_meta, Mapping) else None
                )
                replayed_citations = (
                    list(raw_meta.get("citations") or [])
                    if isinstance(raw_meta, Mapping)
                    else []
                )
                replayed_tool = (
                    raw_meta.get("tool_used") if isinstance(raw_meta, Mapping) else None
                )
                replayed_fast = (
                    bool(raw_meta.get("fast_path", False))
                    if isinstance(raw_meta, Mapping)
                    else False
                )
                return SessionTurnResult(
                    outcome="replayed",
                    execution_id=acceptance.execution_id,
                    response_text=replayed_text,
                    structured_result=(
                        dict(replayed_structured) if isinstance(replayed_structured, Mapping) else None
                    ),
                    citations=replayed_citations,
                    tool_used=str(replayed_tool) if replayed_tool else None,
                    fast_path=replayed_fast,
                )
            if exec_status == "waiting_for_approval":
                return SessionTurnResult(
                    outcome="waiting_for_approval",
                    execution_id=acceptance.execution_id,
                    disposition="waiting_for_approval",
                )
            if exec_status in _ACTIVE_STATUSES:
                return SessionTurnResult(
                    outcome="in_progress",
                    execution_id=acceptance.execution_id,
                )
            raise DuplicateExecutionNotReplayableError(
                f"Duplicate request cannot replay execution in status '{exec_status}'",
                execution_id=acceptance.execution_id,
                execution_status=exec_status,
            )

        execution_id = acceptance.execution_id
        lease_owner: str | None = None

        try:
            lease_owner = await self._memory.mark_running(execution_id=execution_id, scope=scope)
            assembled = await self._context_assembler.assemble_full_context(
                scope,
                current_message=message_text,
                exclude_message_id=acceptance.message_id,
            )

            if self._pagination_router is not None:
                fast_outcome = await self._pagination_router.maybe_handle(
                    scope=scope,
                    user_context=user_context,
                    message_text=message_text,
                    conversation_channel=resolved_channel,
                    conversation_context=assembled.messages,
                    ticket_id=str(parsed_ticket_id) if parsed_ticket_id else ticket_id,
                )
                if fast_outcome is not None:
                    metadata_payload: dict[str, Any] = {
                        "structured_result": fast_outcome.structured_result,
                        "citations": fast_outcome.citations,
                        "tool_used": fast_outcome.tool_used,
                        "fast_path": True,
                    }
                    fast_complete_kwargs: dict[str, object] = {
                        "execution_id": execution_id,
                        "scope": scope,
                        "content": fast_outcome.response_text,
                    }
                    if lease_owner is not None:
                        fast_complete_kwargs["lease_owner"] = lease_owner
                    if parsed_ticket_id is not None:
                        fast_complete_kwargs["ticket_id"] = parsed_ticket_id
                    if _accepts_kwarg(self._memory.complete_turn, "metadata_json"):
                        fast_complete_kwargs["metadata_json"] = metadata_payload
                    await self._memory.complete_turn(**fast_complete_kwargs)  # type: ignore[arg-type]
                    return SessionTurnResult(
                        outcome="executed",
                        execution_id=execution_id,
                        response_text=fast_outcome.response_text,
                        disposition="fast_path",
                        structured_result=fast_outcome.structured_result,
                        citations=fast_outcome.citations,
                        tool_used=fast_outcome.tool_used,
                        fast_path=True,
                    )

            thread_id = derive_thread_id(scope, channel=resolved_channel)
            has_existing_checkpoint = False
            if getattr(self._graph, "has_checkpointer", False) and hasattr(
                self._graph, "aget_state"
            ):
                snapshot = await self._graph.aget_state(thread_id=thread_id)
                checkpoint_values = getattr(snapshot, "values", None)
                if isinstance(checkpoint_values, Mapping) and checkpoint_values.get("messages"):
                    has_existing_checkpoint = True

            current_human = HumanMessage(content=message_text, id=str(acceptance.message_id))
            input_messages = (
                [current_human]
                if has_existing_checkpoint
                else [*assembled.messages, current_human]
            )
            graph_input = create_internal_graph_input(
                user_context=user_context,
                messages=input_messages,
                account_preferences=assembled.account_preferences,
                thread_id=thread_id,
                conversation_channel=resolved_channel,
                ticket_id=ticket_id,
            )
            idemp_scope = job_id or str(execution_id)
            auth_cm = request_auth_token(auth_token) if auth_token else nullcontext()
            with auth_cm, execution_idempotency_scope(idemp_scope):
                workflow_result = await self._graph.ainvoke(graph_input)

            if workflow_result.disposition == "waiting_for_approval":
                wait_kwargs: dict[str, object] = {"execution_id": execution_id, "scope": scope}
                if lease_owner is not None:
                    wait_kwargs["lease_owner"] = lease_owner
                await self._memory.mark_waiting_for_approval(**wait_kwargs)  # type: ignore[arg-type]
                return SessionTurnResult(
                    outcome="waiting_for_approval",
                    execution_id=execution_id,
                    disposition="waiting_for_approval",
                    workflow_result=workflow_result,
                )

            response_text = extract_final_assistant_response(workflow_result)
            citations = _extract_evidence_citations(workflow_result)
            structured_result = (
                dict(workflow_result.structured_result)
                if isinstance(getattr(workflow_result, "structured_result", None), Mapping)
                else None
            )
            if (
                structured_result is not None
                and structured_result.get("type") == "ticket_list"
                and self._pagination_router is not None
            ):
                await self._pagination_router.record_external_ticket_list(
                    scope=scope,
                    user_context=user_context,
                    structured_result=structured_result,
                )
            metadata_payload_norm: dict[str, Any] | None = None
            if structured_result is not None or citations:
                metadata_payload_norm = {
                    "structured_result": structured_result,
                    "citations": citations,
                    "fast_path": False,
                }
            complete_kwargs: dict[str, object] = {
                "execution_id": execution_id,
                "scope": scope,
                "content": response_text,
            }
            if lease_owner is not None:
                complete_kwargs["lease_owner"] = lease_owner
            if parsed_ticket_id is not None:
                complete_kwargs["ticket_id"] = parsed_ticket_id
            if metadata_payload_norm is not None and _accepts_kwarg(
                self._memory.complete_turn, "metadata_json"
            ):
                complete_kwargs["metadata_json"] = metadata_payload_norm
            await self._memory.complete_turn(**complete_kwargs)  # type: ignore[arg-type]
            return SessionTurnResult(
                outcome="executed",
                execution_id=execution_id,
                response_text=response_text,
                disposition=workflow_result.disposition,
                workflow_result=workflow_result,
                structured_result=structured_result,
                citations=citations,
            )
        except asyncio.CancelledError:
            cancel_kwargs: dict[str, object] = {"execution_id": execution_id, "scope": scope}
            if lease_owner is not None:
                cancel_kwargs["lease_owner"] = lease_owner
            await self._memory.mark_cancelled(**cancel_kwargs)  # type: ignore[arg-type]
            raise
        except Exception:
            fail_kwargs: dict[str, object] = {"execution_id": execution_id, "scope": scope}
            if lease_owner is not None:
                fail_kwargs["lease_owner"] = lease_owner
            await self._memory.mark_failed(**fail_kwargs)  # type: ignore[arg-type]
            raise

    async def recover_abandoned_turn(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        checkpointer: BaseCheckpointSaver | None = None,
        lease_ttl_seconds: float = DEFAULT_EXECUTION_LEASE_SECONDS,
        conversation_channel: ConversationChannel | None = None,
    ) -> ExecutionRecoveryResult:
        """Atomically inspect and claim/reconcile an abandoned execution for a trusted scope."""
        scoped_conversation_id, resolved_channel = resolve_scoped_conversation_channel(
            conversation_id, conversation_channel
        )
        scope = TrustedRequestScope(
            org_id=user_context.org_id,
            user_id=user_context.id,
            conversation_id=scoped_conversation_id,
        )
        thread_id = derive_thread_id(scope, channel=resolved_channel)
        has_checkpoint = False
        if checkpointer is not None:
            ckpt = await checkpointer.aget_tuple({"configurable": {"thread_id": thread_id}})
            has_checkpoint = ckpt is not None
        return await self._memory.recover_abandoned_execution(
            execution_id=execution_id,
            scope=scope,
            has_checkpoint=has_checkpoint,
            lease_ttl_seconds=lease_ttl_seconds,
        )

    async def resume_recovered_turn(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        lease_owner: str,
        auth_token: str | None = None,
        resume_value: object = None,
        conversation_channel: ConversationChannel | None = None,
    ) -> SessionTurnResult:
        """Resume a recovered checkpointed execution while preserving lease fencing."""
        if not isinstance(lease_owner, str) or not lease_owner.strip():
            raise ValueError("A valid recovery lease_owner token is required to resume")

        scoped_conversation_id, resolved_channel = resolve_scoped_conversation_channel(
            conversation_id, conversation_channel
        )
        scope = TrustedRequestScope(
            org_id=user_context.org_id,
            user_id=user_context.id,
            conversation_id=scoped_conversation_id,
        )
        thread_id = derive_thread_id(scope, channel=resolved_channel)
        try:
            auth_cm = request_auth_token(auth_token) if auth_token else nullcontext()
            with auth_cm, execution_idempotency_scope(str(execution_id)):
                workflow_result = await self._graph.aresume(  # type: ignore[attr-defined]
                    thread_id=thread_id,
                    resume_value=resume_value,
                )
            response_text = extract_final_assistant_response(workflow_result)
            await self._memory.complete_turn(
                execution_id=execution_id,
                scope=scope,
                content=response_text,
                lease_owner=lease_owner,
            )
            return SessionTurnResult(
                outcome="executed",
                execution_id=execution_id,
                response_text=response_text,
                disposition=workflow_result.disposition,
                workflow_result=workflow_result,
            )
        except asyncio.CancelledError:
            await self._memory.mark_cancelled(
                execution_id=execution_id,
                scope=scope,
                lease_owner=lease_owner,
            )
            raise
        except Exception:
            await self._memory.mark_failed(
                execution_id=execution_id,
                scope=scope,
                lease_owner=lease_owner,
            )
            raise

    async def submit_refund_decision(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        decision: Literal["approved", "rejected"],
        auth_token: str | None = None,
        approval_token: str | None = None,
        conversation_channel: ConversationChannel | None = None,
    ) -> SessionTurnResult:
        """Authorize approver, atomically claim waiting execution, and resume owner thread."""
        if decision not in ("approved", "rejected"):
            raise RefundApprovalDecisionError("decision must be 'approved' or 'rejected'")

        perms = set(user_context.permissions)
        if "*" not in perms and "refund.issue" not in perms:
            raise RefundApprovalAuthorizationError(
                "Caller is not authorized to approve or reject refunds"
            )

        if (
            decision == "approved"
            and not (isinstance(approval_token, str) and approval_token.strip())
            and self._approval_client is None
        ):
            raise RefundApprovalDecisionError(
                "A Backend-issued approval_token is required when approved"
            )

        scoped_conversation_id, expected_channel = resolve_scoped_conversation_channel(
            conversation_id, conversation_channel
        )
        owner_scope = await self._memory.resolve_waiting_execution_scope(
            execution_id=execution_id,
            org_id=user_context.org_id,
            conversation_id=scoped_conversation_id,
        )
        claim_owner: str | None = None
        if owner_scope is None:
            inspector = getattr(self._memory, "inspect_execution_for_decision", None)
            snapshot = (
                await inspector(
                    execution_id=execution_id,
                    org_id=user_context.org_id,
                    conversation_id=scoped_conversation_id,
                )
                if callable(inspector)
                else None
            )
            if snapshot is None:
                raise ExecutionTransitionError(
                    "Execution is not waiting for approval in the trusted organization scope"
                )
            if snapshot.status == "completed":
                if (
                    isinstance(snapshot.assistant_response, str)
                    and snapshot.assistant_response.strip()
                ):
                    return SessionTurnResult(
                        outcome="replayed",
                        execution_id=execution_id,
                        response_text=snapshot.assistant_response,
                    )
                raise ExecutionTransitionError(
                    "Completed execution has no persisted assistant response"
                )
            if snapshot.status == "running":
                if not snapshot.lease_expired:
                    raise ExecutionInProgressError(
                        "Execution is currently being resumed by an active worker"
                    )
                reclaimer = getattr(self._memory, "reclaim_expired_execution_for_approval", None)
                if not callable(reclaimer):
                    raise ExecutionTransitionError(
                        "Abandoned running execution cannot be reclaimed"
                    )
                owner_scope = snapshot.scope
                claim_owner = await reclaimer(
                    execution_id=execution_id,
                    scope=owner_scope,
                )
            else:
                raise ExecutionTransitionError(
                    "Execution is not waiting for approval in the trusted organization scope"
                )

        _, resolved_channel = resolve_scoped_conversation_channel(
            owner_scope.conversation_id, expected_channel
        )
        if claim_owner is None:
            claim_owner = await self._memory.claim_waiting_for_approval(
                execution_id=execution_id,
                scope=owner_scope,
            )
        thread_id = derive_thread_id(owner_scope, channel=resolved_channel)

        resolved_token: str | None = None
        if decision == "approved":
            try:
                if isinstance(approval_token, str) and approval_token.strip():
                    resolved_token = approval_token.strip()
                elif self._approval_client is not None:
                    snapshot = await self._graph.aget_state(thread_id=thread_id)  # type: ignore[attr-defined]
                    interrupts = getattr(snapshot, "interrupts", None) or ()
                    if not interrupts and getattr(snapshot, "tasks", None):
                        for task in snapshot.tasks:
                            if getattr(task, "interrupts", None):
                                interrupts = task.interrupts
                                break
                    if not interrupts:
                        raise RefundApprovalDecisionError(
                            "No pending refund approval interrupt found for thread"
                        )
                    raw_val = getattr(interrupts[0], "value", interrupts[0])
                    inv_id = UUID(str(raw_val["invoice_id"]))
                    amt = Decimal(str(raw_val["amount"]))
                    approved = await self._approval_client.approve_refund(
                        invoice_id=inv_id,
                        amount=amt,
                        auth_token=auth_token,
                    )
                    resolved_token = approved.approval_token
                else:
                    raise RefundApprovalDecisionError(
                        "A Backend-issued approval_token is required when approved"
                    )
            except BaseException:
                try:
                    await self._memory.mark_waiting_for_approval(
                        execution_id=execution_id,
                        scope=owner_scope,
                        lease_owner=claim_owner,
                    )
                except Exception:
                    pass
                raise

        bound_token = resolved_token if decision == "approved" else None
        try:
            auth_cm = request_auth_token(auth_token) if auth_token else nullcontext()
            with (
                auth_cm,
                request_approval_token(bound_token),
                execution_idempotency_scope(str(execution_id)),
            ):
                workflow_result = await self._graph.aresume(  # type: ignore[attr-defined]
                    thread_id=thread_id,
                    resume_value={"decision": decision},
                )
            response_text = extract_final_assistant_response(workflow_result)
            await self._memory.complete_turn(
                execution_id=execution_id,
                scope=owner_scope,
                content=response_text,
                lease_owner=claim_owner,
            )
            return SessionTurnResult(
                outcome="executed",
                execution_id=execution_id,
                response_text=response_text,
                disposition=workflow_result.disposition,
                workflow_result=workflow_result,
            )
        except asyncio.CancelledError:
            await self._memory.mark_cancelled(
                execution_id=execution_id,
                scope=owner_scope,
                lease_owner=claim_owner,
            )
            raise
        except _TRANSIENT_RESUME_EXCEPTIONS:
            # Transient failure: revert to waiting_for_approval when still claimed so retry
            # can safely resume without creating a duplicate execution or DLQ conflict.
            try:
                await self._memory.mark_waiting_for_approval(
                    execution_id=execution_id,
                    scope=owner_scope,
                    lease_owner=claim_owner,
                )
            except Exception:
                pass
            raise
        except Exception:
            await self._memory.mark_failed(
                execution_id=execution_id,
                scope=owner_scope,
                lease_owner=claim_owner,
            )
            raise

    async def get_turn_status(
        self,
        *,
        user_context: TrustedUserContext,
        conversation_id: str,
        execution_id: UUID,
        conversation_channel: ConversationChannel | None = None,
    ) -> SessionTurnStatusResult:
        """Return scoped execution status and final response when completed."""
        scoped_conversation_id, _ = resolve_scoped_conversation_channel(
            conversation_id, conversation_channel
        )
        scope = TrustedRequestScope(
            org_id=user_context.org_id,
            user_id=user_context.id,
            conversation_id=scoped_conversation_id,
        )
        status = await self._memory.get_execution_status(
            execution_id=execution_id,
            scope=scope,
        )
        response_text: str | None = None
        if status == "completed":
            response_text = await self._memory.get_assistant_response(
                execution_id=execution_id,
                scope=scope,
            )
        return SessionTurnStatusResult(
            execution_id=execution_id,
            status=status,
            response_text=response_text,
        )
