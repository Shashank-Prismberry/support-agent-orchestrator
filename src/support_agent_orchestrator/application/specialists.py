"""Injected specialist nodes for AGT-1.2."""

import asyncio
import hashlib
import json
from collections.abc import Mapping
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage
from langgraph.config import get_config
from langgraph.types import interrupt

from support_agent_orchestrator.application.knowledge import KnowledgeRetrievalService
from support_agent_orchestrator.application.prompts import (
    AgentName,
    build_specialist_instruction,
    format_account_preferences_context,
    format_knowledge_retrieval_context,
)
from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.execution import EvidenceRef, TaskResult
from support_agent_orchestrator.domain.input import validate_internal_user_context
from support_agent_orchestrator.domain.state import AgentState, sanitize_messages
from support_agent_orchestrator.ports.agents import AgentResponseGenerator, GenerationRequest
from support_agent_orchestrator.ports.analysis import (
    MAX_CONTEXT_CHARACTERS,
    MAX_CONTEXT_MESSAGE_CHARACTERS,
    MAX_CONTEXT_MESSAGES,
    MAX_CURRENT_REQUEST_CHARACTERS,
)
from support_agent_orchestrator.ports.execution import (
    SpecialistTaskRequest,
    SpecialistToolDecisionExecutor,
)
from support_agent_orchestrator.ports.routing import RoutingMessage


class SpecialistExecutionError(RuntimeError):
    """Safe specialist failure without provider details."""


class SpecialistContextError(ValueError):
    """Raised when a specialist receives a mismatched or invalid state."""


MAX_SPECIALIST_CONTEXT_MESSAGES = MAX_CONTEXT_MESSAGES
MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS = MAX_CONTEXT_MESSAGE_CHARACTERS
MAX_SPECIALIST_CONTEXT_CHARACTERS = MAX_CONTEXT_CHARACTERS
MAX_SPECIALIST_CURRENT_REQUEST_CHARACTERS = MAX_CURRENT_REQUEST_CHARACTERS
SPECIALIST_CONTEXT_TRUNCATION_MARKER = "[Earlier message truncated] "


def _parse_structured_tool_decision(result: object) -> Mapping[str, Any] | None:
    """Normalize a generator dictionary or JSON tool directive without executing it."""
    if isinstance(result, str):
        stripped = result.strip()
        if not stripped.startswith("{"):
            return None
        try:
            payload = json.loads(stripped)
        except json.JSONDecodeError:
            raise SpecialistExecutionError("Malformed structured tool decision") from None
    elif isinstance(result, Mapping):
        payload = result
    else:
        return None

    if not isinstance(payload, Mapping):
        raise SpecialistExecutionError("Malformed structured tool decision")

    tool_name = payload.get("tool_name")
    if not isinstance(tool_name, str) or not tool_name.strip():
        raise SpecialistExecutionError("The specialist tool decision is missing tool_name")
    arguments = payload.get("arguments")
    if not isinstance(arguments, Mapping):
        raise SpecialistExecutionError("The specialist tool arguments are invalid")
    return payload


def _in_langgraph_runnable() -> bool:
    try:
        get_config()
        return True
    except Exception:
        return False


class SpecialistNode:
    """Async specialist node that appends exactly one generated AI message."""

    def __init__(
        self,
        agent_name: AgentName,
        generator: AgentResponseGenerator,
        task_executor: SpecialistToolDecisionExecutor | None = None,
        knowledge_service: KnowledgeRetrievalService | None = None,
    ) -> None:
        self.agent_name = agent_name
        self._generator = generator
        self._task_executor = task_executor
        self._knowledge_service = knowledge_service

    async def __call__(self, state: AgentState) -> dict[str, Any]:
        self._validate_state(state)
        try:
            context = validate_internal_user_context(state["user_context"])
        except ValueError:
            raise SpecialistContextError("Specialist state has invalid user context") from None
        messages = _bounded_specialist_context(state["messages"])
        kb_evidence: tuple[EvidenceRef, ...] = ()
        kb_task_id: str | None = None
        if self.agent_name == "knowledge" and self._knowledge_service is not None:
            current_query = next(
                (msg.content for msg in reversed(messages) if msg.role == "human"),
                "",
            ).strip()
            turn_index = sum(1 for msg in messages if msg.role == "human")
            kb_task_id = f"quick_knowledge_{turn_index}_kb"
            if current_query:
                try:
                    kb_result = await self._knowledge_service.retrieve(
                        current_query,
                        user_context=context,
                        limit=5,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    raw_code = getattr(exc, "code", None)
                    code = (
                        raw_code
                        if raw_code
                        in {
                            "UNAUTHORIZED",
                            "FORBIDDEN",
                            "VALIDATION_ERROR",
                            "SERVICE_UNAVAILABLE",
                            "INTERNAL_ERROR",
                        }
                        else "SERVICE_UNAVAILABLE"
                    )
                    safe_msg = format_safe_error_message(code)
                    failed_task = TaskResult(
                        task_id=kb_task_id,
                        status="failed",
                        summary=safe_msg,
                        safe_error_code=code,
                        evidence=(),
                    )
                    return {
                        "messages": [AIMessage(content=safe_msg)],
                        "last_task_result": failed_task,
                    }

                kb_evidence = tuple(
                    EvidenceRef(
                        source_type="kb_passage",
                        identifier=str(p.document_id),
                        summary=f"{p.title}: {p.content}"[:500],
                    )
                    for p in kb_result.results[:5]
                )
                kb_context = format_knowledge_retrieval_context(kb_result)
                messages = (
                    *messages[:-1],
                    RoutingMessage(role="human", content=kb_context),
                    messages[-1],
                )

        raw_preferences = state.get("account_preferences", ())
        presentation_context = format_account_preferences_context(
            raw_preferences if isinstance(raw_preferences, (tuple, list)) else ()
        )
        raw_channel = state.get("conversation_channel", "customer")
        channel: ConversationChannel = "copilot" if raw_channel == "copilot" else "customer"
        system_instruction = build_specialist_instruction(self.agent_name, context, channel=channel)
        if self.agent_name == "knowledge" and self._knowledge_service is None:
            system_instruction = (
                f"{system_instruction}\n\n"
                "[KNOWLEDGE RETRIEVAL UNAVAILABLE: No knowledge-base passages were retrieved "
                "because the knowledge base service is not configured. Do NOT fabricate "
                "company-specific SLAs, uptime percentages, credit percentages, refund limits, "
                "contractual terms, or internal policies. State clearly that the knowledge base "
                "is currently unavailable to verify company policies and offer human escalation "
                "or clarification.]"
            )
        request = GenerationRequest(
            system_instruction=system_instruction,
            messages=messages,
            presentation_context=presentation_context,
        )

        result: object | None = None
        provider_failed = False
        try:
            result = await self._generator.generate(request)
        except Exception:
            provider_failed = True
        if provider_failed:
            raise SpecialistExecutionError("The specialist generator failed")

        structured_decision = _parse_structured_tool_decision(result)
        if structured_decision is not None:
            return await self._execute_tool_decision(
                result=structured_decision,
                messages=messages,
                context=context,
            )

        if isinstance(result, str):
            if not result.strip():
                raise SpecialistExecutionError("The specialist generator returned invalid output")
            cleaned = result.strip()
            update: dict[str, Any] = {"messages": [AIMessage(content=cleaned)]}
            if kb_task_id is not None:
                update["last_task_result"] = TaskResult(
                    task_id=kb_task_id,
                    status="succeeded",
                    summary=cleaned[:1000],
                    evidence=kb_evidence,
                )
            return update

        if isinstance(result, Mapping):
            return await self._execute_tool_decision(
                result=result,
                messages=messages,
                context=context,
            )

        raise SpecialistExecutionError("The specialist generator returned invalid output")

    async def _execute_tool_decision(
        self,
        *,
        result: Mapping[str, Any],
        messages: tuple[RoutingMessage, ...],
        context: TrustedUserContext,
    ) -> dict[str, list[AIMessage]]:
        if self._task_executor is None:
            raise SpecialistExecutionError("MCP tool execution is not configured")

        tool_name = result.get("tool_name")
        arguments = result.get("arguments")
        if not isinstance(tool_name, str) or not tool_name.strip():
            raise SpecialistExecutionError("The specialist tool decision is invalid")
        if not isinstance(arguments, Mapping):
            raise SpecialistExecutionError("The specialist tool arguments are invalid")

        clean_tool_name = tool_name.strip()
        call_arguments = dict(arguments)
        current_request = next(
            (message.content for message in reversed(messages) if message.role == "human"),
            "Execute the requested specialist operation",
        )
        objective = current_request[:500].strip() or "Execute the requested specialist operation"
        turn_index = sum(1 for message in messages if message.role == "human")
        operation_digest = hashlib.sha256(
            f"{self.agent_name}:{clean_tool_name}:{turn_index}:{len(messages)}:{current_request}".encode()
        ).hexdigest()[:12]
        deterministic_task_id = f"quick_{self.agent_name}_{turn_index}_{operation_digest}"

        approval_update: dict[str, object] = {}
        if clean_tool_name == "issue_refund":
            from support_agent_orchestrator.application.specialist_executor import (
                derive_operation_idempotency_key,
                extract_pending_refund_approval,
                get_execution_idempotency_job_id,
                get_request_approval_token,
                validate_tool_arguments,
            )

            if (
                call_arguments.get("idempotency_key") is None
                or not str(call_arguments.get("idempotency_key")).strip()
            ):
                derived_refund_key = derive_operation_idempotency_key(
                    job_id=get_execution_idempotency_job_id(),
                    operation_id=f"{deterministic_task_id}:{clean_tool_name}",
                )
                if derived_refund_key is not None:
                    call_arguments["idempotency_key"] = derived_refund_key

            validation_err = validate_tool_arguments(clean_tool_name, call_arguments)
            if validation_err is not None:
                validation_failure = TaskResult(
                    task_id=deterministic_task_id,
                    status="failed",
                    summary=validation_err,
                    safe_error_code="VALIDATION_ERROR",
                    evidence=(),
                )
                return {
                    "messages": [
                        AIMessage(
                            content=_format_quick_context_task_result(validation_failure)
                        )
                    ],
                    "last_task_result": validation_failure,
                }

            if get_request_approval_token() is None:
                pending = extract_pending_refund_approval(call_arguments)
                if pending is not None and _in_langgraph_runnable():
                    decision_payload = interrupt(
                        {
                            "type": "refund_approval_required",
                            "invoice_id": str(pending.invoice_id),
                            "amount": str(pending.amount),
                            "reason": pending.reason,
                            "idempotency_key": pending.idempotency_key,
                        }
                    )
                    if (
                        not isinstance(decision_payload, Mapping)
                        or decision_payload.get("decision") != "approved"
                    ):
                        return {
                            "approval_status": "rejected",
                            "messages": [
                                AIMessage(
                                    content=(
                                        "The refund request was rejected and will not be processed."
                                    )
                                )
                            ],
                        }
                    if get_request_approval_token() is None:
                        raise SpecialistExecutionError(
                            "Approved refund resume requires a valid approval token"
                        )
                    approval_update["approval_status"] = "approved"

        task_request = SpecialistTaskRequest(
            task_id=deterministic_task_id,
            specialist=self.agent_name,
            objective=objective,
            expected_outputs=("Verified MCP tool result",),
            user_context=context,
        )

        task_result = await self._task_executor.execute_tool_decision(
            task_request,
            clean_tool_name,
            call_arguments,
        )
        return {
            **approval_update,
            "messages": [AIMessage(content=_format_quick_context_task_result(task_result))],
            "last_task_result": task_result,
        }

    def _validate_state(self, state: Mapping[str, object]) -> None:
        if not isinstance(state, Mapping):
            raise SpecialistContextError("Specialist state is malformed")
        if "active_agent" not in state or "user_context" not in state or "messages" not in state:
            raise SpecialistContextError("Specialist state is missing required fields")
        if state["active_agent"] != self.agent_name:
            raise SpecialistContextError("The active agent does not match the specialist")
        if not isinstance(state["user_context"], Mapping) and not hasattr(
            state["user_context"], "model_dump"
        ):
            raise SpecialistContextError("Specialist state has invalid user context")
        messages = state["messages"]
        if isinstance(messages, (str, bytes)) or not isinstance(messages, list):
            raise SpecialistContextError("Specialist state has invalid messages")


def _bounded_specialist_context(messages: list[AnyMessage]) -> tuple[RoutingMessage, ...]:
    """Prepare one current request and bounded earlier human/assistant turns."""

    current_index = next(
        (
            index
            for index in range(len(messages) - 1, -1, -1)
            if isinstance(messages[index], HumanMessage)
        ),
        None,
    )
    if current_index is None:
        raise SpecialistContextError("Specialist state has no current user request")

    current_request = messages[current_index]
    prior_turns = tuple(
        message
        for message in messages[:current_index]
        if isinstance(message, (HumanMessage, AIMessage))
    )[-MAX_SPECIALIST_CONTEXT_MESSAGES:]
    sanitized = sanitize_messages([*prior_turns, current_request])
    sanitized_current = sanitized[-1]
    current_text = sanitized_current.content
    if not current_text.strip():
        raise SpecialistContextError("Specialist state has an empty current request")
    if len(current_text) > MAX_SPECIALIST_CURRENT_REQUEST_CHARACTERS:
        raise SpecialistContextError("Specialist current request exceeds the size limit")

    bounded_prior: list[RoutingMessage] = []
    remaining = MAX_SPECIALIST_CONTEXT_CHARACTERS
    for message in reversed(sanitized[:-1]):
        if len(bounded_prior) >= MAX_SPECIALIST_CONTEXT_MESSAGES or remaining <= 0:
            break
        content = message.content
        content_limit = min(MAX_SPECIALIST_CONTEXT_MESSAGE_CHARACTERS, remaining)
        if len(content) > content_limit:
            marker_length = len(SPECIALIST_CONTEXT_TRUNCATION_MARKER)
            if content_limit <= marker_length:
                continue
            content = (
                SPECIALIST_CONTEXT_TRUNCATION_MARKER + content[-(content_limit - marker_length) :]
            )
        else:
            content = content[-content_limit:]
        if not content.strip():
            continue
        bounded_prior.append(RoutingMessage(role=message.type, content=content))
        remaining -= len(content)

    bounded_prior.reverse()
    bounded_prior.append(RoutingMessage(role="human", content=current_text))
    return tuple(bounded_prior)


_UNAVAILABLE_SAFE_MESSAGE = (
    "The supporting service is currently unavailable. Please try again later."
)
_CUSTOMER_SAFE_ERROR_MESSAGES: dict[str, str] = {
    "BAD_REQUEST": "The requested operation cannot be processed due to business rules.",
    "UNAUTHORIZED": "Authentication is required before this operation can be completed.",
    "FORBIDDEN": "You do not have permission to perform this operation.",
    "NOT_FOUND": "The requested record could not be found or is outside your accessible scope.",
    "CONFLICT": "The requested operation conflicts with the current record state.",
    "VALIDATION_ERROR": (
        "The requested operation could not be completed because the tool arguments were invalid."
    ),
    "REQUIRES_APPROVAL": "This operation requires approval before it can be completed.",
    "APPROVAL_REJECTED": "The refund request was rejected and will not be processed.",
    "APPROVAL_EXPIRED": "The refund approval expired and the refund was not processed.",
    "CONDITION_EVALUATION_ERROR": (
        "The requested operation could not be evaluated safely from prior task outputs."
    ),
    "TASK_TIMEOUT": (
        "The requested operation timed out before completion; "
        "its final status requires verification."
    ),
    "MCP_UNAVAILABLE": _UNAVAILABLE_SAFE_MESSAGE,
    "SERVICE_UNAVAILABLE": _UNAVAILABLE_SAFE_MESSAGE,
    "BACKEND_UNAVAILABLE": _UNAVAILABLE_SAFE_MESSAGE,
    "MCP_PROTOCOL_ERROR": _UNAVAILABLE_SAFE_MESSAGE,
    "INTERNAL_ERROR": "The requested operation failed due to an internal error.",
}
_DEFAULT_SAFE_ERROR_MESSAGE = "The requested operation could not be completed at this time."


def format_safe_error_message(error_code: str | None) -> str:
    """Return a deterministic, customer-safe refusal or error message for a structured code."""
    if not error_code:
        return _DEFAULT_SAFE_ERROR_MESSAGE
    return _CUSTOMER_SAFE_ERROR_MESSAGES.get(error_code, _DEFAULT_SAFE_ERROR_MESSAGE)


def _format_quick_context_task_result(task_result: TaskResult) -> str:
    """Convert a terminal specialist task result into a safe customer-facing response."""
    if task_result.status == "succeeded":
        summary = task_result.summary.strip()
        if task_result.evidence:
            references = ", ".join(
                f"[{evidence.source_type}:{evidence.identifier}]"
                for evidence in task_result.evidence
            )
            if summary:
                return f"{summary}\n\nVerified references: {references}"
            return (
                "The requested operation completed successfully.\n\n"
                f"Verified references: {references}"
            )
        return summary or "The requested operation completed successfully."

    return format_safe_error_message(task_result.safe_error_code)


def build_specialist_nodes(
    *,
    triage: AgentResponseGenerator,
    knowledge: AgentResponseGenerator,
    billing: AgentResponseGenerator,
    task_executor: SpecialistToolDecisionExecutor | None = None,
    knowledge_service: KnowledgeRetrievalService | None = None,
) -> dict[Literal["triage", "knowledge", "billing"], SpecialistNode]:
    """Build the three independently injected specialist nodes."""

    return {
        "triage": SpecialistNode("triage", triage, task_executor),
        "knowledge": SpecialistNode(
            "knowledge",
            knowledge,
            task_executor,
            knowledge_service=knowledge_service,
        ),
        "billing": SpecialistNode("billing", billing, task_executor),
    }
