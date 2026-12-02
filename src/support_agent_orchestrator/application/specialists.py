"""Injected specialist nodes for AGT-1.2."""

import json
from collections.abc import Mapping
from typing import Any, Literal
from uuid import uuid4

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from support_agent_orchestrator.application.prompts import (
    AgentName,
    build_specialist_instruction,
)
from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.execution import TaskResult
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


class SpecialistNode:
    """Async specialist node that appends exactly one generated AI message."""

    def __init__(
        self,
        agent_name: AgentName,
        generator: AgentResponseGenerator,
        task_executor: SpecialistToolDecisionExecutor | None = None,
    ) -> None:
        self.agent_name = agent_name
        self._generator = generator
        self._task_executor = task_executor

    async def __call__(self, state: AgentState) -> dict[str, list[AIMessage]]:
        self._validate_state(state)
        try:
            context = validate_internal_user_context(state["user_context"])
        except ValueError:
            raise SpecialistContextError("Specialist state has invalid user context") from None
        messages = _bounded_specialist_context(state["messages"])
        request = GenerationRequest(
            system_instruction=build_specialist_instruction(self.agent_name, context),
            messages=messages,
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
            return {"messages": [AIMessage(content=result.strip())]}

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

        current_request = next(
            (message.content for message in reversed(messages) if message.role == "human"),
            "Execute the requested specialist operation",
        )
        objective = current_request[:500].strip() or "Execute the requested specialist operation"
        task_request = SpecialistTaskRequest(
            task_id=f"quick_{self.agent_name}_{uuid4().hex[:8]}",
            specialist=self.agent_name,
            objective=objective,
            expected_outputs=("Verified MCP tool result",),
            user_context=context,
        )

        task_result = await self._task_executor.execute_tool_decision(
            task_request,
            tool_name.strip(),
            dict(arguments),
        )
        return {"messages": [AIMessage(content=_format_quick_context_task_result(task_result))]}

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

    error_code = task_result.safe_error_code
    if error_code == "UNAUTHORIZED":
        return "Authentication is required before this operation can be completed."
    if error_code == "FORBIDDEN":
        return "You do not have permission to perform this operation."
    if error_code == "NOT_FOUND":
        return "The requested record could not be found or is outside your accessible scope."
    if error_code == "VALIDATION_ERROR":
        return (
            "The requested operation could not be completed because "
            "the tool arguments were invalid."
        )
    if error_code == "REQUIRES_APPROVAL":
        return "This operation requires approval before it can be completed."
    if error_code in ("MCP_UNAVAILABLE", "SERVICE_UNAVAILABLE", "BACKEND_UNAVAILABLE"):
        return "The supporting service is currently unavailable. Please try again later."
    return "The requested operation could not be completed at this time."


def build_specialist_nodes(
    *,
    triage: AgentResponseGenerator,
    knowledge: AgentResponseGenerator,
    billing: AgentResponseGenerator,
    task_executor: SpecialistToolDecisionExecutor | None = None,
) -> dict[Literal["triage", "knowledge", "billing"], SpecialistNode]:
    """Build the three independently injected specialist nodes."""

    return {
        "triage": SpecialistNode("triage", triage, task_executor),
        "knowledge": SpecialistNode("knowledge", knowledge, task_executor),
        "billing": SpecialistNode("billing", billing, task_executor),
    }
