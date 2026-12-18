"""Application service for safe, idempotent ticket escalation transcript handoff."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

from support_agent_orchestrator.domain.context import ConversationChannel, TrustedUserContext
from support_agent_orchestrator.domain.planning import WorkflowResult
from support_agent_orchestrator.ports.mcp import MCPClientError, MCPToolClient


class EscalationIsolationError(PermissionError):
    """Raised when private copilot messages are attempted to be copied to customer tickets."""


class EscalationHandoffError(RuntimeError):
    """Raised when creating an escalation ticket fails."""


class EscalationCustomerScopeError(EscalationHandoffError):
    """Raised when staff escalation has no authoritative customer_id to assign."""


_NON_ESCALATING_ERROR_CODES = frozenset(
    {
        "FORBIDDEN",
        "UNAUTHORIZED",
        "NOT_FOUND",
        "CONFLICT",
        "VALIDATION_ERROR",
        "BAD_REQUEST",
        "REQUIRES_APPROVAL",
        "DOMAIN_REFUSED",
    }
)

_OPERATIONAL_FAILURE_CODES = frozenset(
    {
        "PROVIDER_FAILURE",
        "SERVICE_UNAVAILABLE",
        "BACKEND_UNAVAILABLE",
        "MCP_UNAVAILABLE",
        "MCP_PROTOCOL_ERROR",
        "INTERNAL_ERROR",
        "INTERNAL_FAILURE",
    }
)


def should_escalate_workflow(
    workflow_result: WorkflowResult | None,
    *,
    conversation_channel: ConversationChannel,
) -> tuple[bool, str | None]:
    """Centrally decide whether a workflow outcome requires human ticket escalation."""
    if conversation_channel == "copilot" or workflow_result is None:
        return False, None

    if workflow_result.disposition in (
        "waiting_for_approval",
        "clarification_required",
        "conversational",
        "domain_refused",
    ):
        return False, None

    if workflow_result.disposition == "unsupported":
        return True, "unsupported_request"

    outcome = workflow_result.aggregated_outcome
    if outcome is not None:
        if getattr(outcome, "disposition", None) != "failed":
            return False, None
        task_outcomes = getattr(outcome, "task_outcomes", ()) or ()
        failed_codes = [
            getattr(item, "safe_error_code", None)
            for item in task_outcomes
            if getattr(item, "status", None) == "failed"
        ]
        if (
            any(
                code in _OPERATIONAL_FAILURE_CODES or code not in _NON_ESCALATING_ERROR_CODES
                for code in failed_codes
            )
            or not failed_codes
        ):
            return True, "deep_workflow_failed"
        return False, None

    last_task = getattr(workflow_result, "last_task_result", None)
    if last_task is not None:
        if last_task.status == "succeeded":
            return False, None
        if last_task.status == "failed":
            if last_task.safe_error_code in _NON_ESCALATING_ERROR_CODES:
                return False, None
            return True, "specialist_execution_failed"
        return False, None

    return False, None


@dataclass(frozen=True)
class EscalationResult:
    """Outcome of escalation ticket creation and ordered dialogue transcript handoff."""

    ticket_id: str
    copied_message_count: int
    partial_errors: tuple[str, ...] = ()


class EscalationHandoffService:
    """Create a support ticket on unresolved AI escalation and copy prior public turns."""

    def __init__(self, mcp_client: MCPToolClient) -> None:
        self._mcp_client = mcp_client

    async def escalate_conversation(
        self,
        *,
        job_id: str,
        user_context: TrustedUserContext,
        conversation_channel: ConversationChannel,
        title: str,
        summary_description: str,
        messages: Sequence[AnyMessage],
        category: str = "general",
        priority: str = "medium",
        customer_id: str | None = None,
        source_ticket_id: str | None = None,
    ) -> EscalationResult:
        """Create an escalation ticket and copy ordered customer/AI messages via MCP."""
        if conversation_channel == "copilot":
            raise EscalationIsolationError(
                "Private copilot conversations must never be escalated or copied into "
                "customer tickets."
            )

        clean_job = job_id.strip()
        if not clean_job:
            raise ValueError("A stable job_id is required for idempotent escalation handoff.")

        resolved_customer_id = (
            customer_id.strip()
            if isinstance(customer_id, str) and customer_id.strip()
            else (str(user_context.customer_id) if user_context.customer_id is not None else None)
        )
        if resolved_customer_id is None and user_context.has_permission("ticket.write:org"):
            if isinstance(source_ticket_id, str) and source_ticket_id.strip():
                resolved_customer_id = await self._resolve_customer_id_from_ticket(
                    ticket_id=source_ticket_id.strip(),
                    user_context=user_context,
                )

        # 1. Create escalation ticket idempotently
        create_args: dict[str, object] = {
            "title": title.strip()[:255],
            "description": summary_description.strip(),
            "category": category,
            "priority": priority,
            "channel": "chat",
        }
        if resolved_customer_id is not None and user_context.has_permission("ticket.write:org"):
            create_args["customer_id"] = resolved_customer_id

        create_key = f"{clean_job}:escalation:create_ticket"
        try:
            create_res = await self._mcp_client.call_tool(
                "create_ticket",
                create_args,
                user_context=user_context,
                idempotency_key=create_key,
            )
        except MCPClientError as exc:
            raise EscalationHandoffError(
                f"Failed to create escalation ticket ({exc.code})."
            ) from exc

        if not getattr(create_res, "success", False) or getattr(create_res, "is_error", False):
            err = getattr(create_res, "error", None) or {}
            err_code = str(err.get("code") or "INTERNAL_ERROR")
            if (
                err_code == "VALIDATION_ERROR"
                and resolved_customer_id is None
                and user_context.has_permission("ticket.write:org")
            ):
                raise EscalationCustomerScopeError(
                    "Staff escalation requires an authoritative customer_id from user context or "
                    "source ticket."
                )
            raise EscalationHandoffError(f"Escalation create_ticket failed ({err_code}).")

        data = getattr(create_res, "data", None) or {}
        ticket_id = str(data.get("id") or data.get("ticket_id") or "").strip()
        if not ticket_id:
            raise EscalationHandoffError("Escalation create_ticket response omitted ticket_id.")

        return await self.handoff_transcript_to_ticket(
            job_id=clean_job,
            ticket_id=ticket_id,
            user_context=user_context,
            conversation_channel=conversation_channel,
            messages=messages,
        )

    async def handoff_transcript_to_ticket(
        self,
        *,
        job_id: str,
        ticket_id: str,
        user_context: TrustedUserContext,
        conversation_channel: ConversationChannel,
        messages: Sequence[AnyMessage],
    ) -> EscalationResult:
        """Copy ordered public customer/AI turns onto an existing escalation ticket."""
        if conversation_channel == "copilot":
            raise EscalationIsolationError(
                "Private copilot conversations must never be escalated or copied into "
                "customer tickets."
            )

        clean_job = job_id.strip()
        if not clean_job:
            raise ValueError("A stable job_id is required for idempotent escalation handoff.")
        clean_ticket = ticket_id.strip()
        if not clean_ticket:
            raise EscalationHandoffError("Ticket ID is required for transcript handoff.")

        # Copy only public customer/AI turns sequentially with deterministic idempotency keys
        public_turns: list[tuple[str, str]] = []
        for msg in messages:
            if not isinstance(msg, (HumanMessage, AIMessage)):
                continue
            extra = getattr(msg, "additional_kwargs", None) or {}
            if extra.get("is_private_copilot") or extra.get("is_draft"):
                continue
            body = msg.content.strip() if isinstance(msg.content, str) else ""
            if not body:
                continue
            sender_type = "customer" if isinstance(msg, HumanMessage) else "ai_agent"
            public_turns.append((sender_type, body[:10000]))

        copied = 0
        partial_errors: list[str] = []
        for idx, (sender_type, body) in enumerate(public_turns):
            msg_key = f"{clean_job}:escalation:msg:{idx}"
            try:
                msg_res = await self._mcp_client.call_tool(
                    "add_ticket_message",
                    {
                        "ticket_id": clean_ticket,
                        "body": body,
                        "sender_type": sender_type,
                    },
                    user_context=user_context,
                    idempotency_key=msg_key,
                )
            except MCPClientError as exc:
                partial_errors.append(f"msg:{idx}:{exc.code}")
                continue

            if not getattr(msg_res, "success", False) or getattr(msg_res, "is_error", False):
                err = getattr(msg_res, "error", None) or {}
                partial_errors.append(f"msg:{idx}:{err.get('code', 'INTERNAL_ERROR')}")
                continue
            copied += 1

        return EscalationResult(
            ticket_id=clean_ticket,
            copied_message_count=copied,
            partial_errors=tuple(partial_errors),
        )

    async def _resolve_customer_id_from_ticket(
        self,
        *,
        ticket_id: str,
        user_context: TrustedUserContext,
    ) -> str | None:
        try:
            ticket_res = await self._mcp_client.call_tool(
                "get_ticket_details",
                {"ticket_id": ticket_id},
                user_context=user_context,
            )
        except MCPClientError:
            return None

        if not getattr(ticket_res, "success", False) or getattr(ticket_res, "is_error", False):
            return None
        data = getattr(ticket_res, "data", None)
        if not isinstance(data, Mapping):
            return None
        raw_cust = data.get("customer_id")
        return str(raw_cust).strip() if isinstance(raw_cust, str) and raw_cust.strip() else None
