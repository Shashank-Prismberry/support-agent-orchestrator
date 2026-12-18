"""Supervisor node that performs intent routing only."""

from collections.abc import Mapping

from langchain_core.messages import AnyMessage

from support_agent_orchestrator.domain.input import validate_internal_user_context
from support_agent_orchestrator.domain.state import ActiveAgent, AgentState, sanitize_messages
from support_agent_orchestrator.ports.routing import (
    RoutingInput,
    RoutingMessage,
    SupervisorRouter,
    SupervisorRoutingError,
)

_SUPPORTED_DESTINATIONS: frozenset[str] = frozenset({"triage", "knowledge", "billing"})
_DEFAULT_DESTINATION: ActiveAgent = "triage"


class InvalidTrustedContextError(ValueError):
    """Raised when graph state did not originate from the trusted boundary."""


class Supervisor:
    """Route a request to a specialist without executing specialist work."""

    def __init__(self, router: SupervisorRouter) -> None:
        self._router = router

    async def aroute(self, state: AgentState) -> dict[str, ActiveAgent]:
        self._require_trusted_context(state)
        raw_ticket_id = state.get("ticket_id")
        active_ticket_id = (
            raw_ticket_id.strip()
            if isinstance(raw_ticket_id, str) and raw_ticket_id.strip()
            else None
        )
        intent, required_specialists = _extract_analysis_hints(state.get("analyzed_request"))
        routing_input = _create_routing_input(
            sanitize_messages(state["messages"]),
            active_ticket_id=active_ticket_id,
            intent=intent,
            required_specialists=required_specialists,
        )

        destination: object | None = None
        provider_failed = False
        rate_limited = False
        try:
            destination = await self._router.route(routing_input)
        except Exception as exc:
            provider_failed = True
            rate_limited = "RateLimitError" in f"{type(exc).__name__} {exc}"

        if provider_failed:
            suffix = " (RateLimitError)" if rate_limited else ""
            raise SupervisorRoutingError(f"The routing provider failed{suffix}")

        normalized = self._normalize_destination(destination)
        if len(required_specialists) == 1 and required_specialists[0] in _SUPPORTED_DESTINATIONS:
            normalized = required_specialists[0]  # type: ignore[assignment]
        return {"active_agent": normalized}

    @staticmethod
    def _require_trusted_context(state: Mapping[str, object]) -> None:
        try:
            validate_internal_user_context(state.get("user_context"))
        except ValueError:
            raise InvalidTrustedContextError(
                "A validated trusted user context is required"
            ) from None

    @staticmethod
    def _normalize_destination(destination: object) -> ActiveAgent:
        if isinstance(destination, str) and destination in _SUPPORTED_DESTINATIONS:
            return destination  # type: ignore[return-value]
        return _DEFAULT_DESTINATION


def _extract_analysis_hints(analyzed_request: object) -> tuple[str | None, tuple[str, ...]]:
    """Extract validated intent and specialist hints without identity metadata."""
    analysis = getattr(analyzed_request, "analysis", None)
    if analysis is None:
        return None, ()
    raw_intent = getattr(analysis, "intent", None)
    intent = raw_intent.strip() if isinstance(raw_intent, str) and raw_intent.strip() else None
    raw_specialists = getattr(analysis, "required_specialists", ()) or ()
    specialists = tuple(
        dict.fromkeys(
            s for s in raw_specialists if isinstance(s, str) and s in _SUPPORTED_DESTINATIONS
        )
    )
    return intent, specialists


def _create_routing_input(
    messages: list[AnyMessage],
    *,
    active_ticket_id: str | None = None,
    intent: str | None = None,
    required_specialists: tuple[str, ...] = (),
) -> RoutingInput:
    return RoutingInput(
        messages=tuple(
            RoutingMessage(role=message.type, content=message.content) for message in messages
        ),
        active_ticket_id=active_ticket_id,
        intent=intent,
        required_specialists=required_specialists,
    )
