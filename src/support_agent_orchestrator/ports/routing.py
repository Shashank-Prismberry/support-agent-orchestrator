"""Port for provider-independent Supervisor intent routing."""

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RoutingMessage:
    """Text-only, metadata-free message supplied to a routing provider."""

    role: str
    content: str


@dataclass(frozen=True)
class RoutingInput:
    """Canonical provider input that excludes raw LangChain message objects."""

    messages: tuple[RoutingMessage, ...]
    active_ticket_id: str | None = None
    intent: str | None = None
    required_specialists: tuple[str, ...] = ()


class SupervisorRouter(Protocol):
    """Select an agent from sanitized text without authorization input."""

    async def route(self, routing_input: RoutingInput) -> object: ...


class SupervisorRoutingError(RuntimeError):
    """Raised when the routing provider cannot produce a supported decision."""
