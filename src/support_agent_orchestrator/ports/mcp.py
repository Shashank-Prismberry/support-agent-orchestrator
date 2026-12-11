"""Application-owned contract and error types for MCP tool invocation.

The application layer depends only on this module. Capability adapters translate
transport-, protocol- and provider-specific failures into these error types so no
transport detail (or credential) crosses the boundary.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from support_agent_orchestrator.domain.context import TrustedUserContext


class MCPClientError(Exception):
    """Base application-owned MCP failure carrying a safe code and message."""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details or {}


class MCPConnectionError(MCPClientError):
    """Raised when the MCP server cannot be reached or initialization fails."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("MCP_UNAVAILABLE", message, details=details)


class MCPToolNotFoundError(MCPClientError):
    """Raised when an unknown or unregistered MCP tool is invoked."""

    def __init__(self, tool_name: str) -> None:
        super().__init__(
            "NOT_FOUND",
            f"Tool '{tool_name}' is not registered on the MCP server.",
            details={"tool_name": tool_name},
        )


class MCPProtocolError(MCPClientError):
    """Raised on MCP transport, protocol, or contract validation failures."""

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__("MCP_PROTOCOL_ERROR", message, details=details)


@runtime_checkable
class MCPToolClient(Protocol):
    """Provider-independent async boundary for one v4.1 trusted-context MCP tool call."""

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> object: ...
