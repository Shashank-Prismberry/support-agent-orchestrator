"""Production authenticated MCP client adapter over stdio transport.

Connects to the FastMCP server via stdio, discovers the six canonical tools,
validates contract parity, and forwards per-request JWTs out-of-band via
JSON-RPC `_meta={"authorization": "Bearer <JWT>"}`.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Any, Final

from fastmcp import Client
from fastmcp.client.transports import StdioTransport

from support_agent_orchestrator.domain.tool_contract import CANONICAL_TOOL_NAMES
from support_agent_orchestrator.ports.mcp import (
    MCPClientError,
    MCPConnectionError,
    MCPProtocolError,
    MCPToolNotFoundError,
)

logger = logging.getLogger(__name__)

FORBIDDEN_SCHEMA_FIELDS: Final[frozenset[str]] = frozenset(
    {"session_token", "user_context", "auth_token", "authorization", "ctx"}
)
UNTRUSTED_ARGUMENT_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "session_token",
        "user_context",
        "auth_token",
        "authorization",
        "ctx",
        "org_id",
        "user_id",
        "tenant_id",
    }
)


@dataclass(frozen=True)
class MCPClientConfig:
    """Configuration for connecting to the MCP server over stdio."""

    command: str
    args: tuple[str, ...] = ()
    cwd: str | None = None
    env: dict[str, str] | None = None
    timeout_seconds: float = 15.0
    keep_alive: bool = True


@dataclass(frozen=True)
class MCPToolSchema:
    """Validated, model-visible MCP tool schema."""

    name: str
    description: str
    input_schema: dict[str, Any]


@dataclass(frozen=True)
class MCPToolResult:
    """Structured outcome of an authenticated MCP tool invocation."""

    tool_name: str
    success: bool
    data: Any = None
    error: dict[str, Any] | None = None
    is_error: bool = False


def _normalize_bearer_token(token: str | None) -> str:
    """Extract raw JWT from optional 'Bearer ' prefix; raise MCPClientError if empty."""
    if not token or not isinstance(token, str):
        raise MCPClientError("UNAUTHORIZED", "Authenticated Bearer token is required.")
    raw = token.strip()
    if raw.lower().startswith("bearer "):
        raw = raw[7:].strip()
    if not raw:
        raise MCPClientError("UNAUTHORIZED", "Authenticated Bearer token is required.")
    return raw


def _sanitize_arguments(arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Strip any untrusted identity or credential fields from tool arguments."""
    if not arguments:
        return {}
    return {k: v for k, v in arguments.items() if k not in UNTRUSTED_ARGUMENT_FIELDS}


def _extract_envelope(raw_result: Any) -> dict[str, Any]:
    """Extract the Contract v3.0 JSON envelope from a FastMCP CallToolResult."""
    structured = getattr(raw_result, "structured_content", None)
    if isinstance(structured, dict):
        return structured

    data = getattr(raw_result, "data", None)
    if isinstance(data, dict):
        return data

    content = getattr(raw_result, "content", None) or []
    for block in content:
        text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
        if isinstance(text, str) and text.strip():
            try:
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {
                    "success": False,
                    "data": None,
                    "error": {"code": "INTERNAL_ERROR", "message": text},
                }

    return {}


class ProductionMCPClient:
    """Production authenticated MCP client over stdio using FastMCP Client.

    - Stateless with respect to caller credentials (no shared mutable token state).
    - Forwards per-request JWTs exclusively via `meta={"authorization": "Bearer <JWT>"}`.
    - Validates canonical tool discovery and model-visible schema cleanliness.
    """

    def __init__(
        self,
        config: MCPClientConfig | None = None,
        *,
        client: Any = None,
    ) -> None:
        if config is None and client is None:
            raise ValueError("Either 'config' or an injected 'client' must be provided.")
        self._config = config
        self._client = client if client is not None else self._build_fastmcp_client(config)
        self._connected = False
        self._discovered_tools: dict[str, MCPToolSchema] = {}

    @staticmethod
    def _build_fastmcp_client(config: MCPClientConfig) -> Client[Any]:
        transport = StdioTransport(
            command=config.command,
            args=list(config.args),
            env=config.env,
            cwd=config.cwd,
            keep_alive=config.keep_alive,
        )
        return Client(transport, timeout=config.timeout_seconds)

    async def __aenter__(self) -> ProductionMCPClient:
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        await self.close()

    async def connect(self) -> None:
        """Initialize the MCP stdio connection."""
        if self._connected:
            return
        try:
            await self._client.__aenter__()
            self._connected = True
        except Exception as exc:
            self._connected = False
            raise MCPConnectionError(
                f"Failed to initialize MCP stdio connection: {type(exc).__name__}"
            ) from exc

    async def close(self) -> None:
        """Cleanly shut down the MCP stdio connection."""
        if not self._connected:
            return
        try:
            await self._client.__aexit__(None, None, None)
        except Exception as exc:
            logger.warning("Error during MCP client shutdown: %s", type(exc).__name__)
        finally:
            self._connected = False

    async def discover_tools(self) -> list[MCPToolSchema]:
        """Discover tools from the MCP server and validate canonical contract parity."""
        if not self._connected:
            raise MCPConnectionError("MCP client is not connected. Call connect() first.")

        try:
            raw_tools = await self._client.list_tools()
        except Exception as exc:
            raise MCPProtocolError(f"Failed to list MCP tools: {type(exc).__name__}") from exc

        schemas: list[MCPToolSchema] = []
        by_name: dict[str, MCPToolSchema] = {}

        for tool in raw_tools:
            name = getattr(tool, "name", "")
            description = getattr(tool, "description", "") or ""
            input_schema = (
                getattr(tool, "input_schema", None) or getattr(tool, "parameters", None) or {}
            )

            props = input_schema.get("properties", {}) if isinstance(input_schema, dict) else {}
            leaked = FORBIDDEN_SCHEMA_FIELDS.intersection(props.keys())
            if leaked:
                raise MCPProtocolError(
                    f"Tool '{name}' exposes forbidden fields in schema: {sorted(leaked)}"
                )

            schema = MCPToolSchema(
                name=name,
                description=description,
                input_schema=input_schema,
            )
            schemas.append(schema)
            by_name[name] = schema

        missing = [name for name in CANONICAL_TOOL_NAMES if name not in by_name]
        if missing:
            raise MCPProtocolError(
                f"MCP server is missing canonical tool(s): {missing}",
                details={"missing_tools": missing},
            )

        self._discovered_tools = by_name
        return schemas

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        auth_token: str,
    ) -> MCPToolResult:
        """Invoke an MCP tool with per-request JWT metadata isolation."""
        if not self._connected:
            raise MCPConnectionError("MCP client is not connected. Call connect() first.")

        raw_jwt = _normalize_bearer_token(auth_token)
        if self._discovered_tools and name not in self._discovered_tools:
            raise MCPToolNotFoundError(name)

        clean_args = _sanitize_arguments(arguments)
        meta = {"authorization": f"Bearer {raw_jwt}"}

        try:
            raw_result = await self._client.call_tool(
                name,
                clean_args,
                raise_on_error=False,
                meta=meta,
            )
        except Exception as exc:
            raise MCPProtocolError(
                f"MCP transport/protocol error invoking '{name}': {type(exc).__name__}",
                details={"tool_name": name},
            ) from exc

        envelope = _extract_envelope(raw_result)
        is_error = bool(getattr(raw_result, "is_error", False))

        if is_error or envelope.get("success") is False:
            err = envelope.get("error") or {
                "code": "INTERNAL_ERROR",
                "message": f"MCP tool '{name}' failed.",
            }
            return MCPToolResult(
                tool_name=name,
                success=False,
                data=None,
                error=err,
                is_error=True,
            )

        data = envelope.get("data") if "data" in envelope else envelope
        return MCPToolResult(
            tool_name=name,
            success=True,
            data=data,
            error=None,
            is_error=False,
        )
