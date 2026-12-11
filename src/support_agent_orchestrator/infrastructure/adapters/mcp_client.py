"""Production v4.1 MCP client adapter over Streamable HTTP (or explicit dev STDIO).

Connects to the FastMCP server (default Streamable HTTP `/mcp`), discovers and validates
the eight canonical tools while filtering health probes, propagates pre-resolved
TrustedUserContext + X-Internal-Service-Key + Idempotency-Key out-of-band without
forwarding raw user JWTs, and supports safe concurrent session execution.
"""

from __future__ import annotations

import asyncio
import json
import logging
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Final, Literal
from urllib.parse import urlsplit

import httpx2
from fastmcp import Client
from fastmcp.client.transports import StdioTransport, StreamableHttpTransport

from support_agent_orchestrator.domain.context import TrustedUserContext
from support_agent_orchestrator.domain.tool_contract import CANONICAL_TOOL_NAMES
from support_agent_orchestrator.ports.mcp import (
    MCPClientError,
    MCPConnectionError,
    MCPProtocolError,
    MCPToolNotFoundError,
)

logger = logging.getLogger(__name__)

MCPTransportMode = Literal["streamable_http", "stdio"]

FORBIDDEN_SCHEMA_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "session_token",
        "user_context",
        "auth_token",
        "authorization",
        "ctx",
        "context",
        "caller_context",
        "internal_service_key",
        "x_internal_service_key",
        "org_id",
        "user_id",
        "tenant_id",
        "permissions",
        "role",
        "authorized_kb_tiers",
    }
)

UNTRUSTED_ARGUMENT_FIELDS: Final[frozenset[str]] = FORBIDDEN_SCHEMA_FIELDS

NON_BUSINESS_PROBE_TOOLS: Final[frozenset[str]] = frozenset(
    {"check_health", "check_liveness", "check_readiness"}
)

_OUTBOUND_MCP_HEADERS: ContextVar[dict[str, str] | None] = ContextVar(
    "_OUTBOUND_MCP_HEADERS",
    default=None,
)


@dataclass(frozen=True)
class MCPClientConfig:
    """Configuration for connecting to the MCP server via Streamable HTTP or dev STDIO."""

    transport: MCPTransportMode = "streamable_http"
    base_url: str | None = None
    internal_service_key: str | None = field(default=None, repr=False)
    timeout_seconds: float = 15.0
    command: str | None = None
    args: tuple[str, ...] = ()
    cwd: str | None = None
    env: dict[str, str] | None = None
    keep_alive: bool = True

    def __post_init__(self) -> None:
        if self.timeout_seconds <= 0.0:
            raise ValueError("timeout_seconds must be greater than zero.")
        if self.transport == "streamable_http":
            url = (self.base_url or "").strip()
            parsed = urlsplit(url)
            if parsed.scheme not in ("http", "https") or not parsed.netloc:
                raise ValueError(
                    "MCP_BASE_URL must be an http:// or https:// URL for Streamable HTTP."
                )
            key = (self.internal_service_key or "").strip()
            if not key:
                raise ValueError(
                    "MCP_INTERNAL_SERVICE_KEY must be a non-empty secret for Streamable HTTP."
                )
        elif self.transport == "stdio":
            if not (self.command or "").strip():
                raise ValueError("MCP_SERVER_COMMAND must be set when transport='stdio'.")
        else:
            raise ValueError(f"Unsupported MCP transport: {self.transport!r}")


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


def _sanitize_arguments(arguments: dict[str, Any] | None) -> dict[str, Any]:
    """Strip any untrusted identity or credential fields from tool arguments."""
    if not arguments:
        return {}
    return {k: v for k, v in arguments.items() if k not in UNTRUSTED_ARGUMENT_FIELDS}


def _extract_envelope(raw_result: Any) -> dict[str, Any]:
    """Extract the Contract JSON envelope from a FastMCP CallToolResult."""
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


async def _inject_request_headers_hook(request: httpx2.Request) -> None:
    """Attach per-async-task HTTP headers without mutating shared client headers."""
    per_call = _OUTBOUND_MCP_HEADERS.get()
    if per_call:
        for header_name, header_val in per_call.items():
            request.headers[header_name] = header_val


def _is_connection_or_timeout_error(exc: BaseException) -> bool:
    """Identify network, connection, or timeout errors vs protocol errors."""
    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return True
    cls_name = type(exc).__name__.lower()
    return any(
        token in cls_name
        for token in ("timeout", "connect", "network", "transport", "closed", "unavailable")
    )


class ProductionMCPClient:
    """Production v4.1 MCP client supporting Streamable HTTP and zero-JWT trusted context.

    - Production default is Streamable HTTP (`/mcp`) with `X-Internal-Service-Key` +
      `X-User-Context` HTTP headers AND out-of-band `_meta` parity.
    - Concurrency-safe session refcounting ensures concurrent tasks do not close each
      other's sessions, while `ContextVar` HTTP hooks isolate per-call headers.
    """

    def __init__(
        self,
        config: MCPClientConfig | None = None,
        *,
        client: Any = None,
        internal_service_key: str | None = None,
    ) -> None:
        if config is None and client is None:
            raise ValueError("Either 'config' or an injected 'client' must be provided.")
        self._config = config
        self._internal_service_key = (
            (config.internal_service_key if config is not None else internal_service_key) or ""
        ).strip() or None
        self._client = client if client is not None else self._build_fastmcp_client(config)
        self._session_lock = asyncio.Lock()
        self._active_sessions = 0
        self._connected = False
        self._discovered_tools: dict[str, MCPToolSchema] = {}

    @staticmethod
    def _build_fastmcp_client(config: MCPClientConfig | None) -> Client[Any]:
        assert config is not None
        if config.transport == "streamable_http":
            assert config.base_url is not None
            assert config.internal_service_key is not None
            service_key = config.internal_service_key.strip()
            timeout = config.timeout_seconds

            def _httpx_client_factory(**kwargs: Any) -> httpx2.AsyncClient:
                kwargs.setdefault(
                    "timeout",
                    httpx2.Timeout(timeout, read=timeout, connect=timeout),
                )
                http_client = httpx2.AsyncClient(**kwargs)
                http_client.event_hooks.setdefault("request", []).append(
                    _inject_request_headers_hook
                )
                return http_client

            transport = StreamableHttpTransport(
                url=config.base_url,
                headers={"X-Internal-Service-Key": service_key},
                httpx_client_factory=_httpx_client_factory,
            )
            return Client(transport, timeout=timeout)

        assert config.command is not None
        stdio_transport = StdioTransport(
            command=config.command,
            args=list(config.args),
            env=config.env,
            cwd=config.cwd,
            keep_alive=config.keep_alive,
        )
        return Client(stdio_transport, timeout=config.timeout_seconds)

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
        """Initialize or retain a shared MCP session with refcounted concurrency safety."""
        async with self._session_lock:
            if not self._connected:
                try:
                    await self._client.__aenter__()
                    self._connected = True
                except Exception as exc:
                    self._connected = False
                    transport_label = (
                        self._config.transport if self._config is not None else "streamable_http"
                    )
                    raise MCPConnectionError(
                        f"Failed to initialize MCP {transport_label} connection: "
                        f"{type(exc).__name__}"
                    ) from exc
            self._active_sessions += 1

    async def close(self) -> None:
        """Close the MCP session only when all concurrent active users have exited."""
        async with self._session_lock:
            if self._active_sessions > 0:
                self._active_sessions -= 1
            if not self._connected or self._active_sessions > 0:
                return
            try:
                await self._client.__aexit__(None, None, None)
            except Exception as exc:
                logger.warning("Error during MCP client shutdown: %s", type(exc).__name__)
            finally:
                self._connected = False

    async def discover_tools(self) -> list[MCPToolSchema]:
        """Discover canonical tools from MCP server, filtering probe/unrecognized tools."""
        if not self._connected:
            raise MCPConnectionError("MCP client is not connected. Call connect() first.")

        try:
            raw_tools = await self._client.list_tools()
        except Exception as exc:
            if _is_connection_or_timeout_error(exc):
                raise MCPConnectionError(
                    f"MCP server unavailable during tool discovery: {type(exc).__name__}"
                ) from exc
            raise MCPProtocolError(f"Failed to list MCP tools: {type(exc).__name__}") from exc

        canonical_set = frozenset(CANONICAL_TOOL_NAMES)
        schemas: list[MCPToolSchema] = []
        by_name: dict[str, MCPToolSchema] = {}

        for tool in raw_tools:
            name = getattr(tool, "name", "")
            if name in NON_BUSINESS_PROBE_TOOLS or name not in canonical_set:
                # Non-business probe or extra server tool: intentionally hidden from LLM surface.
                continue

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
        user_context: TrustedUserContext,
        idempotency_key: str | None = None,
    ) -> MCPToolResult:
        """Invoke an MCP tool with out-of-band v4.1 context & service-key propagation."""
        if not self._connected:
            raise MCPConnectionError("MCP client is not connected. Call connect() first.")

        if not isinstance(user_context, TrustedUserContext):
            raise MCPClientError("UNAUTHORIZED", "Validated TrustedUserContext is required.")

        if self._config is not None and self._config.transport == "streamable_http":
            if not self._internal_service_key:
                raise MCPClientError(
                    "UNAUTHORIZED",
                    "Internal service key is required for Streamable HTTP MCP calls.",
                )

        if name in NON_BUSINESS_PROBE_TOOLS or (
            self._discovered_tools and name not in self._discovered_tools
        ):
            raise MCPToolNotFoundError(name)
        if name not in CANONICAL_TOOL_NAMES:
            raise MCPToolNotFoundError(name)

        clean_args = _sanitize_arguments(arguments)
        context_payload = user_context.to_mcp_context_payload()
        clean_idemp = (
            idempotency_key.strip()
            if isinstance(idempotency_key, str) and idempotency_key.strip()
            else None
        )

        meta: dict[str, Any] = {"context": context_payload}
        outbound_headers: dict[str, str] = {
            "X-User-Context": json.dumps(context_payload, separators=(",", ":")),
        }
        if self._internal_service_key:
            meta["internal_service_key"] = self._internal_service_key
            outbound_headers["X-Internal-Service-Key"] = self._internal_service_key
        if clean_idemp is not None:
            meta["idempotency_key"] = clean_idemp
            outbound_headers["Idempotency-Key"] = clean_idemp

        header_reset = _OUTBOUND_MCP_HEADERS.set(outbound_headers)
        try:
            raw_result = await self._client.call_tool(
                name,
                clean_args,
                raise_on_error=False,
                meta=meta,
            )
        except Exception as exc:
            if _is_connection_or_timeout_error(exc):
                raise MCPConnectionError(
                    f"MCP transport connection/timeout error invoking '{name}': "
                    f"{type(exc).__name__}",
                    details={"tool_name": name},
                ) from exc
            raise MCPProtocolError(
                f"MCP transport/protocol error invoking '{name}': {type(exc).__name__}",
                details={"tool_name": name},
            ) from exc
        finally:
            _OUTBOUND_MCP_HEADERS.reset(header_reset)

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
