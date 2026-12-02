"""Provider-independent identity resolution port.

The authoritative identity source is the Backend ``GET /auth/me`` endpoint described by
``docs/CONTRACTS.md`` §2.C. Implementations own the HTTP transport, credential forwarding
and payload mapping; this port carries only validated trusted context across the boundary.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from support_agent_orchestrator.domain.context import TrustedUserContext


@runtime_checkable
class IdentityResolver(Protocol):
    """Resolve authoritative caller identity from a Backend-issued access token."""

    async def resolve(self, access_token: str) -> TrustedUserContext: ...
