"""Receiver-side HMAC-SHA256 verification for Backend-to-Orchestrator internal callbacks."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import logging
import time
from collections.abc import Callable, Collection
from uuid import UUID

from support_agent_orchestrator.ports.redis import RedisStreamTransport

logger = logging.getLogger(__name__)

DEFAULT_ALLOWED_BACKEND_SERVICE_IDS: frozenset[str] = frozenset({"agentic-backend"})
DEFAULT_SIGNATURE_MAX_SKEW_SECONDS = 60


class InternalServiceAuthError(PermissionError):
    """Raised when internal HMAC headers are missing, unknown, stale, invalid, or replayed."""


class InternalServiceUnavailableError(RuntimeError):
    """Raised when internal auth configuration or fail-closed Redis replay guard is unavailable."""


def compute_body_sha256(raw_body: bytes) -> str:
    """Return lowercase SHA-256 hex digest of the exact raw HTTP body bytes."""
    return hashlib.sha256(raw_body).hexdigest()


def build_internal_signature(
    *,
    service_id: str,
    timestamp: int,
    method: str,
    path: str,
    raw_body: bytes,
    secret: str,
    request_id: str | None = None,
) -> str:
    """Compute HMAC-SHA256 hex digest matching v4.1 Backend/MCP canonicalization."""
    body_hash = compute_body_sha256(raw_body)
    if request_id is not None:
        canonical = f"{service_id}:{timestamp}:{request_id}:{method.upper()}:{path}:{body_hash}"
    else:
        canonical = f"{service_id}:{timestamp}:{method.upper()}:{path}:{body_hash}"
    return hmac.new(
        secret.encode("utf-8"),
        canonical.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


class InternalServiceVerifier:
    """Fail-closed verifier for timestamped HMAC-SHA256 Backend-to-Orchestrator requests."""

    def __init__(
        self,
        *,
        internal_service_key: str | None,
        replay_transport: RedisStreamTransport | None,
        allowed_service_ids: Collection[str] = DEFAULT_ALLOWED_BACKEND_SERVICE_IDS,
        max_skew_seconds: int = DEFAULT_SIGNATURE_MAX_SKEW_SECONDS,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self._secret = (internal_service_key or "").strip()
        self._replay_transport = replay_transport
        self._allowed_service_ids = frozenset(
            sid.strip() for sid in allowed_service_ids if isinstance(sid, str) and sid.strip()
        )
        self._max_skew_seconds = max(1, int(max_skew_seconds))
        self._clock = clock or time.time

    async def verify_request(
        self,
        *,
        service_id: str | None,
        timestamp: str | None,
        signature: str | None,
        method: str,
        path: str,
        raw_body: bytes,
        request_id: str | None = None,
    ) -> str:
        """Verify HMAC headers, timestamp window, constant-time digest, and fail-closed replay."""
        if not self._secret:
            raise InternalServiceUnavailableError(
                "Internal service authentication is not configured."
            )

        if (
            not isinstance(service_id, str)
            or not service_id.strip()
            or not isinstance(timestamp, str)
            or not timestamp.strip()
            or not isinstance(signature, str)
            or not signature.strip()
        ):
            raise InternalServiceAuthError("Missing internal HMAC authentication headers")

        clean_service_id = service_id.strip()
        if clean_service_id not in self._allowed_service_ids:
            raise InternalServiceAuthError("Unknown internal service identity")

        try:
            req_ts = int(timestamp.strip())
        except ValueError as exc:
            raise InternalServiceAuthError("Malformed X-Timestamp header") from exc

        clean_request_id: str | None = None
        if request_id is not None:
            raw_req_id = request_id.strip() if isinstance(request_id, str) else ""
            try:
                UUID(raw_req_id)
            except ValueError as exc:
                raise InternalServiceAuthError("Malformed X-Request-ID header") from exc
            clean_request_id = raw_req_id

        now_ts = int(self._clock())
        if abs(now_ts - req_ts) > self._max_skew_seconds:
            raise InternalServiceAuthError(
                "Internal request signature expired or clock skew exceeded"
            )

        expected_sig = build_internal_signature(
            service_id=clean_service_id,
            timestamp=req_ts,
            method=method,
            path=path,
            raw_body=raw_body,
            secret=self._secret,
            request_id=clean_request_id,
        )
        sig_clean = signature.strip().lower()
        if not hmac.compare_digest(sig_clean, expected_sig):
            raise InternalServiceAuthError("Invalid internal service signature")

        if self._replay_transport is None:
            raise InternalServiceUnavailableError(
                "Internal signature replay protection is unavailable."
            )

        replay_ttl = self._max_skew_seconds * 2
        replay_key = f"internal:sig:{clean_service_id}:{sig_clean}"
        try:
            if clean_request_id is not None:
                req_claimed = await self._replay_transport.set_key_nx(
                    f"internal:req:{clean_service_id}:{clean_request_id}",
                    "1",
                    ttl_seconds=replay_ttl,
                )
                if not req_claimed:
                    raise InternalServiceAuthError("Replayed internal request ID rejected")
            claimed = await self._replay_transport.set_key_nx(
                replay_key,
                "1",
                ttl_seconds=replay_ttl,
            )
        except InternalServiceAuthError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning(
                "Internal HMAC replay guard unavailable (%s)",
                type(exc).__name__,
            )
            raise InternalServiceUnavailableError(
                "Internal signature replay protection is unavailable."
            ) from None

        if not claimed:
            raise InternalServiceAuthError("Replayed internal request signature rejected")

        return clean_service_id
