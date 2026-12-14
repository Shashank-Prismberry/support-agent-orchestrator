"""Application-owned port for v4.1 Redis Streams job intake and event publishing."""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from support_agent_orchestrator.domain.redis_jobs import RedisChatEvent


@runtime_checkable
class RedisStreamTransport(Protocol):
    """Provider-independent boundary for Redis Streams consumption, locking, and events."""

    async def ensure_consumer_group(self, stream_key: str, group_name: str) -> None: ...

    async def read_group(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        count: int,
        block_ms: int,
    ) -> list[tuple[str, dict[str, Any]]]: ...

    async def autoclaim(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        min_idle_ms: int,
        start_id: str,
        count: int,
    ) -> list[tuple[str, dict[str, Any]]]: ...

    async def get_delivery_count(
        self,
        stream_key: str,
        group_name: str,
        entry_id: str,
    ) -> int: ...

    async def ack_message(self, stream_key: str, group_name: str, entry_id: str) -> None: ...

    async def add_to_dlq(self, dlq_stream_key: str, fields: dict[str, str]) -> str: ...

    async def has_terminal_result(self, job_id: str) -> bool: ...

    async def get_history_length(self, job_id: str) -> int: ...

    async def acquire_job_lock(self, job_id: str, worker_id: str, ttl_seconds: int) -> bool: ...

    async def renew_job_lock(self, job_id: str, worker_id: str, ttl_seconds: int) -> bool: ...

    async def release_job_lock(self, job_id: str, worker_id: str) -> bool: ...

    async def emit_atomic_event(
        self,
        job_id: str,
        event: RedisChatEvent,
        *,
        ttl_seconds: int,
    ) -> None: ...

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool: ...

    async def renew_key_lock(self, key: str, owner_token: str, *, ttl_seconds: int) -> bool: ...

    async def get_key(self, key: str) -> str | None: ...

    async def set_key(self, key: str, value: str, *, ttl_seconds: int) -> None: ...

    async def delete_key(self, key: str, *, expected_value: str | None = None) -> bool: ...
