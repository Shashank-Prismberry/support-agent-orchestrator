"""Redis Streams & Pub/Sub adapter implementing Contract v4.1 using redis.asyncio."""

from __future__ import annotations

from typing import Any

import redis.asyncio as aioredis

from support_agent_orchestrator.domain.redis_jobs import RedisChatEvent
from support_agent_orchestrator.ports.redis import RedisStreamTransport

CHAT_JOB_LOCK_PREFIX = "job:lock:"
CHAT_RESULT_KEY_PREFIX = "job:result:"
CHAT_HISTORY_KEY_PREFIX = "chat:history:"
CHAT_EVENT_CHANNEL_PREFIX = "chat:events:"

# Atomic check-and-renew Lua script so a stale/fenced worker can never extend another's lock.
LOCK_RENEW_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("EXPIRE", KEYS[1], tonumber(ARGV[2]))
end
return 0
"""

# Atomic check-and-delete Lua script so a stale worker never deletes another worker's lock.
LOCK_RELEASE_LUA = """
if redis.call("GET", KEYS[1]) == ARGV[1] then
    return redis.call("DEL", KEYS[1])
end
return 0
"""


def _decode_str(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    return str(value)


def _decode_fields(fields: dict[Any, Any]) -> dict[str, Any]:
    return {_decode_str(k): v for k, v in fields.items()}


class RedisStreamsAdapter(RedisStreamTransport):
    """Production redis.asyncio adapter for stream:chat_jobs and atomic SSE event delivery."""

    def __init__(self, redis_client: aioredis.Redis) -> None:
        self._redis = redis_client

    async def ensure_consumer_group(self, stream_key: str, group_name: str) -> None:
        try:
            await self._redis.xgroup_create(
                name=stream_key,
                groupname=group_name,
                id="0",
                mkstream=True,
            )
        except aioredis.ResponseError as exc:
            if "BUSYGROUP" not in str(exc):
                raise

    async def read_group(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        count: int,
        block_ms: int,
    ) -> list[tuple[str, dict[str, Any]]]:
        entries = await self._redis.xreadgroup(
            groupname=group_name,
            consumername=consumer_name,
            streams={stream_key: ">"},
            count=count,
            block=block_ms,
        )
        results: list[tuple[str, dict[str, Any]]] = []
        for _stream, messages in entries or []:
            for entry_id, fields in messages:
                results.append((_decode_str(entry_id), _decode_fields(fields)))
        return results

    async def autoclaim(
        self,
        stream_key: str,
        group_name: str,
        consumer_name: str,
        *,
        min_idle_ms: int,
        start_id: str,
        count: int,
    ) -> list[tuple[str, dict[str, Any]]]:
        claimed = await self._redis.xautoclaim(
            name=stream_key,
            groupname=group_name,
            consumername=consumer_name,
            min_idle_time=min_idle_ms,
            start_id=start_id,
            count=count,
        )
        # redis-py xautoclaim returns (next_start_id, [(entry_id, fields), ...], deleted_ids)
        messages = claimed[1] if isinstance(claimed, (list, tuple)) and len(claimed) > 1 else []
        results: list[tuple[str, dict[str, Any]]] = []
        for entry_id, fields in messages or []:
            if fields is None:
                continue
            results.append((_decode_str(entry_id), _decode_fields(fields)))
        return results

    async def get_delivery_count(
        self,
        stream_key: str,
        group_name: str,
        entry_id: str,
    ) -> int:
        pending = await self._redis.xpending_range(
            name=stream_key,
            groupname=group_name,
            min=entry_id,
            max=entry_id,
            count=1,
        )
        if not pending:
            return 1
        row = pending[0]
        raw_count = row.get("times_delivered", 1) if isinstance(row, dict) else 1
        return max(1, int(raw_count))

    async def ack_message(self, stream_key: str, group_name: str, entry_id: str) -> None:
        await self._redis.xack(stream_key, group_name, entry_id)

    async def add_to_dlq(self, dlq_stream_key: str, fields: dict[str, str]) -> str:
        entry_id = await self._redis.xadd(dlq_stream_key, fields)  # type: ignore[arg-type]
        return _decode_str(entry_id)

    async def has_terminal_result(self, job_id: str) -> bool:
        return bool(await self._redis.exists(f"{CHAT_RESULT_KEY_PREFIX}{job_id}"))

    async def get_history_length(self, job_id: str) -> int:
        return int(await self._redis.llen(f"{CHAT_HISTORY_KEY_PREFIX}{job_id}"))

    async def acquire_job_lock(self, job_id: str, worker_id: str, ttl_seconds: int) -> bool:
        acquired = await self._redis.set(
            f"{CHAT_JOB_LOCK_PREFIX}{job_id}",
            worker_id,
            nx=True,
            ex=ttl_seconds,
        )
        return bool(acquired)

    async def renew_job_lock(self, job_id: str, worker_id: str, ttl_seconds: int) -> bool:
        res = await self._redis.eval(  # type: ignore[misc]
            LOCK_RENEW_LUA,
            1,
            f"{CHAT_JOB_LOCK_PREFIX}{job_id}",
            worker_id,
            str(ttl_seconds),
        )
        return bool(int(res or 0) == 1)

    async def release_job_lock(self, job_id: str, worker_id: str) -> bool:
        res = await self._redis.eval(  # type: ignore[misc]
            LOCK_RELEASE_LUA,
            1,
            f"{CHAT_JOB_LOCK_PREFIX}{job_id}",
            worker_id,
        )
        return bool(int(res or 0) == 1)

    async def emit_atomic_event(
        self,
        job_id: str,
        event: RedisChatEvent,
        *,
        ttl_seconds: int,
    ) -> None:
        serialized = event.to_json()
        history_key = f"{CHAT_HISTORY_KEY_PREFIX}{job_id}"
        channel_key = f"{CHAT_EVENT_CHANNEL_PREFIX}{job_id}"

        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.rpush(history_key, serialized)
            pipe.expire(history_key, ttl_seconds)
            if event.is_terminal:
                pipe.set(f"{CHAT_RESULT_KEY_PREFIX}{job_id}", serialized, ex=ttl_seconds)
            pipe.publish(channel_key, serialized)
            await pipe.execute()

    async def set_key_nx(self, key: str, value: str, *, ttl_seconds: int) -> bool:
        acquired = await self._redis.set(key, value, nx=True, ex=ttl_seconds)
        return bool(acquired)

    async def renew_key_lock(self, key: str, owner_token: str, *, ttl_seconds: int) -> bool:
        res = await self._redis.eval(  # type: ignore[misc]
            LOCK_RENEW_LUA,
            1,
            key,
            owner_token,
            str(ttl_seconds),
        )
        return bool(int(res or 0) == 1)

    async def get_key(self, key: str) -> str | None:
        raw = await self._redis.get(key)
        if raw is None:
            return None
        return _decode_str(raw)

    async def set_key(self, key: str, value: str, *, ttl_seconds: int) -> None:
        await self._redis.set(key, value, ex=ttl_seconds)

    async def delete_key(self, key: str, *, expected_value: str | None = None) -> bool:
        if expected_value is None:
            deleted = await self._redis.delete(key)
            return bool(int(deleted or 0) > 0)
        res = await self._redis.eval(  # type: ignore[misc]
            LOCK_RELEASE_LUA,
            1,
            key,
            expected_value,
        )
        return bool(int(res or 0) == 1)


def create_redis_client(redis_url: str) -> aioredis.Redis:
    """Create a pooled async Redis client without exposing credentials in logs."""
    return aioredis.from_url(redis_url, decode_responses=False)
