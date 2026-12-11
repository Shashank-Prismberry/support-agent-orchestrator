"""CLI entrypoint for the v4.1 Redis Streams Orchestrator worker."""

from __future__ import annotations

import asyncio
import logging
import signal
from contextlib import suppress

from support_agent_orchestrator.config.settings import Settings
from support_agent_orchestrator.graph.production import production_worker_lifespan

logger = logging.getLogger(__name__)


async def run_worker(settings: Settings | None = None) -> None:
    """Start the v4.1 Redis Streams consumer worker and shut down cleanly on signal."""
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    async with production_worker_lifespan(settings=settings) as worker:
        await worker.run_forever(stop_event)


def main() -> None:
    """Synchronous CLI entrypoint (`python -m support_agent_orchestrator.worker`)."""
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_worker())


if __name__ == "__main__":
    main()
