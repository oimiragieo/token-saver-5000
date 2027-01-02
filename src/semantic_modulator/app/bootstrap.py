"""Start and stop of the server process."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
import threading
from collections.abc import Callable, Coroutine
from typing import Any

logger = logging.getLogger(__name__)


class _ServerProtocol:
    async def __aenter__(self): ...

    async def __aexit__(self, exc_type, exc_val, exc_tb): ...

    async def run(self): ...


def create_server():
    """Create the MCP server."""
    from src.server import SemanticModulatorServer

    return SemanticModulatorServer()


async def _run_until_stopped(server: _ServerProtocol) -> bool:
    """Run the server, and return whether SIGTERM or SIGINT ended it and not its client."""
    loop = asyncio.get_running_loop()
    stop = asyncio.Event()
    previous = {}
    if threading.current_thread() is threading.main_thread():
        for number in (signal.SIGTERM, signal.SIGINT):
            previous[number] = signal.signal(number, lambda *_: loop.call_soon_threadsafe(stop.set))
    running = asyncio.ensure_future(server.run())
    stopping = asyncio.ensure_future(stop.wait())
    try:
        await asyncio.wait({running, stopping}, return_when=asyncio.FIRST_COMPLETED)
        if running.done():
            await running
            return False
        return True
    finally:
        stopping.cancel()
        for number, handler in previous.items():
            signal.signal(number, handler)


async def async_main(
    create_server_fn: Callable[[], _ServerProtocol] = create_server,
) -> None:
    """Create the server and run it until the client disconnects or a signal arrives.

    With ``HTTP_ENABLED=true``, the HTTP server for health checks and metrics runs at the same time.
    """
    server = create_server_fn()
    http_task: asyncio.Task | None = None
    stopped = False

    async with server:
        if os.environ.get("HTTP_ENABLED", "false").lower() == "true":
            from src.http_server import start_http_server

            http_task = asyncio.create_task(start_http_server())

        try:
            stopped = await _run_until_stopped(server)
        finally:
            if http_task is not None:
                http_task.cancel()
                try:
                    await http_task
                except asyncio.CancelledError:
                    pass
                except Exception as exc:  # For example, because the port is in use.
                    logger.warning("Health checks and metrics were not available: %s", exc)

    if stopped:
        # The thread that reads standard input blocks until the client sends a line or closes the
        # stream, and a normal exit would wait for it. The state is saved at this point. Traces are
        # exported in batches, so the last ones are still in memory.
        from src.observability import get_observability

        get_observability().shutdown()
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def main(
    async_main_fn: Callable[[], Coroutine[Any, Any, None]] = async_main,
    run_fn: Callable[[Coroutine[Any, Any, None]], None] = asyncio.run,
) -> None:
    """Configure logs and tracing, and run the server process."""
    from src.observability import configure_observability
    from src.structured_logging import configure_process_logs

    configure_process_logs()
    configure_observability()
    run_fn(async_main_fn())
