"""Bootstrap entrypoints for application wiring."""

from __future__ import annotations

import asyncio
import os
import signal
import sys
import threading
from collections.abc import Awaitable, Callable


class _ServerProtocol:
    async def __aenter__(self): ...

    async def __aexit__(self, exc_type, exc_val, exc_tb): ...

    async def run(self): ...


def create_server():
    """Create and return the canonical MCP server instance."""
    from src.server import SemanticModulatorServer

    return SemanticModulatorServer()


async def _run_until_stopped(server: _ServerProtocol) -> bool:
    """Run the server. Return whether SIGTERM or SIGINT ended it instead of its client."""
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
    """Async entry point with lifespan management.

    When HTTP_ENABLED=true, starts the HTTP health/metrics server as a
    background task alongside the MCP server.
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

    if stopped:
        # The thread that reads standard input blocks until the client sends a line or closes the
        # stream, and a normal exit would wait for it. The state is saved at this point.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)


def main(
    async_main_fn: Callable[[], Awaitable[None]] = async_main,
    run_fn: Callable[[Awaitable[None]], None] = asyncio.run,
) -> None:
    """Sync process entrypoint."""
    from src.observability import configure_observability

    configure_observability()
    run_fn(async_main_fn())
