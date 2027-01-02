"""Optional HTTP server for health checks and Prometheus metrics.

The server starts with the MCP server when ``HTTP_ENABLED`` is ``true``.

Routes:
- ``GET /health/liveness`` returns 200 while the process runs.
- ``GET /health/readiness`` returns 503 if a component is unhealthy and 200 otherwise.
- ``GET /health/diagnostics`` returns readiness, latencies, error rates and resource usage.
- ``GET /metrics`` returns the metrics in the Prometheus text format.
- ``GET /`` returns the same result as ``/health/readiness``.

Environment variables:
- ``HTTP_ENABLED``: ``true`` starts the server. The default is ``false``.
- ``HTTP_HOST``: address to listen on. The default is ``127.0.0.1``.
- ``HTTP_PORT``: port to listen on. The default is 8080.
- ``HTTP_METRICS_TOKEN``: if set, ``/metrics`` requires ``Authorization: Bearer <token>``.
"""

import asyncio
import logging
import os
from typing import Any

from aiohttp import web

from src.bearer_auth import is_valid_bearer
from src.env_settings import env_int
from src.health import get_health
from src.metrics import get_metrics

logger = logging.getLogger(__name__)

HTTP_ENABLED = os.getenv("HTTP_ENABLED", "false").lower() == "true"
HTTP_HOST = os.getenv("HTTP_HOST") or "127.0.0.1"
HTTP_PORT = env_int("HTTP_PORT", 8080)


async def handle_liveness(request: web.Request) -> web.Response:
    """Return 200 and the status "healthy". A response shows that the process runs."""
    health = get_health()
    result = health.check_liveness()
    return web.json_response(result, status=200)


async def handle_readiness(request: web.Request) -> web.Response:
    """Return the component checks with 503 if a component is unhealthy, and 200 otherwise."""
    health = get_health()
    result = health.check_readiness()
    status = 503 if result["status"] == "unhealthy" else 200
    return web.json_response(result, status=status)


async def handle_diagnostics(request: web.Request) -> web.Response:
    """Return the component checks, latency percentiles, error rates and resource usage."""
    health = get_health()
    result = health.get_diagnostics()
    return web.json_response(result, status=200)


async def handle_metrics(request: web.Request) -> web.Response:
    """Return the metrics in the Prometheus text format. Check the bearer token if one is set."""
    expected_token = os.getenv("HTTP_METRICS_TOKEN", "").strip()
    if expected_token:
        auth_header = request.headers.get("Authorization", "")
        if not is_valid_bearer(auth_header, expected_token):
            return web.Response(
                status=401,
                text="Unauthorized",
                headers={"WWW-Authenticate": 'Bearer realm="metrics"'},
            )
    metrics = get_metrics()
    metrics_text = metrics.generate_metrics_text()
    return web.Response(text=metrics_text, content_type="text/plain; version=0.0.4")


async def handle_root(request: web.Request) -> web.Response:
    """Return the readiness result."""
    return await handle_readiness(request)


async def create_app() -> web.Application:
    """Create the aiohttp application with all routes."""
    app = web.Application()
    app.router.add_get("/health/liveness", handle_liveness)
    app.router.add_get("/health/readiness", handle_readiness)
    app.router.add_get("/health/diagnostics", handle_diagnostics)
    app.router.add_get("/metrics", handle_metrics)
    app.router.add_get("/", handle_root)
    return app


async def start_http_server(host: str = HTTP_HOST, port: int = HTTP_PORT) -> None:
    """Run the HTTP server until the task is cancelled."""
    app = await create_app()

    runner = web.AppRunner(app)
    await runner.setup()

    site = web.TCPSite(runner, host, port)

    try:
        await site.start()
        logger.info(f"HTTP server started on http://{host}:{port}")

        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        await runner.cleanup()
        raise
    except Exception as e:
        logger.error(f"The HTTP server stopped with an error: {e}")
        await runner.cleanup()
        raise


def is_http_enabled() -> bool:
    """Tell whether ``HTTP_ENABLED`` was ``true`` when this module was imported."""
    return HTTP_ENABLED


def get_http_config() -> dict[str, Any]:
    """Return the settings that were read when this module was imported."""
    return {
        "enabled": HTTP_ENABLED,
        "host": HTTP_HOST,
        "port": HTTP_PORT,
    }
