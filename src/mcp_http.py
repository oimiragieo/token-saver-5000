"""MCP over Streamable HTTP, for clients that cannot start the server themselves.

``MCP_TRANSPORT=http`` selects this transport. The default transport is stdio.

Every request needs the header ``Authorization: Bearer <MCP_HTTP_TOKEN>``. Everyone who holds the
token can access all documents. The scope fields in tool arguments organize documents, but they do
not protect the documents of one token holder from another. The connection is not encrypted, so put
a TLS proxy in front of the server.

Environment variables:
- ``MCP_TRANSPORT``: ``stdio`` or ``http``. The default is ``stdio``.
- ``MCP_HTTP_TOKEN``: required, at least 32 characters.
- ``MCP_HTTP_HOST``: address to listen on. The default is ``127.0.0.1``.
- ``MCP_HTTP_PORT``: port to listen on. The default is 8000.
- ``MCP_HTTP_FILES_DIR``: the only directory whose files tools may read. By default there is none.
"""

from __future__ import annotations

import os
import signal
from dataclasses import dataclass, field
from typing import Any

import uvicorn
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.datastructures import Headers
from starlette.responses import PlainTextResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from .bearer_auth import is_valid_bearer
from .env_settings import env_int

MCP_PATH = "/mcp"
MIN_TOKEN_LENGTH = 32
# Kubernetes waits 30 seconds by default. A shorter limit leaves time to save the state.
SHUTDOWN_GRACE_SECONDS = 20


@dataclass(frozen=True)
class McpHttpSettings:
    """Validated settings of the HTTP endpoint."""

    token: str = field(repr=False)
    host: str
    port: int
    files_dir: str | None

    @classmethod
    def from_env(cls) -> McpHttpSettings | None:
        """Return the settings, or None for stdio.

        Raises:
            ValueError: If a setting is invalid or the token is too short.
        """
        transport = os.getenv("MCP_TRANSPORT") or "stdio"
        if transport == "stdio":
            return None
        if transport != "http":
            raise ValueError(f"MCP_TRANSPORT must be 'stdio' or 'http', not {transport!r}")

        token = os.getenv("MCP_HTTP_TOKEN", "").strip()
        if len(token) < MIN_TOKEN_LENGTH:
            raise ValueError(
                f"MCP_HTTP_TOKEN must have at least {MIN_TOKEN_LENGTH} characters when "
                "MCP_TRANSPORT=http. Create one with: openssl rand -hex 32"
            )
        files_dir = os.getenv("MCP_HTTP_FILES_DIR") or None
        if files_dir is not None and not os.path.isdir(files_dir):
            raise ValueError(f"MCP_HTTP_FILES_DIR is not a directory: {files_dir}")
        return cls(
            token=token,
            host=os.getenv("MCP_HTTP_HOST") or "127.0.0.1",
            port=env_int("MCP_HTTP_PORT", 8000),
            files_dir=files_dir,
        )

    @property
    def readable_dirs(self) -> list[str]:
        """Return the directories that tools may read. Without ``files_dir`` there are none."""
        return [self.files_dir] if self.files_dir else []


class _RequireToken:
    """Refuse a request without the token before its body is read."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self._app = app
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            headers = Headers(scope=scope)
            refusal = None
            if not is_valid_bearer(headers.get("authorization", ""), self._token):
                refusal = PlainTextResponse(
                    "Unauthorized", 401, headers={"WWW-Authenticate": 'Bearer realm="mcp"'}
                )
            elif "origin" in headers:
                # Only browsers send this header. The MCP specification requires servers to refuse
                # unknown origins as a protection against DNS rebinding, and no web page is a known
                # client.
                refusal = PlainTextResponse("Browser requests are not supported", 403)
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self._app(scope, receive, send)


class _McpEndpoint:
    """ASGI application for the session manager.

    It is a class, because Starlette treats a function or method as a request handler.
    """

    def __init__(self, manager: StreamableHTTPSessionManager) -> None:
        self._manager = manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._manager.handle_request(scope, receive, send)


def _ignore(_signal: int, _frame: object) -> None:
    pass


async def serve_mcp_http(server: Any, settings: McpHttpSettings) -> None:
    """Serve ``server`` until the process receives SIGTERM or SIGINT, then return."""
    # Each request is independent: tools name their document or session in the arguments. Clients
    # therefore continue to work after the server is restarted.
    manager = StreamableHTTPSessionManager(app=server, stateless=True)
    app = Starlette(
        # Without sessions, GET has no events to send and DELETE has no session to end.
        routes=[Route(MCP_PATH, _McpEndpoint(manager), methods=["POST"])],
        lifespan=lambda _app: manager.run(),
    )
    config = uvicorn.Config(
        _RequireToken(app, settings.token),
        host=settings.host,
        port=settings.port,
        server_header=False,
        # Keep the handlers of the process. Those of uvicorn write plain text to standard output.
        log_config=None,
        log_level="info",
        timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
    )
    # After stopping, uvicorn sends itself the signal again for the handlers that it replaced. The
    # default handlers would end the process here, before the caller has saved its state.
    previous = {stop: signal.signal(stop, _ignore) for stop in (signal.SIGTERM, signal.SIGINT)}
    try:
        await uvicorn.Server(config).serve()
    finally:
        for stop, handler in previous.items():
            signal.signal(stop, handler)
