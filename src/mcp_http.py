"""
MCP over Streamable HTTP, for clients that cannot start the server themselves.

Enabled with MCP_TRANSPORT=http; the default transport is stdio.

Every request needs "Authorization: Bearer <MCP_HTTP_TOKEN>". Everyone who holds the token shares
all documents: one server is one trust domain, and tenant ids in tool arguments only organise
documents within it. The connection is not encrypted, so put a TLS proxy in front of it.

Configuration:
- MCP_TRANSPORT      ("stdio" or "http", default: "stdio")
- MCP_HTTP_TOKEN     (str,  required, at least 32 characters)
- MCP_HTTP_HOST      (str,  default: "127.0.0.1")
- MCP_HTTP_PORT      (int,  default: 8000)
- MCP_HTTP_FILES_DIR (str,  optional; the only directory whose files tools may read)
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

MCP_PATH = "/mcp"
MIN_TOKEN_LENGTH = 32
# Below the 30 seconds that Kubernetes waits, so that state is still saved after requests end.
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
        """Return the settings, or None for stdio. Raise ``ValueError`` if they are unsafe."""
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
            port=int(os.getenv("MCP_HTTP_PORT") or "8000"),
            files_dir=files_dir,
        )

    @property
    def readable_dirs(self) -> list[str]:
        """Directories that tools may read. The caller has no claim to this machine's files."""
        return [self.files_dir] if self.files_dir else []


class _RequireToken:
    """Refuse a request before its body is read, unless it carries the token."""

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
                # Only browsers send it. The MCP specification requires refusing unknown origins
                # against DNS rebinding, and no web page is a known client.
                refusal = PlainTextResponse("Browser requests are not supported", 403)
            if refusal is not None:
                await refusal(scope, receive, send)
                return
        await self._app(scope, receive, send)


class _McpEndpoint:
    """ASGI adapter; Starlette treats a plain function or method as a request handler."""

    def __init__(self, manager: StreamableHTTPSessionManager) -> None:
        self._manager = manager

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        await self._manager.handle_request(scope, receive, send)


def _ignore(_signal: int, _frame: object) -> None:
    pass


async def serve_mcp_http(server: Any, settings: McpHttpSettings) -> None:
    """Serve ``server`` until the process is asked to stop, then return for a clean shutdown."""
    # Stateless: tools name their document or session in the arguments, so any request can be
    # answered on its own and clients keep working when the server is restarted.
    manager = StreamableHTTPSessionManager(app=server, stateless=True)
    app = Starlette(
        # POST only: without sessions there is nothing to push over GET or to end with DELETE.
        routes=[Route(MCP_PATH, _McpEndpoint(manager), methods=["POST"])],
        lifespan=lambda _app: manager.run(),
    )
    config = uvicorn.Config(
        _RequireToken(app, settings.token),
        host=settings.host,
        port=settings.port,
        server_header=False,
        timeout_graceful_shutdown=SHUTDOWN_GRACE_SECONDS,
    )
    # After stopping, uvicorn sends itself the signal again for the handlers it found. The default
    # ones would end the process here, before the caller has saved its state.
    previous = {stop: signal.signal(stop, _ignore) for stop in (signal.SIGTERM, signal.SIGINT)}
    try:
        await uvicorn.Server(config).serve()
    finally:
        for stop, handler in previous.items():
            signal.signal(stop, handler)
