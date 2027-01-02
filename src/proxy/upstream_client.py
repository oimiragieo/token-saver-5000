"""Client for an MCP server that runs as a child process."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Any
from collections.abc import AsyncGenerator

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.types import PaginatedRequestParams, Tool

from .schema_compressor import tool_to_dict


async def iter_upstream_tools(session: ClientSession) -> AsyncGenerator[Tool, None]:
    """Yield the tools from all pages of the ``tools/list`` response.

    Raises:
        RuntimeError: If the server returns the same cursor twice, because the list would not end
    """
    page = await session.list_tools()
    seen = set()
    while True:
        for tool in page.tools:
            yield tool
        cursor = getattr(page, "nextCursor", None)
        if not isinstance(cursor, str):
            return
        if cursor in seen:
            raise RuntimeError("The upstream server returned the same tools/list cursor twice")
        seen.add(cursor)
        page = await session.list_tools(params=PaginatedRequestParams(cursor=cursor))


class UpstreamClient:
    """Starts an MCP server as a child process and calls its tools.

    Args:
        command: Program to start, for example "python" or "npx"
        args: Arguments of the program
        env: Variables in addition to the default environment of the MCP library, which contains
            only basic variables such as PATH
        cwd: Working directory of the program
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
    ) -> None:
        self.command = command
        self.args = args or []
        self.env = env
        self.cwd = cwd
        self._session: ClientSession | None = None

    @asynccontextmanager
    async def connect(self) -> AsyncGenerator[UpstreamClient, None]:
        """Start the server and stop it at the end of the ``async with`` block.

        Example:
            async with client.connect() as connected:
                tools = await connected.list_tools()
        """
        server_params = StdioServerParameters(
            command=self.command,
            args=self.args,
            env=self.env,
            cwd=self.cwd,
        )
        async with stdio_client(server_params) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                self._session = session
                try:
                    yield self
                finally:
                    self._session = None

    async def list_tools(self) -> list[dict[str, Any]]:
        """Return the tools of the server as dictionaries with all their fields.

        Raises:
            RuntimeError: If the client is not connected
        """
        if self._session is None:
            raise RuntimeError("The client is not connected. Call list_tools() inside connect()")
        return [tool_to_dict(tool) async for tool in iter_upstream_tools(self._session)]

    async def call_tool(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Call a tool of the server and return the content items of its result.

        Text items contain only ``type`` and ``text``. The error flag of the result is not returned.

        Raises:
            RuntimeError: If the client is not connected
        """
        if self._session is None:
            raise RuntimeError("The client is not connected. Call call_tool() inside connect()")
        result = await self._session.call_tool(name, arguments or {})
        items = []
        for item in result.content:
            if hasattr(item, "text"):
                items.append({"type": "text", "text": item.text})
            elif hasattr(item, "model_dump"):
                items.append(item.model_dump())
            else:
                items.append({"type": "unknown", "raw": str(item)})
        return items
