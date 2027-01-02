"""Execution of the MCP server over standard input and output."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from src.constants import DEFAULT_TEXT_MODEL


class RuntimeService:
    """Run the MCP server over standard input and output."""

    @staticmethod
    async def run(*, server: Any, logger: Any, stdio_server_fn: Callable[[], Any]) -> None:
        """Log the start and serve requests until the client closes the connection."""
        if logger is not None:
            logger.info(
                "mcp_server_starting",
                server_name="Semantic Modulator",
                model=DEFAULT_TEXT_MODEL,
                mode="Semantic document compression",
            )

        async with stdio_server_fn() as (read_stream, write_stream):
            await server.run(read_stream, write_stream, server.create_initialization_options())
