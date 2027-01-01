"""Makes the tool router available to the API package."""

from src.handlers.mcp_core import route_tool_call

__all__ = ["route_tool_call"]
