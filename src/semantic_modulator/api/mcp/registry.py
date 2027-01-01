"""Access to the MCP tool registry of ``src.handlers.mcp_core``."""

from typing import Set

from src.handlers.mcp_core import CORE_STABLE_TOOL_NAMES, SUPPORTED_TOOL_PROFILES, setup_mcp_tools

__all__ = [
    "CORE_STABLE_TOOL_NAMES",
    "SUPPORTED_TOOL_PROFILES",
    "setup_mcp_tools",
    "list_tool_names",
]


def list_tool_names(profile: str = "full") -> Set[str]:
    """Return the names of the tools in a profile."""
    return {tool.name for tool in setup_mcp_tools(profile)}
