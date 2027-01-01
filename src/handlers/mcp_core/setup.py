"""Schemas that the server returns for the MCP request ``tools/list``."""

from mcp.types import Tool

from .registry import registered_tools


def setup_mcp_tools(profile: str = "full") -> list[Tool]:
    """Return the schemas of the tools in a profile, ``"full"`` or ``"core_stable"``."""
    return [entry.schema for entry in registered_tools(profile)]
