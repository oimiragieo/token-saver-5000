"""Schemas, registry and dispatch of the MCP tools.

- ``setup_mcp_tools`` returns the schemas of the tools.
- ``route_tool_call`` calls the handler of a tool.

The registry pairs each schema with its handler. The schemas are in the ``schemas_*.py`` modules.
"""

from ._constants import (
    CORE_STABLE_TOOL_NAMES,
    SCOPE_PROPERTIES,
    SUPPORTED_TOOL_PROFILES,
)
from ._profile import (
    _enabled_tool_names,  # noqa: F401 - exported, but not in __all__
    _normalize_tool_profile,  # noqa: F401 - exported, but not in __all__
    _tools_for_profile,  # noqa: F401 - exported, but not in __all__
)
from .dispatch import route_tool_call
from .registry import (
    REGISTERED_TOOLS,
    RegisteredTool,
    get_registered_tool,
    registered_tool_names,
    registered_tools,
)
from .setup import setup_mcp_tools

__all__ = [
    "CORE_STABLE_TOOL_NAMES",
    "REGISTERED_TOOLS",
    "SCOPE_PROPERTIES",
    "SUPPORTED_TOOL_PROFILES",
    "RegisteredTool",
    "get_registered_tool",
    "registered_tool_names",
    "registered_tools",
    "route_tool_call",
    "setup_mcp_tools",
]
