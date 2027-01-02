"""Call the handler of an MCP tool.

The handlers come from ``registry``, which also provides the schemas for ``setup_mcp_tools``.
"""

import difflib
from typing import Any

from ...structured_logging import get_logger
from ._profile import _normalize_tool_profile
from .registry import get_registered_tool, registered_tool_names

logger = get_logger("semantic-modulator")


async def route_tool_call(
    name: str, args: dict[str, Any], context: dict[str, Any], tool_profile: str = "full"
) -> str:
    """Check the profile and the arguments of a tool call, and return the result of the handler.

    Invalid arguments give a JSON object with ``validation_errors``.

    Raises:
        ValueError: If the profile or the tool is unknown, or the profile does not include the tool
    """
    enabled_tools = registered_tool_names(tool_profile)

    try:
        registered = get_registered_tool(name)
    except KeyError:
        similar = difflib.get_close_matches(name, enabled_tools)
        hint = f" Similar tools: {', '.join(similar)}." if similar else ""
        raise ValueError(
            f"Unknown tool: '{name}'.{hint} Call tools/list to list the available tools."
        ) from None

    if name not in enabled_tools:
        raise ValueError(
            f"Tool '{name}' is not enabled in profile '{_normalize_tool_profile(tool_profile)}'. "
            "Set MCP_TOOL_PROFILE=full on the server to enable all tools."
        )

    from ...validation_hooks import validate_tool_input

    validation_errors = validate_tool_input(name, args)
    if validation_errors:
        import json

        return json.dumps(
            {
                "error": "Input validation failed",
                "validation_errors": validation_errors,
            },
            indent=2,
        )

    handler = registered.handler
    handler_module = getattr(handler, "__module__", "unknown")
    handler_name = getattr(handler, "__name__", "unknown")
    logger.info(
        "tool_routing", tool_name=name, handler_module=handler_module, handler_function=handler_name
    )

    from ...account_registry import registry_account

    token = registry_account.set(context.get("_registry_account"))
    try:
        return await handler(context, args)
    finally:
        registry_account.reset(token)
