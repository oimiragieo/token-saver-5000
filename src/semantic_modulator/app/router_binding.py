"""Registration of the tool, prompt and resource handlers with an MCP server."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from mcp.server.lowlevel.helper_types import ReadResourceContents
from pydantic import AnyUrl

from src.handlers.mcp_core.registry import registered_tool_names
from src.metrics import get_metrics
from src.response_formatter import ResponseFormatter

_formatter: ResponseFormatter | None = None


def _get_formatter() -> ResponseFormatter:
    """Return the shared ResponseFormatter, creating it on first access."""
    global _formatter
    if _formatter is None:
        _formatter = ResponseFormatter()
    return _formatter


def _format_result(result: Any, tool_name: str) -> tuple[str, bool]:
    """Return the response text and whether the tool failed."""
    payload = result
    if isinstance(result, str):
        try:
            payload = json.loads(result)
        except json.JSONDecodeError:
            return result, result.lstrip().startswith("[ERROR]")
    if isinstance(payload, list):
        payload = {"items": payload}
    if not isinstance(payload, dict):
        return str(result), False

    failed = payload.get("status") == "error" or bool(payload.get("error"))
    formatted = _get_formatter().format_response(payload, tool_name=tool_name)
    return json.dumps(formatted), failed


def bind_mcp_handlers(
    *,
    server: Any,
    tooling: Any,
    tool_profile: str,
    build_context: Callable[[], Any],
    logger: Any,
    text_content_cls: Any,
) -> None:
    """Register the tool, prompt and resource handlers with an MCP server."""

    @server.list_tools()
    async def list_tools():
        return tooling.list_tools(profile=tool_profile)

    @server.list_prompts()
    async def list_prompts():
        return tooling.list_prompts()

    @server.get_prompt()
    async def get_prompt(name: str, arguments: Any | None = None):
        return tooling.get_prompt(name, arguments)

    @server.list_resources()
    async def list_resources():
        return tooling.list_resources(profile=tool_profile)

    @server.list_resource_templates()
    async def list_resource_templates():
        return tooling.list_resource_templates()

    @server.read_resource()
    async def read_resource(uri: AnyUrl) -> list[ReadResourceContents]:
        contents = await tooling.read_resource(str(uri), build_context(), profile=tool_profile)
        return [ReadResourceContents(item.text, item.mimeType) for item in contents]

    @server.call_tool()
    async def call_tool(name: str, arguments: Any):
        started = time.perf_counter()
        try:
            context = build_context()
            result = await tooling.route_tool_call(
                name, arguments, context, tool_profile=tool_profile
            )
            text, failed = _format_result(result, tool_name=name)
        except Exception as e:
            if logger is not None:
                logger.error("tool_handler_error", tool_name=name, error=e, exc_info=True)
            text = json.dumps({"error": type(e).__name__, "message": str(e), "tool": name})
            failed = True
        metric_name = name if name in registered_tool_names("full") else "unknown"
        get_metrics().record_tool_call(metric_name, time.perf_counter() - started, failed=failed)
        content = [text_content_cls(type="text", text=text)]
        if failed:
            from mcp.types import CallToolResult

            return CallToolResult(content=content, isError=True)
        return content
