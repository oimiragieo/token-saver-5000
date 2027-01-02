"""Access of the application services to the MCP tools, prompts and resources."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from typing import Any

from mcp.types import GetPromptResult, Prompt, Resource, ResourceTemplate, Tool

from src.semantic_modulator.api.mcp import registry as mcp_registry
from src.semantic_modulator.api.mcp import router as mcp_router
from src.semantic_modulator.app import mcp_context_surfaces


class MCPToolingGateway:
    """List and call the tools of a profile, and provide the prompts and resources.

    ``profile`` and ``enabled_tool_names`` describe the profile that was selected last.
    """

    def __init__(self) -> None:
        self.supported_profiles = mcp_registry.SUPPORTED_TOOL_PROFILES
        self.profile = "full"
        self.enabled_tool_names: list[str] = []

    def set_profile_state(self, *, profile: str, tools: list[Tool]) -> None:
        """Store the active profile and the names of its tools."""
        self.profile = profile
        self.enabled_tool_names = [tool.name for tool in tools]

    def resolve_tools_for_profile(
        self,
        configured_profile: str,
        setup_tools: Callable[[str], list[Tool]] | None = None,
    ) -> tuple[str, list[Tool], bool]:
        """Select a profile, or the profile "full" if the configured one is unknown.

        Args:
            configured_profile: Name of the profile
            setup_tools: Function that returns the tools of a profile, for tests

        Returns:
            (active_profile, tools, used_fallback)
        """
        setup = setup_tools or mcp_registry.setup_mcp_tools
        try:
            tools = setup(configured_profile)
            active_profile = configured_profile
            used_fallback = False
        except ValueError:
            active_profile = "full"
            tools = setup(active_profile)
            used_fallback = True

        self.set_profile_state(profile=active_profile, tools=tools)
        return active_profile, tools, used_fallback

    def list_tools(self, profile: str | None = None) -> list[Tool]:
        """Return the tools of a profile and make it the active one.

        Without an argument, the active profile is used.
        """
        selected_profile = profile or self.profile
        tools = mcp_registry.setup_mcp_tools(selected_profile)
        self.set_profile_state(profile=selected_profile, tools=tools)
        return tools

    def list_prompts(self) -> list[Prompt]:
        return mcp_context_surfaces.list_prompts()

    def get_prompt(self, name: str, arguments: Any) -> GetPromptResult:
        return mcp_context_surfaces.get_prompt(name, arguments)

    def list_resources(self, profile: str | None = None) -> list[Resource]:
        selected_profile = profile or self.profile
        return mcp_context_surfaces.list_resources(self, selected_profile)

    def list_resource_templates(self) -> list[ResourceTemplate]:
        return mcp_context_surfaces.list_resource_templates()

    async def read_resource(self, uri: str, context: Any, profile: str | None = None) -> Any:
        selected_profile = profile or self.profile
        return await mcp_context_surfaces.read_resource(
            uri,
            tooling=self,
            profile=selected_profile,
            context=context,
        )

    async def route_tool_call(
        self,
        name: str,
        arguments: Any,
        context: Any,
        tool_profile: str,
    ) -> Any:
        """Call a tool through the MCP router and return its result."""
        route_fn: Callable[[str, Any, Any, str], Awaitable[Any]] = mcp_router.route_tool_call
        return await route_fn(name, arguments, context, tool_profile)
