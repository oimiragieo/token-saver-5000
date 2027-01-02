"""Selection of the tool profile when the server starts."""

from __future__ import annotations

from typing import Any


class ToolProfileBootstrapService:
    """Select the tool profile and log the result."""

    @staticmethod
    def bootstrap(*, configured_profile: str, tooling: Any, logger: Any) -> tuple[str, list[str]]:
        """Return the active profile and the names of its tools.

        An unknown profile is logged as a warning and replaced with "full".
        """
        active_profile, enabled_tools, used_fallback = tooling.resolve_tools_for_profile(
            configured_profile
        )
        if used_fallback:
            logger.warning(
                "invalid_tool_profile",
                configured_profile=configured_profile,
                fallback_profile="full",
            )

        logger.info(
            "mcp_tool_profile_active",
            profile=active_profile,
            enabled_tools=len(enabled_tools),
            supported_profiles=sorted(tooling.supported_profiles),
        )
        return active_profile, [tool.name for tool in enabled_tools]
