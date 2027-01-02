"""Select the tools of a profile."""

from mcp.types import Tool

from ._constants import CORE_STABLE_TOOL_NAMES, SUPPORTED_TOOL_PROFILES


def _normalize_tool_profile(profile: str) -> str:
    normalized = (profile or "full").strip().lower()
    if normalized not in SUPPORTED_TOOL_PROFILES:
        raise ValueError(
            f"Unknown tool profile '{profile}'. "
            f"Supported profiles: {sorted(SUPPORTED_TOOL_PROFILES)}"
        )
    return normalized


def _enabled_tool_names(all_names: set[str], profile: str) -> set[str]:
    normalized = _normalize_tool_profile(profile)
    if normalized == "full":
        return set(all_names)
    return set(all_names) & CORE_STABLE_TOOL_NAMES


def _tools_for_profile(tools: list[Tool], profile: str) -> list[Tool]:
    enabled_names = _enabled_tool_names({tool.name for tool in tools}, profile)
    return [tool for tool in tools if tool.name in enabled_names]
