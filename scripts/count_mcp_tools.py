"""Print the tool counts from the live MCP registry for each supported profile."""

from src.handlers.mcp_core import SUPPORTED_TOOL_PROFILES, registered_tool_names

if __name__ == "__main__":
    for profile in sorted(SUPPORTED_TOOL_PROFILES):
        print(f"{profile}: {len(registered_tool_names(profile))}")
