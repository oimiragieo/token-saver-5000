"""Savings, budget, and team export schemas."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

COST_TOOLS: list = [
    Tool(
        name="discover_savings",
        description=(
            "Discover missed token savings opportunities. "
            "Scans a directory or list of text items to estimate what could be compressed. "
            "Returns ranked opportunities with estimated savings per file. "
            "Use before ingesting content to prioritize which files benefit most."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory path to scan for compressible files",
                },
                "items": {
                    "type": "array",
                    "description": "List of text items to analyze. Each item may be a plain string or an object with a 'text' field.",
                    "items": {
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "text": {"type": "string"},
                                    "label": {"type": "string"},
                                    "file_ext": {"type": "string"},
                                },
                                "required": ["text"],
                            },
                        ]
                    },
                },
                "max_files": {
                    "type": "integer",
                    "description": "Max files to scan in directory mode (default 500)",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="calculate_roi",
        description=(
            "Estimate the monthly cost of input tokens with and without compression, "
            "and compare the savings with the price of the hosted Pro plan. "
            "The estimate uses the numbers that you supply, not recorded usage."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": (
                        "Model identifier (e.g., claude-sonnet-4-6, gpt-4o, gemini-2.5-pro)"
                    ),
                },
                "tokens_per_day": {
                    "type": "integer",
                    "description": "Estimated input tokens per day per user (default 500000)",
                },
                "team_size": {
                    "type": "integer",
                    "description": "Number of team members (default 1)",
                },
                "compression_ratio": {
                    "type": "number",
                    "description": "Assumed share of tokens that compression removes, 0 to 1 (default 0.85)",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="check_budget",
        description=(
            "Check token budget usage against configured limits. "
            "Supports per-session, daily, and monthly budgets. "
            "Returns usage status, alert level, and projected usage. "
            "Schema rejects unknown fields (e.g. legacy 'period' arg) so "
            "MCP agents get explicit validation errors instead of silent "
            "argument-drops."
        ),
        inputSchema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "session_limit": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Session token budget limit (0 = unlimited)",
                },
                "daily_limit": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Daily token budget limit (UTC, 0 = unlimited)",
                },
                "monthly_limit": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Monthly token budget limit (UTC, 0 = unlimited)",
                },
                "record_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Record new token usage before checking budget",
                },
                "tool_name": {
                    "type": "string",
                    "description": "Name of tool that consumed the tokens (for tracking)",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="export_team_data",
        description=(
            "Export aggregated team savings data. "
            "Supports JSON, CSV, and Prometheus exposition formats. "
            "Use for team dashboards, monitoring, and cost reporting."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "members": {
                    "type": "array",
                    "description": "Team member stats to aggregate",
                    "items": {
                        "type": "object",
                        "properties": {
                            "user_id": {"type": "string"},
                            "sessions": {"type": "integer"},
                            "original_tokens": {"type": "integer"},
                            "compressed_tokens": {"type": "integer"},
                            "operations": {"type": "integer"},
                        },
                        "required": ["user_id"],
                    },
                },
                "format": {
                    "type": "string",
                    "description": "Export format: json (default), csv, prometheus",
                    "enum": ["json", "csv", "prometheus"],
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
]
