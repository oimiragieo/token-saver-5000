"""Schemas of the tools for savings, budgets and team reports."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

COST_TOOLS: list = [
    Tool(
        name="discover_savings",
        description=(
            "Estimate how many tokens compression would save for the files of a directory or for a "
            "list of texts. Returns the estimates, highest savings first."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory to scan",
                },
                "items": {
                    "type": "array",
                    "description": "Texts to analyze, as strings or as objects with a 'text' field",
                    "items": {
                        "oneOf": [
                            {"type": "string"},
                            {
                                "type": "object",
                                "properties": {
                                    "text": {"type": "string"},
                                    "label": {"type": "string"},
                                    "file_ext": {
                                        "type": "string",
                                        "description": "Has no effect on the estimate",
                                    },
                                },
                                "required": ["text"],
                            },
                        ]
                    },
                },
                "max_files": {
                    "type": "integer",
                    "description": "Maximum number of files to scan (default: 500)",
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
                        "Model ID, for example claude-sonnet-5, gpt-5.4 or gemini-3.5-flash"
                    ),
                },
                "tokens_per_day": {
                    "type": "integer",
                    "description": "Estimated input tokens per day per user (default: 500000)",
                },
                "team_size": {
                    "type": "integer",
                    "description": "Number of team members (default: 1)",
                },
                "compression_ratio": {
                    "type": "number",
                    "description": "Assumed share of tokens that compression removes, 0 to 1 (default: 0.7)",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="check_budget",
        description=(
            "Compare the recorded token usage with the limits for the session, the day and the "
            "month. Returns the usage, an alert level for each limit and a projection for the day "
            "and the month."
        ),
        inputSchema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "session_limit": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Limit for the session in tokens (0 = unlimited)",
                },
                "daily_limit": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Limit for the day (UTC) in tokens (0 = unlimited)",
                },
                "monthly_limit": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Limit for the month (UTC) in tokens (0 = unlimited)",
                },
                "record_tokens": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Number of used tokens to record before the check",
                },
                "tool_name": {
                    "type": "string",
                    "description": (
                        "Name of the tool that used the tokens. The result contains the total of "
                        "each named tool in the session"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="export_team_data",
        description=(
            "Combine the savings of several team members and return them as JSON, CSV or "
            "Prometheus metrics. Uses the numbers that you pass, not recorded usage."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "members": {
                    "type": "array",
                    "description": "Savings of each team member",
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
                    "description": "Format of the result: json (default), csv or prometheus",
                    "enum": ["json", "csv", "prometheus"],
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
]
