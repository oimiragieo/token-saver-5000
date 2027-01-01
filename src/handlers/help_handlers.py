"""Handler for the tool_help tool."""

import json
import logging
from functools import lru_cache
from typing import Any, Dict

from ..types import HandlerContext
from .help_tool_registry import (
    TOOL_HELP_REGISTRY,
    _AUTO_CATEGORY_BY_PREFIX,
    _AUTO_CATEGORY_BY_TOOL,
    _AUTO_RELATED_TOOLS,
)

logger = logging.getLogger("semantic-modulator")


def _infer_tool_category(tool_name: str) -> str:
    for prefix, category in _AUTO_CATEGORY_BY_PREFIX.items():
        if tool_name.startswith(prefix):
            return category
    return _AUTO_CATEGORY_BY_TOOL.get(tool_name, "General")


def _placeholder_value(param_name: str, schema: Dict[str, Any]) -> Any:
    explicit_values = {
        "file_id": "doc_1",
        "doc_id": "doc_1",
        "bundle_id": "bundle_1",
        "memory_id": "mem_1",
        "run_id": "run_1",
        "dataset_name": "release-gate",
        "name": "example-name",
        "query": "authentication flow",
        "text": "Representative context text",
        "directory": ".",
        "file_path": "src\\app.py",
        "content_type": "code",
        "model": "claude-sonnet-4.6",
        "workspace_id": "acme",
        "user_id": "alice",
        "agent_id": "assistant",
        "session_id": "session-1",
        "version": 1,
        "top_k": 5,
        "limit": 10,
        "keep_ratio": 0.5,
        "token_budget": 1200,
        "current_tokens": 4000,
        "context_limit": 8000,
        "num_nodes": 5,
        "original_tokens": 100000,
        "compressed_tokens": 20000,
        "max_concurrent": 4,
        "verbose": True,
    }
    if param_name in explicit_values:
        return explicit_values[param_name]

    schema_type = schema.get("type")
    if schema_type == "integer":
        return 1
    if schema_type == "number":
        return 0.5
    if schema_type == "boolean":
        return True
    if schema_type == "array":
        return []
    if schema_type == "object":
        return {}
    return "example"


def _schema_parameters(input_schema: Dict[str, Any]) -> Dict[str, str]:
    properties = input_schema.get("properties", {})
    required = set(input_schema.get("required", []))
    parameters: Dict[str, str] = {}
    for name, schema in properties.items():
        description = schema.get("description") or f"{name} parameter"
        if name in required and "(required)" not in description.lower():
            description = f"{description} (required)"
        parameters[name] = description
    return parameters


def _schema_example_args(input_schema: Dict[str, Any]) -> Dict[str, Any]:
    properties = input_schema.get("properties", {})
    required = input_schema.get("required", [])
    if not required:
        return {}
    return {name: _placeholder_value(name, properties.get(name, {})) for name in required}


def _auto_related_tools(tool_name: str, category: str) -> list[str]:
    related = _AUTO_RELATED_TOOLS.get(tool_name)
    if related:
        return related

    registry = TOOL_HELP_REGISTRY
    same_category = [
        name
        for name, info in registry.items()
        if info.get("category") == category and name != tool_name
    ]
    return same_category[:3]


@lru_cache(maxsize=1)
def get_tool_help_registry() -> Dict[str, Dict[str, Any]]:
    """Return the help of all registered MCP tools.

    Tools without an entry in TOOL_HELP_REGISTRY get one that is derived from their schema.
    """
    registry = {name: dict(info) for name, info in TOOL_HELP_REGISTRY.items()}

    from .mcp_core import setup_mcp_tools

    for tool in setup_mcp_tools():
        if tool.name in registry:
            continue

        category = _infer_tool_category(tool.name)
        parameters = _schema_parameters(tool.inputSchema)
        example_args = _schema_example_args(tool.inputSchema)

        registry[tool.name] = {
            "category": category,
            "description": tool.description,
            "parameters": parameters,
            "examples": [
                {
                    "description": f"Basic {tool.name} invocation",
                    "args": example_args,
                }
            ],
            "tips": [
                "Use tool_help with verbose=true to see all examples.",
                "Use the related tools for the next steps of a longer workflow.",
            ],
            "related_tools": _auto_related_tools(tool.name, category),
        }

    return registry


async def handle_tool_help(context: HandlerContext, args: Dict[str, Any]) -> str:
    """
    Return the help of one tool, or the list of all tools without ``tool_name``.

    Args:
        context: Server context (unused for help)
        args: Tool arguments:
            - tool_name: Name of the tool
            - verbose: Include all examples instead of the first (default: False)

    Returns:
        JSON string
    """
    tool_name = args.get("tool_name", "")
    verbose = args.get("verbose", False)
    registry = get_tool_help_registry()

    if not tool_name:
        categories: Dict[str, list] = {}
        for name, info in registry.items():
            cat = info.get("category", "Other")
            if cat not in categories:
                categories[cat] = []
            categories[cat].append(
                {
                    "name": name,
                    "description": info.get("description", "")[:80] + "...",
                }
            )

        return json.dumps(
            {
                "status": "tool_list",
                "message": "Specify tool_name to get the help of one tool",
                "available_tools": categories,
                "total_tools": len(registry),
                "recommended_workflow": {
                    "description": "Typical sequence of tools to compress and read a document",
                    "steps": [
                        {
                            "step": 1,
                            "tool": "should_compress",
                            "purpose": "Check whether compression is useful for the size of the content",
                        },
                        {
                            "step": 2,
                            "tool": "ingest_context",
                            "purpose": "Store a document. Set chunking_strategy='semantic' to split it by meaning",
                        },
                        {
                            "step": 3,
                            "tool": "read_skeleton",
                            "purpose": "Read a shortened version. Use anchored_keywords to keep important terms",
                        },
                        {
                            "step": 4,
                            "tool": "search_semantic",
                            "purpose": "Find information in the stored documents",
                        },
                        {
                            "step": 5,
                            "tool": "modulate_region",
                            "purpose": "Read single nodes at a chosen level of detail",
                        },
                        {
                            "step": 6,
                            "tool": "advise_context",
                            "purpose": "Get recommendations for a model",
                        },
                    ],
                },
                "tool_profiles": {
                    "core_stable": {
                        "tools": [
                            "ingest_context",
                            "read_skeleton",
                            "modulate_region",
                            "search_semantic",
                            "get_stats",
                            "list_documents",
                            "delete_document",
                        ],
                        "description": "The tools for storing, reading and searching documents. Use this profile to keep the tool definitions in the prompt short.",
                    },
                    "full": {
                        "tools": f"All {len(registry)} tools",
                        "description": "All tools. Their definitions take more space in the prompt.",
                    },
                },
            },
            indent=2,
        )

    if tool_name not in registry:
        suggestions = [
            name
            for name in registry.keys()
            if tool_name.lower() in name.lower() or name.lower() in tool_name.lower()
        ]

        return json.dumps(
            {
                "status": "not_found",
                "tool_name": tool_name,
                "message": f"Tool '{tool_name}' not found in help registry.",
                "suggestions": suggestions[:5] if suggestions else [],
                "tip": "Use tool_help without tool_name to see all available tools.",
            },
            indent=2,
        )

    info = registry[tool_name]
    result = {
        "tool": tool_name,
        "category": info.get("category", "Other"),
        "description": info.get("description", ""),
        "parameters": info.get("parameters", {}),
        "tips": info.get("tips", []),
        "related_tools": info.get("related_tools", []),
    }
    if "output_fields" in info:
        result["output_fields"] = info.get("output_fields", [])

    if verbose:
        result["examples"] = info.get("examples", [])
    else:
        examples = info.get("examples", [])
        if examples:
            result["example"] = examples[0]
            if len(examples) > 1:
                result["more_examples"] = f"Use verbose=true to see {len(examples)} examples"

    return json.dumps(result, indent=2)
