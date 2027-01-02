"""Prompts and resources of the Token Saver MCP server."""

from __future__ import annotations

import json
from typing import Any
from urllib.parse import urlparse

from mcp.types import (
    GetPromptResult,
    Prompt,
    PromptArgument,
    PromptMessage,
    Resource,
    ResourceTemplate,
    TextContent,
    TextResourceContents,
)
from pydantic import AnyUrl

from ...handlers.help_handlers import handle_tool_help
from ...mcp_install import SERVER_KEY, inspect_mcp_installation


def _prompt_catalog() -> list[dict[str, Any]]:
    return [
        {
            "name": "document_compression_workflow",
            "description": "Instructions to ingest a document, read its skeleton and find evidence for a goal.",
            "arguments": [
                PromptArgument(
                    name="goal",
                    description="What the user wants to do with the document.",
                    required=True,
                ),
                PromptArgument(
                    name="file_id",
                    description="Optional ID of the document.",
                    required=False,
                ),
                PromptArgument(
                    name="query",
                    description="Optional question to use for the skeleton and the search.",
                    required=False,
                ),
            ],
        },
        {
            "name": "prompt_cache_review",
            "description": "Instructions to check whether providers can cache a prompt and to find causes of cache misses.",
            "arguments": [
                PromptArgument(
                    name="user_prompt",
                    description="Prompt or prompt sections to check.",
                    required=True,
                ),
                PromptArgument(
                    name="model",
                    description="Optional model or model family, such as claude or gpt-4.1.",
                    required=False,
                ),
                PromptArgument(
                    name="harness",
                    description="Optional client, such as Claude Code or Codex.",
                    required=False,
                ),
            ],
        },
        {
            "name": "mcp_setup_assistant",
            "description": "Instructions to choose how to install the Token Saver MCP server and to check the result.",
            "arguments": [
                PromptArgument(
                    name="target",
                    description="Optional target: desktop, project or portable_project (default: desktop).",
                    required=False,
                ),
                PromptArgument(
                    name="environment",
                    description="Optional description of the environment, such as Windows, macOS or a shared repository.",
                    required=False,
                ),
            ],
        },
    ]


def list_prompts() -> list[Prompt]:
    return [
        Prompt(
            name=item["name"],
            description=item["description"],
            arguments=item["arguments"],
        )
        for item in _prompt_catalog()
    ]


def _required_argument(arguments: dict[str, object], name: str, prompt_name: str) -> str:
    value = arguments.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{prompt_name} requires a non-empty '{name}' argument.")
    return value.strip()


def _optional_argument(arguments: dict[str, object], name: str) -> str | None:
    value = arguments.get(name)
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def get_prompt(name: str, arguments: dict[str, object] | None) -> GetPromptResult:
    args = arguments or {}
    if name == "document_compression_workflow":
        goal = _required_argument(args, "goal", name)
        file_id = _optional_argument(args, "file_id")
        query = _optional_argument(args, "query")
        prompt_text = "\n".join(
            [
                "Use Token Saver 5000 to work with a document.",
                "Use these tools in this order: ingest_context, read_skeleton, search_semantic, modulate_region, check_blind_spots.",
                f"Goal: {goal}",
                f"file_id: {file_id or 'none given. Choose one that describes the document'}",
                f"Query: {query or 'none given. Derive one from the goal'}",
                "Read the skeleton before you read single nodes, and cite the nodes that support the answer.",
            ]
        )
        return GetPromptResult(
            description="Work with a compressed document",
            messages=[
                PromptMessage(role="user", content=TextContent(type="text", text=prompt_text))
            ],
        )

    if name == "prompt_cache_review":
        user_prompt = _required_argument(args, "user_prompt", name)
        model = _optional_argument(args, "model") or "unspecified"
        harness = _optional_argument(args, "harness") or "unspecified"
        prompt_text = "\n".join(
            [
                "Check whether providers can cache this prompt and whether cache hits can be measured.",
                "Use these tools in this order: audit_prompt_cacheability, render_prompt_template (only for stored templates), assess_cache_compatibility, capture_cache_telemetry, diagnose_cache_miss.",
                f"Model: {model}",
                f"Client: {harness}",
                "Prompt:",
                user_prompt,
                "Report the order of the sections, content that changes between requests, missing usage data and specific fixes.",
            ]
        )
        return GetPromptResult(
            description="Check a prompt for caching",
            messages=[
                PromptMessage(role="user", content=TextContent(type="text", text=prompt_text))
            ],
        )

    if name == "mcp_setup_assistant":
        target = _optional_argument(args, "target") or "desktop"
        environment = _optional_argument(args, "environment") or "unspecified"
        prompt_text = "\n".join(
            [
                "Help the user to install the Token Saver MCP server.",
                "Start with token-saver-setup, which recommends a command. Use token-saver-install-mcp for the other modes.",
                "Options of token-saver-install-mcp: --project-config, --portable-project-config, --uninstall, --print-config.",
                "After the setup, ask the user to run token-saver-install-mcp --doctor.",
                f"Target: {target}",
                f"Environment: {environment}",
                "Explain why the chosen mode fits the environment, and change only what is necessary.",
            ]
        )
        return GetPromptResult(
            description="Install the Token Saver MCP server",
            messages=[
                PromptMessage(role="user", content=TextContent(type="text", text=prompt_text))
            ],
        )

    raise ValueError(f"Unknown prompt '{name}'.")


def list_resources(tooling: Any, profile: str) -> list[Resource]:
    tools = tooling.list_tools(profile=profile)
    return [
        Resource(
            name="tool_catalog",
            uri=AnyUrl("token-saver://catalog/tools"),
            description="Tools of the active profile.",
            mimeType="application/json",
        ),
        Resource(
            name="prompt_catalog",
            uri=AnyUrl("token-saver://catalog/prompts"),
            description="Prompts of the server with their arguments.",
            mimeType="application/json",
        ),
        Resource(
            name="server_instructions",
            uri=AnyUrl("token-saver://instructions/server"),
            description="Instructions for using the tools of the server.",
            mimeType="text/markdown",
        ),
        Resource(
            name="document_workflow",
            uri=AnyUrl("token-saver://workflow/document-compression"),
            description="Steps to compress and read a document.",
            mimeType="text/markdown",
        ),
        Resource(
            name="prompt_cache_workflow",
            uri=AnyUrl("token-saver://workflow/prompt-caching"),
            description="Steps to check prompt caching.",
            mimeType="text/markdown",
        ),
        Resource(
            name="install_modes",
            uri=AnyUrl("token-saver://config/install-modes"),
            description="Commands that install, check and remove the server.",
            mimeType="text/markdown",
        ),
        Resource(
            name="installation_status",
            uri=AnyUrl("token-saver://status/mcp-installation"),
            description="Whether the server is configured in Claude Desktop and in the project.",
            mimeType="application/json",
        ),
        Resource(
            name="tool_count",
            uri=AnyUrl("token-saver://status/tool-count"),
            description="Number of tools in the active profile.",
            mimeType="application/json",
            size=len(tools),
        ),
    ]


def list_resource_templates() -> list[ResourceTemplate]:
    return [
        ResourceTemplate(
            name="tool_help",
            uriTemplate="token-saver://tool/{name}/help",
            description="Help for one tool.",
            mimeType="application/json",
        )
    ]


async def read_resource(
    uri: str, *, tooling: Any, profile: str, context: Any
) -> list[TextResourceContents]:
    parsed = urlparse(uri)
    tools = tooling.list_tools(profile=profile)
    tool_names = [tool.name for tool in tools]

    if uri == "token-saver://catalog/tools":
        text = json.dumps(
            {
                "profile": profile,
                "total_tools": len(tools),
                "tools": [{"name": tool.name, "description": tool.description} for tool in tools],
            },
            indent=2,
        )
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="application/json", text=text)]

    if uri == "token-saver://catalog/prompts":
        text = json.dumps(
            {
                "prompts": [
                    {
                        "name": item["name"],
                        "description": item["description"],
                        "arguments": [
                            {
                                "name": argument.name,
                                "description": argument.description,
                                "required": argument.required,
                            }
                            for argument in item["arguments"]
                        ],
                    }
                    for item in _prompt_catalog()
                ]
            },
            indent=2,
        )
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="application/json", text=text)]

    if uri == "token-saver://instructions/server":
        text = "\n".join(
            [
                "# Token Saver server instructions",
                "",
                "- Call `read_skeleton` before `modulate_region`.",
                "- Use `search_semantic` to find relevant nodes before you read them.",
                "- Use `check_blind_spots` before you answer from compressed content.",
                "- For prompt caching, call `audit_prompt_cacheability` before you look at cache data.",
                f"- Active profile: `{profile}` with {len(tool_names)} tools.",
            ]
        )
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="text/markdown", text=text)]

    if uri == "token-saver://workflow/document-compression":
        text = "\n".join(
            [
                "# Document compression workflow",
                "",
                "1. `ingest_context` stores the document under a `file_id`.",
                "2. `read_skeleton` shows its important nodes.",
                "3. `search_semantic` finds nodes for a question.",
                "4. `modulate_region` returns the content of the nodes.",
                "5. `check_blind_spots` shows important nodes that the answer missed.",
            ]
        )
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="text/markdown", text=text)]

    if uri == "token-saver://workflow/prompt-caching":
        text = "\n".join(
            [
                "# Prompt caching workflow",
                "",
                "1. `audit_prompt_cacheability` checks the order of the prompt sections.",
                "2. `render_prompt_template` fills in a stored template, if you use one.",
                "3. `assess_cache_compatibility` shows which cache data the provider and client report.",
                "4. `capture_cache_telemetry` reads the cache data in a provider response.",
                "5. `diagnose_cache_miss` finds the cause of a cache miss.",
            ]
        )
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="text/markdown", text=text)]

    if uri == "token-saver://config/install-modes":
        text = "\n".join(
            [
                "# Token Saver MCP install modes",
                "",
                "- `token-saver-setup`: show the current setup and the recommended next command.",
                "- `token-saver-setup --auto`: apply the recommended setup to the current project.",
                "- `token-saver-setup --uninstall --desktop|--project|--portable-project`: remove one entry.",
                "- `token-saver-setup --uninstall-all`: remove the Claude Desktop and project entries.",
                "- `token-saver-install-mcp`: add the server to Claude Desktop.",
                "- `token-saver-install-mcp --project-config`: add it to `.mcp.json` in the current directory, or in `--project-root`.",
                "- `token-saver-install-mcp --portable-project-config`: the same, without paths of this machine.",
                "- `token-saver-install-mcp --uninstall`: remove it from Claude Desktop.",
                "- `token-saver-install-mcp --project-config --uninstall`: remove it from the project file.",
                "- `token-saver-install-mcp --print-config`: print the JSON and write nothing.",
                "- `token-saver-install-mcp --doctor [--human]`: check the command and both entries.",
            ]
        )
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="text/markdown", text=text)]

    if uri == "token-saver://status/mcp-installation":
        text = json.dumps(inspect_mcp_installation(), indent=2)
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="application/json", text=text)]

    if uri == "token-saver://status/tool-count":
        text = json.dumps(
            {"profile": profile, "total_tools": len(tools), "server_key": SERVER_KEY},
            indent=2,
        )
        return [TextResourceContents(uri=AnyUrl(uri), mimeType="application/json", text=text)]

    if parsed.scheme == "token-saver" and parsed.netloc == "tool":
        path_parts = [part for part in parsed.path.split("/") if part]
        if len(path_parts) == 2 and path_parts[1] == "help":
            tool_name = path_parts[0]
            help_text = await handle_tool_help(context, {"tool_name": tool_name, "verbose": True})
            return [
                TextResourceContents(uri=AnyUrl(uri), mimeType="application/json", text=help_text)
            ]

    raise ValueError(f"Unknown resource '{uri}'.")
