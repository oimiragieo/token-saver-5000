"""Schemas of the tools for prompt templates.

``registry`` also imports ``ACE_TOOLS`` from this module.
"""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES
from .schemas_ace import ACE_TOOLS as ACE_TOOLS

PROMPT_TOOLS: list = [
    Tool(
        name="create_prompt_template",
        description=("Create a prompt template with version 1 and an optional deployment label."),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Unique name of the template"},
                "description": {
                    "type": "string",
                    "description": "Description of the template",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "System prompt. Put text that rarely changes here",
                },
                "user_prompt_template": {
                    "type": "string",
                    "description": (
                        "User prompt with optional {variables}. Other braces, such as those of "
                        "JSON, stay as they are"
                    ),
                },
                "variables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Names of the variables in the template",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata",
                },
                "deployment_label": {
                    "type": "string",
                    "description": "Optional deployment label, such as production or staging",
                },
            },
            "required": ["name", "description", "system_prompt", "user_prompt_template"],
        },
    ),
    Tool(
        name="update_prompt_template",
        description=(
            "Create a new version of a prompt template, with changed prompts, variables, "
            "metadata or change notes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Name of the template"},
                "description": {
                    "type": "string",
                    "description": "Optional new description",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional new system prompt",
                },
                "user_prompt_template": {
                    "type": "string",
                    "description": "Optional new user prompt",
                },
                "variables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional new list of variable names",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata to merge into the metadata of the latest version",
                },
                "change_note": {
                    "type": "string",
                    "description": "Optional reason for the change",
                },
            },
            "required": ["name"],
        },
    ),
    Tool(
        name="list_prompt_templates",
        description=(
            "List the prompt templates with their latest version and deployment labels, "
            "optionally with all versions."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "include_versions": {
                    "type": "boolean",
                    "description": "Include all versions of each template (default: false)",
                    "default": False,
                },
            },
        },
    ),
    Tool(
        name="get_prompt_template",
        description=(
            "Return a prompt template in a specific version or the version of a deployment "
            "label."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Name of the template"},
                "version": {
                    "type": "integer",
                    "description": "Optional version number (default: the latest version)",
                },
                "deployment_label": {
                    "type": "string",
                    "description": "Optional deployment label. Do not combine it with version",
                },
            },
            "required": ["name"],
        },
    ),
    Tool(
        name="deploy_prompt_version",
        description=(
            "Point a deployment label, such as production or staging, to a version of a prompt "
            "template."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Name of the template"},
                "version": {"type": "integer", "description": "Number of the version"},
                "deployment_label": {
                    "type": "string",
                    "description": "Deployment label, such as production or staging",
                },
                "allow_stable_prefix_change": {
                    "type": "boolean",
                    "description": "Allow the deployment although the cacheable prefix changes",
                    "default": False,
                },
            },
            "required": ["name", "version", "deployment_label"],
        },
    ),
    Tool(
        name="compare_prompt_versions",
        description=(
            "Return the changed fields and a unified diff between two versions of a prompt "
            "template."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Name of the template"},
                "version_a": {"type": "integer", "description": "Number of the first version"},
                "version_b": {"type": "integer", "description": "Number of the second version"},
            },
            "required": ["name", "version_a", "version_b"],
        },
    ),
    Tool(
        name="render_prompt_template",
        description=(
            "Fill in a prompt template and return its sections in an order that suits prompt "
            "caching: unchanging content first."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Name of the template"},
                "variables": {
                    "type": "object",
                    "description": "Values of the template variables",
                },
                "version": {
                    "type": "integer",
                    "description": "Optional version number (default: the latest version)",
                },
                "deployment_label": {
                    "type": "string",
                    "description": "Optional deployment label. Do not combine it with version",
                },
                "tool_definitions": {
                    "type": "string",
                    "description": "Optional tool definitions as text, placed in the stable prefix",
                },
                "rag_context": {
                    "type": "string",
                    "description": "Optional retrieved context, placed before the sections that change",
                },
                "few_shot_examples": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional examples for the model",
                },
                "chat_history": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional earlier messages of the conversation",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata, placed at the end with the sections that change",
                },
                "enforce_stability": {
                    "type": "boolean",
                    "description": "Reject a prompt whose stable prefix contains changing content (default: false)",
                },
                "max_stable_prefix_chars": {
                    "type": "integer",
                    "description": "Number of characters of the stable prefix to check (default: 5000)",
                    "minimum": 1,
                },
            },
            "required": ["name"],
        },
    ),
    Tool(
        name="list_prefix_collisions",
        description=(
            "List the prompt templates whose rendered prompts start with the same text and can "
            "share a prompt cache."
        ),
        inputSchema={"type": "object", "properties": {**SCOPE_PROPERTIES}},
    ),
    Tool(
        name="audit_prompt_cacheability",
        description=(
            "Check whether the sections of a prompt are in an order that suits prompt caching, "
            "and whether changing values such as timestamps are in the part that should be "
            "cached."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "sections": {
                    "type": "array",
                    "description": "Sections of the prompt in order, each with a standard name and its text",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "enum": [
                                    "tool_definitions",
                                    "system_instructions",
                                    "rag_context",
                                    "few_shot_examples",
                                    "chat_history",
                                    "metadata",
                                    "user_query",
                                ],
                            },
                            "content": {"type": "string"},
                        },
                        "required": ["name", "content"],
                    },
                },
                "max_stable_prefix_chars": {
                    "type": "integer",
                    "description": "Number of characters of the stable prefix to check (default: 5000)",
                    "minimum": 1,
                },
            },
            "required": ["sections"],
        },
    ),
]
