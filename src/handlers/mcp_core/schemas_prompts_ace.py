"""Prompt template schemas and the historical ACE export."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES
from .schemas_ace import ACE_TOOLS as ACE_TOOLS

PROMPT_TOOLS: list = [
    Tool(
        name="create_prompt_template",
        description=(
            "Create a managed prompt template with version 1 and optional deployment "
            "label. Use this to make prompts first-class artifacts instead of hard-coded strings."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Unique prompt template name"},
                "description": {
                    "type": "string",
                    "description": "Human-readable prompt description",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Static system prompt section",
                },
                "user_prompt_template": {
                    "type": "string",
                    "description": "User prompt template with optional {variables}",
                },
                "variables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Template variable names used by the prompt",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional structured prompt metadata",
                },
                "deployment_label": {
                    "type": "string",
                    "description": "Optional initial deployment label (for example: production, staging)",
                },
            },
            "required": ["name", "description", "system_prompt", "user_prompt_template"],
        },
    ),
    Tool(
        name="update_prompt_template",
        description=(
            "Create a new version of an existing prompt template. Supports prompt edits, "
            "variable changes, metadata updates, and change notes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Existing prompt template name"},
                "description": {
                    "type": "string",
                    "description": "Optional updated template description",
                },
                "system_prompt": {
                    "type": "string",
                    "description": "Optional replacement system prompt",
                },
                "user_prompt_template": {
                    "type": "string",
                    "description": "Optional replacement user prompt template",
                },
                "variables": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional replacement variable list",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata patch merged into the latest version metadata",
                },
                "change_note": {
                    "type": "string",
                    "description": "Optional summary of why this version changed",
                },
            },
            "required": ["name"],
        },
    ),
    Tool(
        name="list_prompt_templates",
        description=(
            "List managed prompt templates with their latest version and deployment labels. "
            "Optionally include all versions."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "include_versions": {
                    "type": "boolean",
                    "description": "Include all versions for each template (default: false)",
                    "default": False,
                },
            },
        },
    ),
    Tool(
        name="get_prompt_template",
        description=(
            "Get a prompt template and resolve a specific version or deployment label "
            "to the exact prompt content."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Prompt template name"},
                "version": {
                    "type": "integer",
                    "description": "Optional version number to resolve",
                },
                "deployment_label": {
                    "type": "string",
                    "description": "Optional deployment label to resolve (mutually exclusive with version)",
                },
            },
            "required": ["name"],
        },
    ),
    Tool(
        name="deploy_prompt_version",
        description=(
            "Assign or move a deployment label (production, staging, canary) to a specific "
            "prompt template version."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Prompt template name"},
                "version": {"type": "integer", "description": "Version to deploy"},
                "deployment_label": {
                    "type": "string",
                    "description": "Deployment label to assign",
                },
                "allow_stable_prefix_change": {
                    "type": "boolean",
                    "description": "Acknowledge and allow deployment if the stable cacheable prefix will change",
                    "default": False,
                },
            },
            "required": ["name", "version", "deployment_label"],
        },
    ),
    Tool(
        name="compare_prompt_versions",
        description=(
            "Compare two versions of the same prompt template and return changed fields "
            "plus a unified diff."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Prompt template name"},
                "version_a": {"type": "integer", "description": "Base version"},
                "version_b": {"type": "integer", "description": "Comparison version"},
            },
            "required": ["name", "version_a", "version_b"],
        },
    ),
    Tool(
        name="render_prompt_template",
        description=(
            "Resolve and render a prompt template into cache-friendly ordered sections "
            "for a provider call."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Prompt template name"},
                "variables": {
                    "type": "object",
                    "description": "Template variables used to render the user prompt",
                },
                "version": {
                    "type": "integer",
                    "description": "Optional version number to resolve",
                },
                "deployment_label": {
                    "type": "string",
                    "description": "Optional deployment label to resolve",
                },
                "tool_definitions": {
                    "type": "string",
                    "description": "Optional serialized tool definitions to pin in the stable prefix",
                },
                "rag_context": {
                    "type": "string",
                    "description": "Optional static retrieved context to place before volatile sections",
                },
                "few_shot_examples": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional few-shot examples",
                },
                "chat_history": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional prior conversation turns",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional dynamic metadata to place in the volatile tail",
                },
            },
            "required": ["name"],
        },
    ),
    Tool(
        name="list_prefix_collisions",
        description=(
            "List rendered prompt prefixes that collide across templates so shared "
            "provider-cacheable prefixes are visible."
        ),
        inputSchema={"type": "object", "properties": {**SCOPE_PROPERTIES}},
    ),
    Tool(
        name="audit_prompt_cacheability",
        description=(
            "Audit a composed prompt for cache-friendly section ordering and volatile "
            "metadata that can break provider prefix caching."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "sections": {
                    "type": "array",
                    "description": "Ordered prompt sections using canonical names",
                    "items": {
                        "type": "object",
                        "properties": {
                            **SCOPE_PROPERTIES,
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
            },
            "required": ["sections"],
        },
    ),
]
