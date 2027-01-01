"""Definitions of the tools for ACE playbooks."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

ACE_TOOLS: list = [
    Tool(
        name="ace_generate",
        description=(
            "Select the guidelines of a playbook that match a task and return them as numbered "
            "steps with confidence values. The text of the steps comes from templates. No "
            "language model is called."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "task": {
                    "type": "string",
                    "description": "The task",
                },
                "context_id": {
                    "type": "string",
                    "description": "ID of the playbook (default: 'default')",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum number of steps (default: 5)",
                },
                "top_k_bullets": {
                    "type": "integer",
                    "description": "Number of guidelines per step (default: 5)",
                },
            },
            "required": ["task"],
        },
    ),
    Tool(
        name="ace_reflect",
        description=(
            "Derive insights from the steps of ace_generate and the outcome of the task. The "
            "insights come from templates. No language model is called."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "trajectory": {
                    "type": "array",
                    "description": "Steps that ace_generate returned",
                    "items": {"type": "object"},
                },
                "outcome": {
                    "type": "string",
                    "description": "Description of the result",
                },
                "success": {
                    "type": "boolean",
                    "description": "Whether the task succeeded",
                },
                "context_id": {
                    "type": "string",
                    "description": "ID of the playbook (default: 'default')",
                },
            },
            "required": ["trajectory", "outcome", "success"],
        },
    ),
    Tool(
        name="ace_curate",
        description=(
            "Add insights from ace_reflect to the playbook. Insights that are similar to an "
            "existing guideline update that guideline. If the playbook exceeds max_bullets, the "
            "guidelines with the lowest scores are removed."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "insights": {
                    "type": "array",
                    "description": "Insights that ace_reflect returned",
                    "items": {"type": "object"},
                },
                "context_id": {
                    "type": "string",
                    "description": "ID of the playbook (default: 'default')",
                },
                "max_bullets": {
                    "type": "integer",
                    "description": "Maximum number of guidelines. The ones with the lowest scores are removed",
                },
            },
            "required": ["insights"],
        },
    ),
    Tool(
        name="ace_grow_context",
        description=(
            "Add guidelines to the playbook: principles, strategies, tactics, constraints or "
            "preferences."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "bullets": {
                    "type": "array",
                    "description": "Guidelines to add",
                    "items": {
                        "type": "object",
                        "properties": {
                            **SCOPE_PROPERTIES,
                            "text": {"type": "string"},
                            "bullet_type": {
                                "type": "string",
                                "enum": [
                                    "principle",
                                    "strategy",
                                    "tactic",
                                    "constraint",
                                    "preference",
                                    "learned",
                                ],
                            },
                            "confidence": {
                                "type": "number",
                                "minimum": 0.0,
                                "maximum": 1.0,
                            },
                        },
                        "required": ["text", "bullet_type"],
                    },
                },
                "context_id": {
                    "type": "string",
                    "description": "ID of the playbook (default: 'default')",
                },
            },
            "required": ["bullets"],
        },
    ),
    Tool(
        name="ace_refine_context",
        description=("Raise or lower the confidence of guidelines after a success or a failure."),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "bullet_ids": {
                    "type": "array",
                    "description": "IDs of the guidelines",
                    "items": {"type": "string"},
                },
                "success": {
                    "type": "boolean",
                    "description": "Whether the guidelines led to success",
                },
                "confidence_boost": {
                    "type": "number",
                    "description": "Amount by which the confidence changes (default: 0.05)",
                },
                "context_id": {
                    "type": "string",
                    "description": "ID of the playbook (default: 'default')",
                },
            },
            "required": ["bullet_ids", "success"],
        },
    ),
    Tool(
        name="ace_get_playbook",
        description=(
            "Return the guidelines of the playbook with their usage, confidence and recent "
            "changes. The result can be limited by type and confidence."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "context_id": {
                    "type": "string",
                    "description": "ID of the playbook (default: 'default')",
                },
                "include_embeddings": {
                    "type": "boolean",
                    "description": "Include the embeddings (default: false)",
                },
                "min_confidence": {
                    "type": "number",
                    "description": "Leave out guidelines with a lower confidence",
                },
                "bullet_type": {
                    "type": "string",
                    "description": "Return only guidelines of this type",
                    "enum": [
                        "principle",
                        "strategy",
                        "tactic",
                        "constraint",
                        "preference",
                        "learned",
                    ],
                },
            },
            "required": [],
        },
    ),
    Tool(
        name="ace_execute_cycle",
        description=("Run ace_generate, ace_reflect and ace_curate in one call."),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "task": {
                    "type": "string",
                    "description": "The task",
                },
                "outcome": {
                    "type": "string",
                    "description": "Description of the result",
                },
                "success": {
                    "type": "boolean",
                    "description": "Whether the task succeeded",
                },
                "context_id": {
                    "type": "string",
                    "description": "ID of the playbook (default: 'default')",
                },
                "max_trajectory_steps": {
                    "type": "integer",
                    "description": "Maximum number of steps (default: 5)",
                },
            },
            "required": ["task", "outcome", "success"],
        },
    ),
]
