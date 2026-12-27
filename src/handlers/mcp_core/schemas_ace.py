"""ACE tool definitions."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

ACE_TOOLS: list = [
    Tool(
        name="ace_generate",
        description=(
            "[AFM] ACE GENERATE: Generate reasoning trajectory for a task using ACE playbook. "
            "Produces step-by-step reasoning that applies relevant bullets from the playbook. "
            "Each step includes relevant guidelines, reasoning, and confidence scores. "
            "Use this to guide semantic node selection and compression decisions."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "task": {
                    "type": "string",
                    "description": "The task or query to reason about",
                },
                "context_id": {
                    "type": "string",
                    "description": "ACE context identifier (default: 'default')",
                },
                "max_steps": {
                    "type": "integer",
                    "description": "Maximum trajectory steps (default: 5)",
                },
                "top_k_bullets": {
                    "type": "integer",
                    "description": "Bullets to consider per step (default: 5)",
                },
            },
            "required": ["task"],
        },
    ),
    Tool(
        name="ace_reflect",
        description=(
            "[ANALYZE] ACE REFLECT: Extract insights from a reasoning trajectory. "
            "Analyzes what worked (successes) and what didn't (failures) to formulate new bullets. "
            "Returns insights with confidence scores and reasoning. "
            "Use after completing a task to learn and improve the playbook."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "trajectory": {
                    "type": "array",
                    "description": "Generated reasoning trajectory from ace_generate",
                    "items": {"type": "object"},
                },
                "outcome": {
                    "type": "string",
                    "description": "What actually happened (result description)",
                },
                "success": {
                    "type": "boolean",
                    "description": "Whether the trajectory led to success",
                },
                "context_id": {
                    "type": "string",
                    "description": "ACE context identifier (default: 'default')",
                },
            },
            "required": ["trajectory", "outcome", "success"],
        },
    ),
    Tool(
        name="ace_curate",
        description=(
            "[CURATE] ACE CURATE: Integrate insights into playbook via delta updates. "
            "Applies incremental changes (add/update/remove bullets) with semantic deduplication. "
            "Prevents context collapse through grow-and-refine strategy. "
            "Use after reflecting to evolve the playbook."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "insights": {
                    "type": "array",
                    "description": "Insights from ace_reflect",
                    "items": {"type": "object"},
                },
                "context_id": {
                    "type": "string",
                    "description": "ACE context identifier (default: 'default')",
                },
                "max_bullets": {
                    "type": "integer",
                    "description": "Maximum bullets (triggers pruning if exceeded)",
                },
            },
            "required": ["insights"],
        },
    ),
    Tool(
        name="ace_grow_context",
        description=(
            "[ADD] ACE GROW: Manually add bullets to playbook (grow operation). "
            "Directly insert principles, strategies, tactics, constraints, or preferences. "
            "Use to seed domain-specific knowledge or codify team standards. "
            "Each bullet gets an embedding for semantic operations."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "bullets": {
                    "type": "array",
                    "description": "Bullets to add",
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
                    "description": "ACE context identifier (default: 'default')",
                },
            },
            "required": ["bullets"],
        },
    ),
    Tool(
        name="ace_refine_context",
        description=(
            "[ACE] ACE REFINE: Update bullet performance based on feedback (refine operation). "
            "Adjusts confidence scores for specific bullets based on success/failure. "
            "Use to reinforce successful patterns or penalize failed approaches. "
            "Enables continuous improvement of the playbook."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "bullet_ids": {
                    "type": "array",
                    "description": "Bullet IDs to update",
                    "items": {"type": "string"},
                },
                "success": {
                    "type": "boolean",
                    "description": "Whether these bullets led to success",
                },
                "confidence_boost": {
                    "type": "number",
                    "description": "Adjustment amount (default: 0.05)",
                },
                "context_id": {
                    "type": "string",
                    "description": "ACE context identifier (default: 'default')",
                },
            },
            "required": ["bullet_ids", "success"],
        },
    ),
    Tool(
        name="ace_get_playbook",
        description=(
            "[ACE] ACE GET PLAYBOOK: Retrieve current ACE playbook state. "
            "Returns all bullets with performance stats, versioning, and delta history. "
            "Supports filtering by confidence, bullet type, or custom criteria. "
            "Use to inspect the evolved playbook and understand learned patterns."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "context_id": {
                    "type": "string",
                    "description": "ACE context identifier (default: 'default')",
                },
                "include_embeddings": {
                    "type": "boolean",
                    "description": "Include bullet embeddings (default: false)",
                },
                "min_confidence": {
                    "type": "number",
                    "description": "Filter bullets below this confidence",
                },
                "bullet_type": {
                    "type": "string",
                    "description": "Filter by bullet type",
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
        description=(
            "[SYNC] ACE EXECUTE CYCLE: Execute complete ACE cycle (Generate -> Reflect -> Curate). "
            "Convenience tool that combines the three-step ACE process into one call. "
            "Generates trajectory, reflects on outcome, and curates insights automatically. "
            "Use for rapid iteration and continuous playbook improvement."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "task": {
                    "type": "string",
                    "description": "The task or query",
                },
                "outcome": {
                    "type": "string",
                    "description": "What actually happened",
                },
                "success": {
                    "type": "boolean",
                    "description": "Whether the task succeeded",
                },
                "context_id": {
                    "type": "string",
                    "description": "ACE context identifier (default: 'default')",
                },
                "max_trajectory_steps": {
                    "type": "integer",
                    "description": "Maximum trajectory steps (default: 5)",
                },
            },
            "required": ["task", "outcome", "success"],
        },
    ),
]
