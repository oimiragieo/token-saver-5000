"""Schemas of the tools for models, prompt caches, datasets and experiments."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

MODEL_TOOLS: list = [
    Tool(
        name="get_provider_profile",
        description="Return the prices, prompt cache fields and prompt recommendations for a model.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model ID"},
            },
            "required": ["model"],
        },
    ),
    Tool(
        name="estimate_model_cost",
        description=(
            "Estimate the cost savings for a model from the token counts before and after "
            "compression."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model ID"},
                "original_tokens": {
                    "type": "integer",
                    "description": "Number of tokens before compression",
                },
                "compressed_tokens": {
                    "type": "integer",
                    "description": "Number of tokens after compression",
                },
            },
            "required": ["model", "original_tokens", "compressed_tokens"],
        },
    ),
    Tool(
        name="optimize_for_model",
        description=(
            "Recommend a level of detail, an output format and a prompt structure for a model, and "
            "estimate the cost of a text before and after compression."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model ID"},
                "text": {"type": "string", "description": "Typical text to compress"},
                "use_case": {
                    "type": "string",
                    "description": "Purpose of the text",
                    "enum": [
                        "quick_summary",
                        "topic_overview",
                        "entity_extraction",
                        "question_answering",
                        "detailed_analysis",
                        "exact_quotes",
                        "code_review",
                        "fact_verification",
                    ],
                },
                "num_nodes": {
                    "type": "integer",
                    "description": "Expected number of nodes that the model reads",
                },
                "token_budget": {
                    "type": "integer",
                    "description": "Optional maximum number of tokens",
                },
                "query_complexity": {
                    "type": "string",
                    "description": "Complexity of the question about the text",
                    "enum": ["simple", "medium", "complex"],
                    "default": "medium",
                },
            },
            "required": ["model", "text", "use_case", "num_nodes"],
        },
    ),
    Tool(
        name="assess_cache_compatibility",
        description=(
            "Check whether a provider and client (harness) report enough usage data to confirm "
            "prompt cache hits."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model ID"},
                "harness": {
                    "type": "string",
                    "enum": [
                        "anthropic_api",
                        "claude_code",
                        "openai_api",
                        "codex_cli",
                        "gemini_api",
                        "gemini_cli",
                    ],
                    "description": "API or command-line client that sends the request",
                },
                "raw_usage_available": {
                    "type": "boolean",
                    "description": "Whether the usage data of the provider response is available",
                    "default": False,
                },
                "cli_stats_available": {
                    "type": "boolean",
                    "description": "Whether cache statistics of the command-line client are available",
                    "default": False,
                },
            },
            "required": ["model", "harness"],
        },
    ),
    Tool(
        name="capture_cache_telemetry",
        description=(
            "Read the prompt cache usage from a provider response, and warn when an expected cache "
            "hit is missing."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model ID"},
                "api_response": {
                    "type": "object",
                    "description": "Response of the provider, including its usage data",
                },
                "file_id": {
                    "type": "string",
                    "description": "Optional ID of the related document",
                },
                "prompt_id": {
                    "type": "string",
                    "description": "Optional prompt_id from render_prompt_template",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session ID, to add up the cache usage of several requests",
                },
                "actual_rendered_prefix": {
                    "type": "string",
                    "description": "Optional prompt prefix exactly as it was sent to the provider, to explain a cache miss",
                },
                "expected_cache_hit": {
                    "type": "boolean",
                    "description": "Whether a cache hit is expected. Without a hit, the result contains a warning",
                    "default": False,
                },
            },
            "required": ["model", "api_response"],
        },
    ),
    Tool(
        name="diagnose_cache_miss",
        description=(
            "Explain a missing prompt cache hit by comparing the recorded prompt prefix with the "
            "prefix that was sent to the provider."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "prompt_id": {
                    "type": "string",
                    "description": "The prompt_id from render_prompt_template",
                },
                "model": {"type": "string", "description": "Model ID"},
                "actual_rendered_prefix": {
                    "type": "string",
                    "description": "Prompt prefix exactly as it was sent to the provider",
                },
                "api_response": {
                    "type": "object",
                    "description": "Response of the provider, including its usage data",
                },
            },
            "required": ["prompt_id", "model", "actual_rendered_prefix", "api_response"],
        },
    ),
]


EXPERIMENT_TOOLS: list = [
    Tool(
        name="create_dataset",
        description=(
            "Create a dataset for experiments from cases in the request or from a JSON file."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Name of the dataset"},
                "description": {"type": "string", "description": "Description of the dataset"},
                "cases": {
                    "type": "array",
                    "description": "Optional test cases",
                    "items": {
                        "type": "object",
                        "properties": {
                            "case_id": {"type": "string"},
                            "name": {"type": "string"},
                            "text": {"type": "string"},
                            "min_compression_ratio": {"type": "number"},
                            "min_token_savings_pct": {"type": "number"},
                            "query": {"type": "string"},
                        },
                        "required": [
                            "case_id",
                            "name",
                            "text",
                            "min_compression_ratio",
                            "min_token_savings_pct",
                        ],
                    },
                },
                "source_path": {
                    "type": "string",
                    "description": "Optional path of a JSON file with test cases",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata",
                },
            },
            "required": ["name", "description"],
        },
    ),
    Tool(
        name="list_datasets",
        description="List the datasets that experiments can use.",
        inputSchema={"type": "object", "properties": {**SCOPE_PROPERTIES}},
    ),
    Tool(
        name="run_experiment",
        description=(
            "Compress the cases of a dataset, and store the results with the verification and "
            "reward scores."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "dataset_name": {"type": "string", "description": "Name of the dataset"},
                "mode": {
                    "type": "string",
                    "enum": ["baseline", "query_guided", "evidence_aware"],
                    "description": "How the skeleton is selected",
                    "default": "baseline",
                },
                "case_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional IDs of the cases to run (default: all)",
                },
                "similarity_threshold": {
                    "type": "number",
                    "description": "Optional similarity threshold (default: 0.75)",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.75,
                },
                "skeleton_ratio": {
                    "type": "number",
                    "description": "Optional skeleton ratio (default: 0.2)",
                    "exclusiveMinimum": 0,
                    "maximum": 1,
                    "default": 0.2,
                },
                "baseline_run_id": {
                    "type": "string",
                    "description": "Optional ID of a run to compare with later",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata",
                },
            },
            "required": ["dataset_name"],
        },
    ),
    Tool(
        name="get_experiment_run",
        description="Return a stored experiment run with the results of each case.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "run_id": {"type": "string", "description": "ID of the run"},
            },
            "required": ["run_id"],
        },
    ),
    Tool(
        name="compare_experiment_runs",
        description=(
            "Compare two experiment runs: passed cases, compression, verification and reward "
            "scores."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "run_id_a": {"type": "string", "description": "ID of the first run"},
                "run_id_b": {
                    "type": "string",
                    "description": "ID of the run to compare with the first",
                },
            },
            "required": ["run_id_a", "run_id_b"],
        },
    ),
]
