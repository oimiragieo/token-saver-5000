"""Schemas of the tools for models, prompt caches, datasets and experiments."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

MODEL_TOOLS: list = [
    Tool(
        name="get_provider_profile",
        description="Get the prices, prompt cache fields, and prompt advice for a model.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model identifier"},
            },
            "required": ["model"],
        },
    ),
    Tool(
        name="estimate_model_cost",
        description="Estimate token cost savings for a model using original and compressed token counts.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model identifier"},
                "original_tokens": {"type": "integer", "description": "Original token count"},
                "compressed_tokens": {
                    "type": "integer",
                    "description": "Compressed token count",
                },
            },
            "required": ["model", "original_tokens", "compressed_tokens"],
        },
    ),
    Tool(
        name="optimize_for_model",
        description="Recommend a level of detail and a prompt layout for a model, and estimate the cost.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model identifier"},
                "text": {"type": "string", "description": "Representative source text"},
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
                    "description": "Expected retrieval node count",
                },
                "token_budget": {
                    "type": "integer",
                    "description": "Optional explicit token budget",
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
        description="Check whether a model and client (harness) show enough usage data to confirm prompt cache hits.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model identifier"},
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
        description="Read the prompt cache usage from a model API response, and warn when an expected cache hit is missing.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "model": {"type": "string", "description": "Model identifier"},
                "api_response": {
                    "type": "object",
                    "description": "Response of the provider, including its usage data",
                },
                "file_id": {
                    "type": "string",
                    "description": "Optional document or prompt identifier of this request",
                },
                "prompt_id": {
                    "type": "string",
                    "description": "Optional prompt identifier returned by render_prompt_template",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session identifier, to add up the cache usage of several requests",
                },
                "actual_rendered_prefix": {
                    "type": "string",
                    "description": "Optional exact prompt prefix that was sent to the provider, to explain a cache miss",
                },
                "expected_cache_hit": {
                    "type": "boolean",
                    "description": "Whether this request was expected to reuse a cached prompt prefix",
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
                    "description": "Prompt identifier returned by render_prompt_template",
                },
                "model": {"type": "string", "description": "Model identifier"},
                "actual_rendered_prefix": {
                    "type": "string",
                    "description": "Exact prompt prefix that was sent to the provider",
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
            "Create a named benchmark dataset from cases in the request or from a JSON file."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "name": {"type": "string", "description": "Dataset name"},
                "description": {"type": "string", "description": "Dataset description"},
                "cases": {
                    "type": "array",
                    "description": "Optional benchmark cases",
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
                    "description": "Optional path of a JSON file with benchmark cases",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional structured dataset metadata",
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
            "Run a benchmark on a dataset, and store the results with the verification and "
            "reward scores."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "dataset_name": {"type": "string", "description": "Dataset name"},
                "mode": {
                    "type": "string",
                    "enum": ["baseline", "query_guided", "evidence_aware"],
                    "description": "How the skeleton is selected",
                    "default": "baseline",
                },
                "case_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional subset of case IDs to run",
                },
                "similarity_threshold": {
                    "type": "number",
                    "description": "Optional similarity threshold override",
                    "default": 0.75,
                },
                "skeleton_ratio": {
                    "type": "number",
                    "description": "Optional skeleton ratio override",
                    "default": 0.2,
                },
                "baseline_run_id": {
                    "type": "string",
                    "description": "Optional baseline run identifier",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional structured run metadata",
                },
            },
            "required": ["dataset_name"],
        },
    ),
    Tool(
        name="get_experiment_run",
        description="Get a stored experiment run with the results of each case.",
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "run_id": {"type": "string", "description": "Experiment run identifier"},
            },
            "required": ["run_id"],
        },
    ),
    Tool(
        name="compare_experiment_runs",
        description=(
            "Compare two experiment runs: passed cases, compression, verification, and reward "
            "scores."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
                "run_id_a": {"type": "string", "description": "Identifier of the first run"},
                "run_id_b": {
                    "type": "string",
                    "description": "Identifier of the run to compare with the first",
                },
            },
            "required": ["run_id_a", "run_id_b"],
        },
    ),
]
