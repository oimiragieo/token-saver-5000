"""Schemas of the tools that estimate tokens, choose settings and report savings."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES
from .schemas_cost import COST_TOOLS

TOKEN_OPTIMIZATION_TOOLS: list = [
    Tool(
        name="estimate_tokens",
        description=(
            "Estimate the number of tokens in a text with several methods: tiktoken, characters "
            "divided by 4, and characters divided by 2 for JSON. Also returns the number of bytes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to count",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="configure_for_client",
        description=(
            "Store the model that the session uses. Returns the size of its context window and a "
            "recommended skeleton ratio for it. The savings report uses the price of this model."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "model_id": {
                    "type": "string",
                    "description": "Model ID, for example claude-sonnet-5, gpt-5.4 or gemini-3.5-flash",
                },
                "context_window_tokens": {
                    "type": "integer",
                    "description": (
                        "Size of the context window in tokens (default: looked up by model)"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="set_compression_profile",
        description=(
            "Set the compression profile of the session: minimal, summary, balanced, detailed or "
            "full. A profile sets the skeleton ratio of documents that the session ingests "
            "afterwards and the default fidelity of modulate_region. Parameters of a call take "
            "priority. Without a profile, the ratio depends on the length of the document."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "profile_name": {
                    "type": "string",
                    "enum": ["minimal", "summary", "balanced", "detailed", "full"],
                    "description": (
                        "Profile, from minimal (shortest output) to full (almost the original)"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["profile_name"],
        },
    ),
    Tool(
        name="get_compression_profile",
        description=(
            "Return the compression profile of the session with its skeleton_ratio and fidelity, "
            "or null when no profile is set."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="compress_meta_tokens",
        description=(
            "Replace repeated phrases in a text with symbols (§1, §2, …) and add a dictionary that "
            "explains them. The original text can be restored exactly. Use it for text that "
            "repeats the same phrases often. Returns compressed_text, the dictionary and the "
            "number of saved tokens."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to compress",
                },
                "min_length": {
                    "type": "integer",
                    "description": "Minimum number of words in a phrase (default: 2)",
                    "default": 2,
                    "minimum": 2,
                },
                "min_frequency": {
                    "type": "integer",
                    "description": "Minimum number of times that a phrase occurs (default: 2)",
                    "default": 2,
                    "minimum": 2,
                },
                "max_entries": {
                    "type": "integer",
                    "description": "Maximum number of dictionary entries (default: 50)",
                    "default": 50,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="recommend_compression",
        description=(
            "Recommend a compression profile for a text before you ingest it. Predicts the quality "
            "of each profile from the names and sentences that it keeps, and returns the one with "
            "the shortest output that meets quality_floor."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text to evaluate",
                },
                "quality_floor": {
                    "type": "number",
                    "description": "Minimum acceptable quality (0.0–1.0, default: 0.7)",
                    "default": 0.7,
                    "minimum": 0.0,
                    "maximum": 1.0,
                },
                "query": {
                    "type": "string",
                    "description": "Query whose answer the compressed text should keep",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="recover_session",
        description=(
            "Return the ingested files, settings and tool calls of a session. Use it to continue "
            "after the conversation was compacted."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "session_id": {"type": "string", "description": "ID of the session"},
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="filter_cli_output",
        description=(
            "Shorten the output of a command. Detects the type of the command, such as git, "
            "pytest, npm or a linter, and keeps the results and errors. Removes ANSI codes and "
            "progress bars."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Output of the command"},
                "command_hint": {
                    "type": "string",
                    "description": (
                        "Type of the output, if known: git_diff, git_status, test_output, "
                        "install_output, lint_output, json_output, ansi_output, progress_output, "
                        "tree_output, log_output"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="get_savings_report",
        description=(
            "Return the token savings of this session, the estimated cost savings, the compression "
            "ratios and the values for each tool. Costs are estimates from the list price of input "
            "tokens. A monthly projection is included after 24 hours of data."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "model": {
                    "type": "string",
                    "description": "Model whose price is used (default: the model of the session)",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="get_savings_inline",
        description=(
            "Return the token savings of this session in one line. Example: 'Saved 3,400 tokens "
            "($0.01) across 12 operations'"
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="advise_cache_strategy",
        description=(
            "Explain how to use prompt caching with a model. Returns the type of caching, the "
            "minimum prefix size, the discount and tips for the provider."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "model_id": {
                    "type": "string",
                    "description": (
                        "Model ID, for example claude-sonnet-5, gpt-5.4 or gemini-3.5-flash"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["model_id"],
        },
    ),
    Tool(
        name="generate_structural_summary",
        description=(
            "Return an outline of a source file with its imports, classes and function signatures. "
            "Function bodies are replaced with `...`. Python files are parsed, and other languages "
            "are read with regular expressions."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Source code",
                },
                "file_path": {
                    "type": "string",
                    "description": (
                        "Path of the file. Its extension selects the language, and the outline "
                        "shows it."
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="detect_dead_code",
        description=(
            "List the Python files in a directory that no other file imports, and the number of "
            "tokens in them. Entry points such as main.py, server.py and __init__.py and test "
            "files always count as used. Imports are found with regular expressions, so check a "
            "file before you delete it."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory to scan, including its subdirectories",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["directory"],
        },
    ),
    Tool(
        name="get_original_output",
        description=(
            "Return the text of a command output that filter_cli_output shortened. A long text "
            "is returned in parts: call the tool again with next_offset until it is null. "
            "The server saves the original when filtering removes at least 80% of the text. "
            "Use this when the shortened output lacks a detail that you need."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "entry_id": {
                    "type": "string",
                    "description": "The entry_id returned by filter_cli_output or list_tee_entries",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Character to start from. Pass next_offset of the previous "
                    "result to read the next part (default: 0)",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["entry_id"],
        },
    ),
    Tool(
        name="list_tee_entries",
        description=(
            "List the saved originals of shortened outputs, without their text. Use "
            "get_original_output to read one of them."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of entries (default: 20)",
                },
                "source": {
                    "type": "string",
                    "description": "Show only entries from this source, for example cli_optimizer",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="tee_store_stats",
        description=(
            "Return the number and total size of the saved originals, and the settings of the "
            "store."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
            },
        },
    ),
    *COST_TOOLS,
    Tool(
        name="manage_context",
        description=(
            "Hide long tool outputs behind short [CTX_HIDDEN ...] handles, or restore them. A "
            "SHA-256 checksum verifies each restored original. Restored tokens are subtracted in "
            "the savings report."
        ),
        inputSchema={
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "enable": {
                    "type": "array",
                    "maxItems": 100,
                    "items": {"type": "string", "minLength": 1, "maxLength": 256},
                    "description": "Keys of the outputs to restore",
                },
                "disable": {
                    "type": "array",
                    "maxItems": 100,
                    "items": {"type": "string", "minLength": 1, "maxLength": 256},
                    "description": "Keys of the outputs to hide",
                },
                "offset": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Character to start from, if enable has one key. Pass the "
                    "value from next_offsets to read the next part (default: 0)",
                },
                "workspace_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "Optional workspace scope for multi-tenant isolation",
                },
                "user_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "Optional user scope for multi-tenant isolation",
                },
                "agent_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "Optional agent scope for multi-tenant isolation",
                },
                "session_id": {
                    "type": "string",
                    "minLength": 1,
                    "maxLength": 256,
                    "description": "Optional session scope for multi-tenant isolation",
                },
            },
        },
    ),
]
