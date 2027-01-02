"""Schemas of the tools for batches, directories, code and context budgets."""

from mcp.types import Tool

from ...path_patterns import DEFAULT_EXCLUDES
from ._constants import SCOPE_PROPERTIES

COMPRESSION_BATCH_TOOLS: list = [
    Tool(
        name="batch_ingest_documents",
        description=(
            "Ingest several documents at the same time. If a document fails, the others are still "
            "ingested. Returns the result and the processing time of each document."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "documents": {
                    "type": "array",
                    "description": "Documents to ingest",
                    "items": {
                        "type": "object",
                        "properties": {
                            "file_id": {
                                "type": "string",
                                "description": "Unique ID for the document",
                            },
                            "text": {
                                "type": "string",
                                "description": "Text of the document",
                            },
                            "metadata": {
                                "type": "object",
                                "description": "Optional metadata",
                            },
                        },
                        "required": ["file_id", "text"],
                    },
                    "minItems": 1,
                },
                "max_concurrent": {
                    "type": "integer",
                    "description": (
                        "Number of documents to ingest at the same time (default: 4, range: 1-8)"
                    ),
                    "minimum": 1,
                    "maximum": 8,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["documents"],
        },
    ),
    Tool(
        name="ingest_directory",
        description=(
            "Ingest the files in a directory that match glob patterns, in parallel. "
            "The directory must be inside an allowed directory. "
            "By default, this includes *.py, *.js and *.ts files and leaves out dependencies, "
            "virtual environments, caches and the .git directory."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "directory": {
                    "type": "string",
                    "description": "Directory to ingest",
                },
                "patterns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Glob patterns for files to include (default: ['*.py', '*.js', '*.ts'])",
                    "default": ["*.py", "*.js", "*.ts"],
                },
                "exclude_patterns": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "Patterns for files and directories to leave out. ** matches any number "
                        "of directories. Default: " + ", ".join(DEFAULT_EXCLUDES)
                    ),
                    "default": list(DEFAULT_EXCLUDES),
                },
                "max_files": {
                    "type": "integer",
                    "description": "Maximum number of files to ingest (default: 50, range: 1-100)",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 50,
                },
                "max_concurrent": {
                    "type": "integer",
                    "description": (
                        "Number of files to ingest at the same time (default: 4, range: 1-8)"
                    ),
                    "minimum": 1,
                    "maximum": 8,
                    "default": 4,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["directory"],
        },
    ),
    Tool(
        name="recommend_fidelity",
        description=(
            "Recommend a fidelity level (ABSTRACT, OUTLINE, STRUCTURE, DETAILED or RAW) for your "
            "use case, number of nodes, token budget and query complexity. Returns the reasoning, "
            "a token estimate and alternatives. Use it before modulate_region."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "use_case": {
                    "type": "string",
                    "description": "What you want to do with the content",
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
                    "description": "Number of nodes that you plan to read",
                    "minimum": 1,
                },
                "token_budget": {
                    "type": "integer",
                    "description": "Maximum number of tokens (default: no limit)",
                    "minimum": 10,
                },
                "query_complexity": {
                    "type": "string",
                    "description": "Complexity of your query (default: medium)",
                    "enum": ["simple", "medium", "complex"],
                },
            },
            "required": ["use_case", "num_nodes"],
        },
    ),
    Tool(
        name="diff_reingest",
        description=(
            "Ingest a new version of a document and compute embeddings only for the chunks that "
            "changed. This is faster than ingesting the whole document again."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "ID of the ingested document",
                },
                "text": {
                    "type": "string",
                    "description": "Complete new text of the document",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id", "text"],
        },
    ),
    Tool(
        name="find_duplicates",
        description=(
            "Find nearly identical passages in different documents. Compares the embeddings of the "
            "chunks by cosine similarity."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "threshold": {
                    "type": "number",
                    "description": "Minimum similarity (0.0-1.0, default: 0.9)",
                    "default": 0.9,
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="get_compression_presets",
        description=(
            "List the compression presets (code-review, chat, research, aggressive, balanced) with "
            "the skeleton_ratio and fidelity of each."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="check_context_budget",
        description=(
            "Calculate how much of the context window is in use and recommend when to compress. "
            "The recommendation changes at 40%, 60% and 75%."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "current_tokens": {
                    "type": "integer",
                    "description": "Number of tokens in the context",
                },
                "context_limit": {
                    "type": "integer",
                    "description": "Size of the context window in tokens (default: 200000)",
                    "default": 200000,
                },
            },
            "required": ["current_tokens"],
        },
    ),
    Tool(
        name="prune_by_relevance",
        description=(
            "Return the IDs of the nodes of a document that are most similar to a query. The "
            "document itself does not change."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Document ID"},
                "query": {"type": "string", "description": "Query to compare the nodes with"},
                "keep_ratio": {
                    "type": "number",
                    "description": "Fraction of nodes to keep (0.0-1.0)",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.5,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["doc_id", "query"],
        },
    ),
    Tool(
        name="get_multi_level_skeleton",
        description=(
            "Return a document at three levels: headline (top 10% of the nodes), summary (top 30%) "
            "and full (all nodes)."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {"type": "string", "description": "Document ID"},
                **SCOPE_PROPERTIES,
            },
            "required": ["doc_id"],
        },
    ),
    Tool(
        name="evict_stale",
        description=(
            "List the documents that were not accessed for a given time. Nothing is deleted. Use "
            "delete_document to remove them."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "max_age_hours": {
                    "type": "number",
                    "description": "Number of hours since the last access",
                    "default": 1.0,
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="advise_context",
        description=(
            "Analyze the ingested documents and recommend models whose context window is large "
            "enough, documents to remove first and a compression strategy."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "explain": {
                    "type": "boolean",
                    "description": (
                        "Include explain_analyze_trace, which estimates the cost with prompt "
                        "caching"
                    ),
                    "default": False,
                },
                "model": {
                    "type": "string",
                    "description": (
                        "Model for the cost estimate, for example claude-sonnet-5, gpt-5.4 "
                        "or gemini-3.5-flash"
                    ),
                },
                "expected_hit_rate": {
                    "type": "number",
                    "description": "Expected share of cached input, 0.0 to 1.0 (default: 0.5)",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "default": 0.5,
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="get_compression_insights",
        description=(
            "Return statistics of earlier compressions for each content type: the ratio with the "
            "highest fidelity score, the average fidelity score and the number of compressions."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="generate_rewrite_prompt",
        description=(
            "Return a system prompt and a user prompt with which your language model can compress "
            "a text. The server does not call a model itself."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Document ID (not needed if you pass text)",
                },
                "text": {
                    "type": "string",
                    "description": "Text to compress (not needed if you pass doc_id)",
                },
                "target_ratio": {
                    "type": "number",
                    "description": "Length of the result as a fraction of the original (0.0-1.0)",
                    "minimum": 0,
                    "maximum": 1,
                    "default": 0.5,
                },
                "preserve_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keywords that the result must contain",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="compress_codebase",
        description=(
            "List the source files of a directory. With budget_tokens, also return their most "
            "important code blocks. Uses tensor-grep to read the structure of the code if it is "
            "installed, and otherwise reads the files directly."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "directory": {"type": "string", "description": "Directory with the code"},
                "query": {
                    "type": "string",
                    "description": (
                        "Words to look for. Only files that match are selected, if there are any, "
                        "and code blocks with these words are preferred."
                    ),
                },
                "max_files": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 100,
                    "default": 50,
                    "description": "Maximum number of files (default: 50, range: 1-100)",
                },
                "budget_tokens": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 200000,
                    "description": (
                        "Maximum number of tokens of the code. The most relevant code blocks that "
                        "fit are kept. A result of more than 49,000 characters, which is about "
                        "11,000 tokens of code, is replaced by a short preview."
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["directory"],
        },
    ),
    Tool(
        name="verify_code_flow_delta",
        description=(
            "Compare the control flow and data flow of Python functions before and after an edit. "
            "Reports missing branches, removed return statements, dropped calls and unreachable "
            "code."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "before_code": {
                    "type": "string",
                    "description": "Python source code before the edit",
                },
                "after_code": {
                    "type": "string",
                    "description": "Python source code after the edit",
                },
                "expected_changes": {
                    "type": ["array", "object"],
                    "description": (
                        "Functions that should change, as a list of names or as an object with "
                        "constraints for each function. The value false means that the function must "
                        "not change"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["before_code", "after_code"],
            "additionalProperties": False,
        },
    ),
    Tool(
        name="search_code",
        description=(
            "Search code for a regular expression or a literal text. Returns the files and "
            "matching lines. Requires tensor-grep. Without it, the response has the status "
            '"fallback" and no matches.'
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "pattern": {"type": "string", "description": "Regular expression or literal text"},
                "directory": {"type": "string", "description": "Directory to search"},
                **SCOPE_PROPERTIES,
            },
            "required": ["pattern"],
        },
    ),
]
