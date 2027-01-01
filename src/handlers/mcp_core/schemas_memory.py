"""Schemas of the tools for memories."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

MEMORY_TOOLS: list = [
    Tool(
        name="add_memory",
        description=(
            "Store a memory, such as a preference, a decision or a known problem, for a user, "
            "agent, workspace or session."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text of the memory"},
                "category": {
                    "type": "string",
                    "description": "Optional category (default: detected from the text)",
                },
                "source": {
                    "type": "string",
                    "description": "Optional source, such as manual, hook or import (default: manual)",
                },
                "file_id": {
                    "type": "string",
                    "description": "Optional ID of the source document",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="search_memory",
        description=(
            "Return the memories of a scope that are most similar to the query. The score depends "
            "on shared words and shared characters, not on the meaning."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of results (default: 5)",
                    "default": 5,
                },
                "category": {
                    "type": "string",
                    "description": "Optional category filter",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="list_memories",
        description=(
            "List the memories of a scope, newest first. Without scope fields, only memories "
            "without a scope are listed."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "Optional category filter",
                },
                "limit": {
                    "type": "integer",
                    "description": "Optional maximum number of memories",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="delete_memory",
        description="Delete one memory. The scope fields must match the scope of the memory.",
        inputSchema={
            "type": "object",
            "properties": {
                "memory_id": {"type": "string", "description": "Memory ID"},
                **SCOPE_PROPERTIES,
            },
            "required": ["memory_id"],
        },
    ),
    Tool(
        name="summarize_user_memory",
        description=(
            "Summarize the memories of a user: preferences, frequent topics and the number of "
            "memories in each category."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "User ID"},
                "workspace_id": SCOPE_PROPERTIES["workspace_id"],
                "agent_id": SCOPE_PROPERTIES["agent_id"],
                "session_id": SCOPE_PROPERTIES["session_id"],
            },
            "required": ["user_id"],
        },
    ),
    Tool(
        name="get_user_profile",
        description=(
            "Return the same summary as summarize_user_memory, together with the five newest "
            "memories of the user."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "user_id": {"type": "string", "description": "User ID"},
                "workspace_id": SCOPE_PROPERTIES["workspace_id"],
                "agent_id": SCOPE_PROPERTIES["agent_id"],
                "session_id": SCOPE_PROPERTIES["session_id"],
            },
            "required": ["user_id"],
        },
    ),
    Tool(
        name="ingest_transcript",
        description=(
            "Extract sentences about decisions, lessons, patterns, problems and preferences from a "
            "conversation transcript and store each one as a memory."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text of the transcript",
                },
                "mode": {
                    "type": "string",
                    "enum": ["all", "decisions", "patterns"],
                    "description": (
                        "Which sentences are stored: all, decisions (decisions and actions) or "
                        "patterns (patterns, known problems and preferences). Default: all"
                    ),
                },
                "source": {
                    "type": "string",
                    "description": "Source of the stored memories (default: transcript)",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["text"],
        },
    ),
    Tool(
        name="compile_knowledge",
        description=(
            "Group the memories of a scope by category into Markdown articles with links and an "
            "index. Memories with the same text are included once."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "write_files": {
                    "type": "boolean",
                    "description": "Write the articles and the index to files (default: false)",
                },
                "output_dir": {
                    "type": "string",
                    "description": (
                        "Directory for the files when write_files is true (default: a directory in "
                        "the data directory of the server)"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="get_knowledge_index",
        description=(
            "Return the index that compile_knowledge creates, as Markdown: one line for each "
            "category with its number of memories."
        ),
        inputSchema={
            "type": "object",
            "properties": {**SCOPE_PROPERTIES},
        },
    ),
    Tool(
        name="lint_knowledge",
        description=(
            "Check the memories of a scope for old entries, near-duplicates and possible "
            "contradictions. The memories are not changed."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "stale_days": {
                    "type": "integer",
                    "description": "Report memories that are older than this number of days (default: 30)",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="search_memory_index",
        description=(
            "Return the index of the memories and every article that contains a word of the query. "
            "An article holds all memories of one category."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query"},
                **SCOPE_PROPERTIES,
            },
            "required": ["query"],
        },
    ),
]
