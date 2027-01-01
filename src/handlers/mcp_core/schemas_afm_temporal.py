"""Schemas of the dialogue memory (AFM) and fact history tools."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

AFM_TOOLS: list = [
    Tool(
        name="afm_add_message",
        description=(
            "Add a message to the dialogue history of Adaptive Focus Memory (AFM). The message is "
            "classified as CRITICAL (for example an allergy), RELEVANT or TRIVIAL. Call "
            "afm_build_context to get a context from the history."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "role": {
                    "type": "string",
                    "enum": ["user", "assistant", "system"],
                    "description": "Role of the author: user, assistant or system",
                },
                "content": {
                    "type": "string",
                    "description": "Text of the message",
                },
                "tool_key": {
                    "type": "string",
                    "description": "Optional key that controls whether the message is visible in the context",
                },
                "workspace_id": {
                    "type": "string",
                    "description": "Optional workspace that tool_key belongs to",
                },
                "session_id": {
                    "type": "string",
                    "description": "Optional session that tool_key belongs to",
                },
            },
            "required": ["role", "content"],
        },
    ),
    Tool(
        name="afm_build_context",
        description=(
            "Build a context for a query from the dialogue history within a token budget. The "
            "similarity to the query, the age and the importance of a message decide whether it "
            "is included in full, as a summary or as a placeholder. CRITICAL messages have "
            "priority. The messages stay in chronological order."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "current_query": {
                    "type": "string",
                    "description": "Query that the context is for",
                },
                "budget_tokens": {
                    "type": "integer",
                    "description": "Maximum number of tokens in the context",
                },
                "system_preamble": {
                    "type": "string",
                    "description": "Optional system message at the start of the context",
                },
            },
            "required": ["current_query", "budget_tokens"],
        },
    ),
    Tool(
        name="afm_get_stats",
        description=(
            "Return the number of messages in the dialogue history, the current turn and the "
            "number of critical, relevant and trivial messages."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="afm_clear_history",
        description=(
            "Delete all messages from the dialogue history and reset the turn counter. Use it "
            "before a new conversation."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
        },
    ),
    Tool(
        name="afm_export_history",
        description=(
            "Save the dialogue history and the turn counter on the server under a session ID. "
            "Restore them with afm_import_history."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Session ID to save under (default: 'default')",
                    "default": "default",
                },
            },
        },
    ),
    Tool(
        name="afm_import_history",
        description=(
            "Restore a dialogue history that afm_export_history saved. It replaces the current "
            "history."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "Session ID to load (default: 'default')",
                    "default": "default",
                },
            },
        },
    ),
]


TEMPORAL_TOOLS: list = [
    Tool(
        name="get_context_block",
        description=(
            "Return the skeleton of a document together with its valid facts and recent events."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Document ID"},
                "query": {"type": "string", "description": "Optional query for the skeleton"},
                "as_of": {
                    "type": "string",
                    "description": "Optional reference time as ISO 8601 text or Unix timestamp",
                },
                "max_facts": {
                    "type": "integer",
                    "description": "Maximum number of facts",
                    "default": 5,
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of events",
                    "default": 10,
                },
                "include_invalidated": {
                    "type": "boolean",
                    "description": "Include invalidated facts and their events",
                    "default": False,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="search_timeline",
        description="Search the events of documents, such as ingests, reads, searches and invalidations.",
        inputSchema={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional text that the events contain"},
                "file_id": {"type": "string", "description": "Optional document ID filter"},
                "fact_id": {"type": "string", "description": "Optional exact fact ID filter"},
                "event_types": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional list of event types to return",
                },
                "since": {"type": "string", "description": "Optional start time"},
                "until": {"type": "string", "description": "Optional end time"},
                "limit": {
                    "type": "integer",
                    "description": "Maximum number of events",
                    "default": 25,
                },
                "include_invalidated": {
                    "type": "boolean",
                    "description": "Include events of invalidated and replaced facts",
                    "default": True,
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="list_fact_history",
        description="List the versions of the facts of a document, or of one fact.",
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Optional document ID filter"},
                "fact_id": {"type": "string", "description": "Optional exact fact ID filter"},
                "as_of": {
                    "type": "string",
                    "description": "Optional time at which the versions were valid",
                },
                "include_invalidated": {
                    "type": "boolean",
                    "description": "Include invalidated versions",
                    "default": True,
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="invalidate_fact",
        description="Mark a fact as invalid. Skeletons and searches then exclude it by default.",
        inputSchema={
            "type": "object",
            "properties": {
                "fact_id": {"type": "string", "description": "Exact fact ID"},
                "reason": {
                    "type": "string",
                    "description": "Reason why the fact is invalid",
                },
                "timestamp": {
                    "type": "string",
                    "description": "Optional time of the invalidation as ISO 8601 text or Unix timestamp",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["fact_id", "reason"],
        },
    ),
]
