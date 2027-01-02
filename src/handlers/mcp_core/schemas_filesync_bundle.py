"""Schemas of the tools for file changes, versions and handoff bundles."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

FILESYNC_TOOLS: list = [
    Tool(
        name="check_file_sync",
        description=(
            "Check whether the source file of a document changed after it was ingested. Needs a "
            "document that was ingested with file_path."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "diff_on_reread": {
                    "type": "boolean",
                    "description": (
                        "Also return the content of the file: in full on the first read of a "
                        "session, then only the changes if they are shorter (default: false)"
                    ),
                    "default": False,
                },
                "force_full": {
                    "type": "boolean",
                    "description": (
                        "With diff_on_reread, always return the full content (default: false)"
                    ),
                    "default": False,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="diff_cached_file",
        description=(
            "Return a unified diff between the stored text of a document and its source file on "
            "disk."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "context_lines": {
                    "type": "integer",
                    "description": "Number of unchanged lines to show around each change (default: 3)",
                    "default": 3,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="refresh_document",
        description=(
            "Ingest a document again from its source file. The previous text is kept in the "
            "version history, which holds 10 versions by default."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="get_version_history",
        description=(
            "List the stored versions of a document with time, checksum, file path and "
            "compression figures."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["doc_id"],
        },
    ),
]


BUNDLE_TOOLS: list = [
    Tool(
        name="create_handoff_bundle",
        description=(
            "Create a handoff bundle from an ingested document, so that another agent can continue "
            "the work. The bundle contains the skeleton and, with a query, the matching passages. "
            "Returns its ID, a hash and the token counts. Read it with replay_handoff_bundle."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Document ID"},
                "query": {
                    "type": "string",
                    "description": "Optional query that selects the content of the bundle",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of search results for the query (default: 5)",
                    "default": 5,
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata, such as owner or destination",
                },
                "bundle_id": {
                    "type": "string",
                    "description": "Optional bundle ID (default: a new UUID)",
                },
                "created_at": {
                    "type": "string",
                    "description": "Optional creation time (default: the current time)",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="list_handoff_bundles",
        description="List the handoff bundles of the current scope, without their artifacts.",
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Optional ID of the document that the bundles were created from",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="get_handoff_bundle",
        description="Return the structured data of a handoff bundle.",
        inputSchema={
            "type": "object",
            "properties": {
                "bundle_id": {"type": "string", "description": "Bundle ID"},
                "format": {
                    "type": "string",
                    "enum": ["json", "toon"],
                    "description": "Return the data as JSON or in the shorter TOON format",
                    "default": "json",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["bundle_id"],
        },
    ),
    Tool(
        name="replay_handoff_bundle",
        description="Return the text of a handoff bundle for the receiving agent.",
        inputSchema={
            "type": "object",
            "properties": {
                "bundle_id": {"type": "string", "description": "Bundle ID"},
                **SCOPE_PROPERTIES,
            },
            "required": ["bundle_id"],
        },
    ),
]
