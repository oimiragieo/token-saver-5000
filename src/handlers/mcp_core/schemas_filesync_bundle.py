"""Definitions of the tools for file changes, versions and handoff bundles."""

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
                    "description": "Document ID to check sync status",
                },
                "diff_on_reread": {
                    "type": "boolean",
                    "description": (
                        "When true, track reads per session and return only a unified diff "
                        "when the file changed since the previous read"
                    ),
                    "default": False,
                },
                "force_full": {
                    "type": "boolean",
                    "description": (
                        "When true with diff_on_reread, force returning full content instead of diff"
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
                    "description": "Document ID to diff",
                },
                "context_lines": {
                    "type": "integer",
                    "description": "Lines of context around changes (default: 3)",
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
                    "description": "Document ID to refresh from disk",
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
                    "description": "Document ID to get version history for",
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
            "Create a structured, auditable handoff bundle from a compressed document, "
            "including distilled skeleton context and optional focused evidence."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {"type": "string", "description": "Visible document identifier"},
                "query": {
                    "type": "string",
                    "description": "Optional query to focus bundle distillation",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Focused search result count",
                    "default": 5,
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional handoff metadata for ownership or routing",
                },
                "bundle_id": {
                    "type": "string",
                    "description": "Optional explicit bundle identifier",
                },
                "created_at": {
                    "type": "string",
                    "description": "Optional explicit creation timestamp",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="list_handoff_bundles",
        description="List structured handoff bundles visible to the current scope.",
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Optional visible document identifier filter",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="get_handoff_bundle",
        description="Fetch one structured handoff bundle including its distilled artifacts.",
        inputSchema={
            "type": "object",
            "properties": {
                "bundle_id": {"type": "string", "description": "Handoff bundle identifier"},
                **SCOPE_PROPERTIES,
            },
            "required": ["bundle_id"],
        },
    ),
    Tool(
        name="replay_handoff_bundle",
        description="Replay a structured handoff bundle as text plus token-efficient artifact payloads.",
        inputSchema={
            "type": "object",
            "properties": {
                "bundle_id": {"type": "string", "description": "Handoff bundle identifier"},
                **SCOPE_PROPERTIES,
            },
            "required": ["bundle_id"],
        },
    ),
]
