"""Schemas of the connector, resource, detection, documentation and help tools."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

DOCS_TOOLS: list = [
    Tool(
        name="gc_read_doc",
        description=(
            "Return a page of the gotcontext documentation as Markdown. Pass the full URL of a "
            "result of gc_search_docs, for example 'https://gotcontext.ai/docs'. A slug also works "
            "if it names a page. If it names a section, the response contains suggested pages "
            "instead. Returns JSON with markdown, source_url and length_tokens."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "url_or_slug": {
                    "type": "string",
                    "description": (
                        "Full documentation URL from gc_search_docs (recommended), or the slug of "
                        "a page"
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["url_or_slug"],
        },
    ),
    Tool(
        name="gc_search_docs",
        description=(
            "Search the gotcontext product and API documentation. Returns JSON with the title, "
            "snippet, url and score of each result, best first."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Question or keywords",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of results",
                    "default": 5,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["query"],
        },
    ),
]


DETECTION_TOOLS: list = [
    Tool(
        name="check_blind_spots",
        description=(
            "Check whether a response missed relevant parts of a document. Compares the response "
            "with all nodes of the document and lists similar nodes that you did not retrieve. Use "
            "it after you write a response."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ai_response": {
                    "type": "string",
                    "description": "The response that you wrote",
                },
                "file_id": {
                    "type": "string",
                    "description": "Document that the response is about",
                },
                "retrieved_nodes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "IDs of the nodes that you retrieved",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["ai_response", "file_id", "retrieved_nodes"],
        },
    ),
    Tool(
        name="detect_hallucination",
        description=(
            "Check whether a response is supported by a document. Compares the response with the "
            "nodes of the document and reports a response that is not similar to any of them. Use "
            "it when you are not sure that an answer is correct."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "ai_response": {
                    "type": "string",
                    "description": "The response to check",
                },
                "file_id": {
                    "type": "string",
                    "description": "The source document",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["ai_response", "file_id"],
        },
    ),
]


RESOURCE_TOOLS: list = [
    Tool(
        name="check_resource_health",
        description=(
            "Return the storage, memory and number of documents in use compared with the limits, "
            "with warnings and recommendations. Use it before you ingest large documents or when "
            "the server is slow."
        ),
        inputSchema={
            "type": "object",
            "properties": {},
            "required": [],
        },
    ),
    Tool(
        name="check_environment",
        description=(
            "Return the loaded models, memory, disk space, cache statistics and documents whose "
            "source files changed, with recommendations."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
            },
            "required": [],
        },
    ),
    Tool(
        name="should_compress",
        description=(
            "Estimate the number of tokens in a file before you read or ingest it. Uses the size "
            "of the file and detects binary files. The recommendation is SKIP (fewer than 100 "
            "tokens), DIRECT_READ (100 to 499), COMPRESS (500 or more) or CONVERT_THEN_COMPRESS "
            "(binary files such as PDF, DOCX and images). Other fields: needs_conversion, "
            "is_text_readable, conversion_tool, reason."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_path": {
                    "type": "string",
                    "description": "Path of the file",
                },
                "content_type": {
                    "type": "string",
                    "enum": ["auto", "prose", "code"],
                    "description": "Type of the content (default: detected from the extension)",
                    "default": "auto",
                },
            },
            "required": ["file_path"],
        },
    ),
]


HELP_TOOLS: list = [
    Tool(
        name="tool_help",
        description=(
            "Return the parameters, examples and related tools of a tool. Without tool_name, lists "
            "all tools by category."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "tool_name": {
                    "type": "string",
                    "description": "Name of the tool (omit it to list all tools)",
                },
                "verbose": {
                    "type": "boolean",
                    "description": "Include all examples (default: false)",
                    "default": False,
                },
            },
            "required": [],
        },
    ),
]


CONNECTOR_TOOLS: list = [
    Tool(
        name="list_connector_types",
        description="List the connector types and what they are for.",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="create_connector_feed",
        description=(
            "Create a connector feed for exported web, GitHub, S3 or Slack data. The "
            "configuration contains the text of each item, because the server does not "
            "download anything."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Connector feed name"},
                "connector_type": {
                    "type": "string",
                    "enum": ["web", "github", "s3", "slack_export"],
                    "description": "Connector type",
                },
                "config": {
                    "type": "object",
                    "description": "Settings that depend on the connector type",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional feed metadata",
                },
            },
            "required": ["name", "connector_type", "config"],
        },
    ),
    Tool(
        name="list_connector_feeds",
        description="List the connector feeds and the state of their last synchronization.",
        inputSchema={"type": "object", "properties": {}},
    ),
    Tool(
        name="get_connector_feed",
        description="Return the definition of a connector feed.",
        inputSchema={
            "type": "object",
            "properties": {"name": {"type": "string", "description": "Connector feed name"}},
            "required": ["name"],
        },
    ),
    Tool(
        name="sync_connector_feed",
        description="Read the data of a connector feed and ingest it as documents.",
        inputSchema={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Connector feed name"},
                **SCOPE_PROPERTIES,
            },
            "required": ["name"],
        },
    ),
]
