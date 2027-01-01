"""Schemas of the tools for graph export and multimodal documents."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

VISUALIZATION_TOOLS: list = [
    Tool(
        name="export_graph_json",
        description=(
            "Return the graph of a document as JSON with its nodes, edges, importance scores and "
            "statistics."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID to export",
                },
                "max_nodes": {
                    "type": "integer",
                    "description": "Maximum number of nodes (default: 50)",
                    "minimum": 1,
                },
                "min_importance": {
                    "type": "number",
                    "description": "Minimum importance score of a node (default: 0.0)",
                    "minimum": 0.0,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="visualize_graph_html",
        description=(
            "Write an interactive HTML page that shows the graph of a document. Colors show the "
            "importance of the nodes, and you can move the nodes and zoom. Requires the pyvis "
            "package."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID to visualize",
                },
                "output_path": {
                    "type": "string",
                    "description": (
                        "New .html file name, relative to the server's export directory "
                        "(e.g., 'graph.html'). Existing files are never overwritten."
                    ),
                },
                "max_nodes": {
                    "type": "integer",
                    "description": "Maximum number of nodes (default: 50)",
                    "minimum": 1,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id", "output_path"],
        },
    ),
    Tool(
        name="export_graph_graphml",
        description=(
            "Write the graph of a document to a GraphML file, which tools such as Gephi, "
            "Cytoscape, igraph and NetworkX can read."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID to export",
                },
                "output_path": {
                    "type": "string",
                    "description": (
                        "New .graphml file name, relative to the server's export directory "
                        "(e.g., 'graph.graphml'). Existing files are never overwritten."
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id", "output_path"],
        },
    ),
    Tool(
        name="explain_compression_decision",
        description=(
            "Explain why the skeleton shows or hides a node. Returns its importance rank, "
            "connections, entities and related nodes."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "node_id": {
                    "type": "string",
                    "description": "Node ID to explain (e.g., 'quantum_paper_n3')",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id", "node_id"],
        },
    ),
]


MULTIMODAL_TOOLS: list = [
    Tool(
        name="ingest_multimodal",
        description=(
            "Ingest text, code, images, audio transcripts and documents with images as one "
            "multimodal document."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "ID of the multimodal document",
                },
                "text_content": {"type": "string", "description": "Text"},
                "code_content": {"type": "string", "description": "Source code"},
                "code_language": {
                    "type": "string",
                    "description": "Programming language of the code",
                },
                "image_paths": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Paths of local images inside an allowed directory",
                },
                "image_captions": {
                    "type": "object",
                    "description": "Caption for each path in image_paths",
                },
                "image_ocr_text": {
                    "type": "object",
                    "description": "Text recognized in each image, by path",
                },
                "audio_items": {
                    "type": "array",
                    "description": "Audio recordings with their transcripts",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "path": {"type": "string"},
                            "transcript": {"type": "string"},
                        },
                        "required": ["transcript"],
                    },
                },
                "document_items": {
                    "type": "array",
                    "description": "Documents that contain text and images",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "text": {"type": "string"},
                            "image_paths": {"type": "array", "items": {"type": "string"}},
                            "image_captions": {"type": "object"},
                            "image_ocr_text": {"type": "object"},
                        },
                    },
                },
                "video_items": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "Not supported. Requests with videos are rejected.",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["doc_id"],
        },
    ),
    Tool(
        name="search_multimodal",
        description="Search a multimodal document with a text, code or image query.",
        inputSchema={
            "type": "object",
            "properties": {
                "doc_id": {
                    "type": "string",
                    "description": "ID of the multimodal document",
                },
                "query": {"type": "string", "description": "Text or code query"},
                "query_type": {
                    "type": "string",
                    "enum": ["text", "code", "image"],
                    "description": "Type of the query",
                    "default": "text",
                },
                "image_query_path": {
                    "type": "string",
                    "description": "Required when query_type=image",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of results",
                    "default": 5,
                },
                "filter_modality": {
                    "type": "string",
                    "enum": ["text", "code", "image"],
                    "description": "Return only results of this type",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["doc_id"],
        },
    ),
]
