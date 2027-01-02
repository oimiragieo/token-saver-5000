"""Schemas of the tools that ingest, read, search and delete documents."""

from mcp.types import Tool

from ._constants import SCOPE_PROPERTIES

COMPRESSION_CORE_TOOLS: list = [
    Tool(
        name="ingest_context",
        description=(
            "Ingest a document and return its skeleton: summaries of the most important sections "
            "and a list of the other sections, which modulate_region can expand. Pass the content "
            "as 'text', or pass 'file_url' to fetch it over HTTPS. Pass file_path as well to track "
            "changes of the source file and keep a version history."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "text": {
                    "type": "string",
                    "description": "Text of the document (not together with file_url)",
                },
                "file_url": {
                    "type": "string",
                    "description": (
                        "HTTPS URL of the document (not together with text). Redirects are not "
                        "followed. The maximum size is 10 MB. Accepted content types are text/* "
                        "and JSON, XML or YAML."
                    ),
                },
                "file_id": {
                    "type": "string",
                    "description": "Unique ID for the document, for example 'paper_1'",
                },
                "file_path": {
                    "type": "string",
                    "description": "Optional path of the source file, to track its changes and keep a version history",
                },
                "metadata": {
                    "type": "object",
                    "description": "Optional metadata of the document",
                    "properties": {
                        "author": {"type": "string"},
                        "date": {"type": "string"},
                        "source": {"type": "string"},
                        "tags": {
                            "type": "array",
                            "items": {"type": "string"},
                        },
                    },
                },
                "skeleton_ratio": {
                    "type": ["number", "string"],
                    "description": (
                        "Optional fraction of the nodes that the skeleton of this document shows "
                        "with a summary, from 0.0 (exclusive) to 1.0, or 'auto' to choose it by "
                        "the size of the document. 'auto' shows 80% of the nodes below 8K tokens "
                        "and 10% above 100K tokens. The value also applies to later calls of "
                        "read_skeleton."
                    ),
                },
                "chunking_strategy": {
                    "type": "string",
                    "enum": ["auto", "fixed", "semantic"],
                    "description": (
                        "How to split the document: 'fixed' at paragraphs and sentences, 'semantic' "
                        "where the topic changes according to embeddings, or 'auto' to use 'fixed' "
                        "for structured Markdown and 'semantic' for other text. Default: auto"
                    ),
                    "default": "auto",
                },
                "query": {
                    "type": "string",
                    "description": (
                        "Optional query. The response then also contains query_skeleton, a skeleton "
                        "for this query. Documents with fewer than 3 nodes do not get one."
                    ),
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="read_skeleton",
        description=(
            "Return the skeleton of an ingested document: summaries of the most important sections "
            "(anchors) and a list of the other sections. Read it first, then expand sections with "
            "modulate_region. The response names the mode that was used in "
            "'selection_mode_resolved'."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "selection_mode": {
                    "type": "string",
                    "enum": ["auto", "baseline", "query_guided", "evidence_aware"],
                    "description": (
                        "How to select the anchors (default: auto). 'baseline' uses the importance "
                        "of the sections, 'query_guided' also uses the query, and 'evidence_aware' "
                        "also checks whether the document answers it. 'auto' uses 'evidence_aware' "
                        "for reports with at least 3 H2 headings, 3 numbered findings and a word "
                        "such as 'verdict', 'query_guided' for other documents if you pass a query, "
                        "and otherwise 'baseline'."
                    ),
                    "default": "auto",
                },
                "query": {
                    "type": "string",
                    "description": "Query for the modes query_guided and evidence_aware, which require one",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Number of sections to use as evidence in the mode evidence_aware",
                    "default": 5,
                },
                "min_similarity": {
                    "type": "number",
                    "description": "Similarity from which evidence is sufficient in the mode evidence_aware (default: suited to the embedding model)",
                },
                "anchored_keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Keywords whose sections the skeleton must show",
                },
                "as_of": {
                    "type": "string",
                    "description": "Leave out facts that were invalid at this time, as ISO 8601 text or Unix timestamp (default: now)",
                },
                "include_invalidated": {
                    "type": "boolean",
                    "description": "Include invalidated facts in the skeleton",
                    "default": False,
                },
                "cache_stable_prefix": {
                    "type": "boolean",
                    "description": "Also return a skeleton that does not depend on the query, for a cached prompt prefix",
                    "default": False,
                },
                "node_map": {
                    "type": "boolean",
                    "description": "Also return the sections as an object with one short description per ID",
                    "default": False,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id"],
        },
    ),
    Tool(
        name="modulate_region",
        description=(
            "Return sections of an ingested document at the chosen level of detail. Use it after "
            "read_skeleton. ABSTRACT returns a short summary. OUTLINE adds the position and key "
            "terms. STRUCTURE returns a summary with entities, token count and importance. "
            "DETAILED adds the first sentences. RAW returns the original text. Lower levels use "
            "fewer tokens."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "node_ids": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "IDs of the nodes to return, as shown in the skeleton",
                },
                "node_id": {
                    "type": "string",
                    "description": "ID of one node, instead of node_ids",
                },
                "fidelity_level": {
                    "type": "string",
                    "enum": [
                        "ABSTRACT",
                        "OUTLINE",
                        "STRUCTURE",
                        "DETAILED",
                        "RAW",
                    ],
                    "description": "Level of detail (default: the level of the compression profile of the session, otherwise RAW, the original text)",
                },
                **SCOPE_PROPERTIES,
            },
            "anyOf": [
                {"required": ["node_ids"]},
                {"required": ["node_id"]},
            ],
        },
    ),
    Tool(
        name="search_semantic",
        description=(
            "Search the ingested documents by meaning. Finds sections that are similar to the "
            "query, even if they use other words, and returns their node IDs, best first. Set "
            "evidence_aware to check whether the results are sufficient to answer the query."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Question or search text",
                },
                "file_id": {
                    "type": "string",
                    "description": "Optional ID of the only document to search",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum number of results",
                    "default": 5,
                },
                "evidence_aware": {
                    "type": "boolean",
                    "description": "Check whether the results are sufficient, and search more widely if they are not",
                    "default": False,
                },
                "min_similarity": {
                    "type": "number",
                    "description": "Similarity that the best result must have to be sufficient (default: suited to the embedding model)",
                },
                "as_of": {
                    "type": "string",
                    "description": "Leave out facts that were invalid at this time, as ISO 8601 text or Unix timestamp (default: now)",
                },
                "include_invalidated": {
                    "type": "boolean",
                    "description": "Include invalidated facts in the results",
                    "default": False,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["query"],
        },
    ),
    Tool(
        name="get_stats",
        description=(
            "Return the token counts, compression ratio and graph size of one document, or the "
            "totals of all documents."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Optional document ID (default: the totals of all documents)",
                },
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="list_documents",
        description=(
            "List all ingested documents with their file_id, metadata, number of nodes, token "
            "counts and time of ingestion."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                **SCOPE_PROPERTIES,
            },
        },
    ),
    Tool(
        name="delete_document",
        description=(
            "Permanently delete an ingested document from memory and from storage. You cannot undo "
            "this."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "ID of the document to delete",
                },
                "confirm": {
                    "type": "boolean",
                    "description": "Must be true to delete the document",
                    "default": False,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id", "confirm"],
        },
    ),
    Tool(
        name="adapt_to_context_window",
        description=(
            "Return a skeleton that fits the free context window. "
            "The share of nodes shown as anchors is 10% to 30%. It grows with the free share of "
            "the window and the query priority, and is lowered until the skeleton fits."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "available_tokens": {
                    "type": "integer",
                    "description": "Number of free tokens in the context window",
                },
                "max_tokens": {
                    "type": "integer",
                    "description": "Size of the context window in tokens (default: 100000)",
                    "default": 100000,
                },
                "query_priority": {
                    "type": "number",
                    "description": "Importance of the query from 0 to 1 (default: 0.5)",
                    "default": 0.5,
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id", "available_tokens"],
        },
    ),
    Tool(
        name="multilevel_encode",
        description=(
            "Return summaries of the sections of a document by importance. The most important 15% "
            "are always included. The others are added until available_tokens is reached."
        ),
        inputSchema={
            "type": "object",
            "properties": {
                "file_id": {
                    "type": "string",
                    "description": "Document ID",
                },
                "available_tokens": {
                    "type": "integer",
                    "description": "Maximum number of tokens in the result",
                },
                **SCOPE_PROPERTIES,
            },
            "required": ["file_id", "available_tokens"],
        },
    ),
]
