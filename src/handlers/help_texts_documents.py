"""Help texts of the tools for documents, context budgets, dialogue and system state."""

from typing import Any, Dict

from .compression_handlers import (
    get_ingest_context_output_fields,
    get_read_skeleton_output_fields,
    get_recommend_fidelity_output_fields,
    get_search_semantic_output_fields,
)
from .resource_handlers import get_check_environment_output_fields

HELP_TEXTS: Dict[str, Dict[str, Any]] = {
    "ingest_context": {
        "category": "Document Compression",
        "description": "Ingest a document and return its skeleton.",
        "parameters": {
            "text": "Text of the document. Pass either text or file_url.",
            "file_url": "HTTPS URL of the document. Pass either text or file_url.",
            "file_id": "Unique ID for the document (required)",
            "file_path": "Optional path of the source file, to track its changes",
            "metadata": "Optional metadata such as author, date, source and tags",
            "chunking_strategy": "Optional: auto (default), fixed or semantic",
        },
        "output_fields": get_ingest_context_output_fields(),
        "examples": [
            {
                "description": "Ingest a text",
                "args": {"text": "Your document text...", "file_id": "doc_1"},
            },
            {
                "description": "Ingest a text and track its source file",
                "args": {
                    "text": "Code content...",
                    "file_id": "main.py",
                    "file_path": "/path/to/main.py",
                },
            },
        ],
        "tips": [
            "Use a file_id that describes the document, for example 'auth_service.py'",
            "Pass file_path to detect later changes of the source file",
            "chunking_strategy=auto uses fixed chunking for structured Markdown and semantic chunking otherwise",
            "get_stats shows the metadata of a document",
        ],
        "related_tools": ["read_skeleton", "search_semantic", "modulate_region"],
    },
    "read_skeleton": {
        "category": "Document Compression",
        "description": "Return the skeleton of an ingested document.",
        "parameters": {
            "file_id": "ID of the document (required)",
            "selection_mode": "Optional: auto, baseline, query_guided or evidence_aware (default: auto)",
            "query": "Query text. Required for the modes query_guided and evidence_aware",
            "top_k": "Optional number of evidence nodes for the mode evidence_aware (default: 5)",
            "min_similarity": "Optional similarity from which evidence is sufficient (default: depends on the embedding model, 0.6 for the standard model)",
            "as_of": "Optional time, as ISO 8601 text or Unix timestamp, at which facts must be valid",
            "include_invalidated": "Optional: include invalidated facts (default: false)",
        },
        "output_fields": get_read_skeleton_output_fields(),
        "examples": [
            {"description": "Read document skeleton", "args": {"file_id": "my_doc"}},
            {
                "description": "Skeleton for a query",
                "args": {
                    "file_id": "my_doc",
                    "selection_mode": "query_guided",
                    "query": "error handling strategy",
                },
            },
            {
                "description": "Skeleton with a check of the evidence",
                "args": {
                    "file_id": "my_doc",
                    "selection_mode": "evidence_aware",
                    "query": "authentication flow",
                    "top_k": 5,
                    "min_similarity": 0.65,
                },
            },
        ],
        "tips": [
            "The skeleton shows summaries of important nodes and lists the other nodes",
            "Pass node IDs from the skeleton to modulate_region to read their content",
            "Use selection_mode=query_guided to select nodes that match your query",
            "Use selection_mode=evidence_aware to check whether the document answers your query",
            "The response contains a warning if the source file changed",
        ],
        "related_tools": ["ingest_context", "modulate_region", "check_file_sync"],
    },
    "modulate_region": {
        "category": "Document Compression",
        "description": "Return the content of nodes at the chosen level of detail.",
        "parameters": {
            "node_ids": "IDs of the nodes to return (required, unless node_id is passed)",
            "fidelity_level": "Level of detail: ABSTRACT, OUTLINE, STRUCTURE, DETAILED or RAW (default: RAW)",
        },
        "examples": [
            {
                "description": "Read two nodes in detail",
                "args": {"node_ids": ["doc_n0", "doc_n1"], "fidelity_level": "DETAILED"},
            },
            {
                "description": "Read a short summary",
                "args": {"node_ids": ["doc_n0"], "fidelity_level": "ABSTRACT"},
            },
        ],
        "tips": [
            "Use recommend_fidelity to choose a level of detail",
            "Lower levels use fewer tokens, higher levels show more detail",
            "Use search_semantic first to find relevant nodes",
        ],
        "related_tools": ["read_skeleton", "search_semantic", "recommend_fidelity"],
    },
    "search_semantic": {
        "category": "Document Compression",
        "description": "Search the ingested documents by meaning.",
        "parameters": {
            "query": "Search query (required)",
            "file_id": "Optional ID of the only document to search",
            "top_k": "Maximum number of results (default: 5)",
            "evidence_aware": "Optional: check whether the results are sufficient, and search more widely if not (default: false)",
            "min_similarity": "Optional similarity from which evidence is sufficient (default: depends on the embedding model, 0.6 for the standard model)",
            "as_of": "Optional time, as ISO 8601 text or Unix timestamp, at which facts must be valid",
            "include_invalidated": "Optional: include invalidated facts in results (default: false)",
        },
        "output_fields": get_search_semantic_output_fields(),
        "examples": [
            {"description": "Search all documents", "args": {"query": "authentication logic"}},
            {
                "description": "Search one document",
                "args": {"query": "error handling", "file_id": "auth.py", "top_k": 10},
            },
            {
                "description": "Search and check the evidence",
                "args": {
                    "query": "token refresh race condition",
                    "file_id": "auth.py",
                    "evidence_aware": True,
                    "min_similarity": 0.65,
                },
            },
        ],
        "tips": [
            "Each result has a similarity to the query and an importance (PageRank) in the document",
            "Pass file_id to search one document",
            "Set evidence_aware=true to find out whether the results are sufficient",
            "Results are ordered by similarity of meaning, not by keywords",
        ],
        "related_tools": ["modulate_region", "read_skeleton", "check_blind_spots"],
    },
    "ingest_directory": {
        "category": "Directory Ingestion",
        "description": "Ingest the files of a directory that match glob patterns.",
        "parameters": {
            "directory": "Directory to ingest (required)",
            "patterns": "Glob patterns of the files (default: ['*.py', '*.js', '*.ts'])",
            "exclude_patterns": "Patterns to exclude (default: node_modules, __pycache__, virtual environments and .git)",
            "max_files": "Maximum number of files (default: 50, maximum: 100)",
            "max_concurrent": "Number of files to ingest at the same time (default: 4, maximum: 8)",
        },
        "examples": [
            {
                "description": "Ingest Python files",
                "args": {"directory": "./src", "patterns": ["*.py"]},
            },
            {
                "description": "Exclude directories",
                "args": {
                    "directory": "./project",
                    "patterns": ["*.py", "*.js"],
                    "exclude_patterns": ["**/test/**", "**/vendor/**"],
                    "max_files": 30,
                },
            },
        ],
        "tips": [
            "The directory must be within the allowed directories",
            "The file_id is the relative path, for example 'src/main.py'",
        ],
        "related_tools": ["ingest_context", "batch_ingest_documents", "list_documents"],
    },
    "should_compress": {
        "category": "Resource Management",
        "description": "Estimate the tokens of a file and recommend whether to compress it, read it directly or convert it first.",
        "parameters": {
            "file_path": "Path of the file (required)",
            "content_type": "Optional: auto, prose or code (default: auto)",
        },
        "examples": [
            {"description": "Check a text file", "args": {"file_path": "C:\\project\\README.md"}},
            {
                "description": "Check a source file",
                "args": {"file_path": "C:\\project\\main.py", "content_type": "code"},
            },
        ],
        "tips": [
            "Use it before you ingest a file",
            "For binary files, the recommendation is CONVERT_THEN_COMPRESS",
        ],
        "related_tools": ["ingest_context", "check_environment", "check_context_budget"],
    },
    "check_context_budget": {
        "category": "Context Budget",
        "description": "Calculate how much of the context window is in use and recommend when to compress.",
        "parameters": {
            "current_tokens": "Number of tokens in the context (required)",
            "context_limit": "Optional size of the context window in tokens (default: 200000)",
        },
        "examples": [
            {"description": "Check the default context window", "args": {"current_tokens": 120000}},
            {
                "description": "Check a smaller context window",
                "args": {"current_tokens": 28000, "context_limit": 32000},
            },
        ],
        "tips": [
            "Use it before you add more text to the context",
            "Use advise_context for recommendations about all documents",
        ],
        "related_tools": ["adapt_to_context_window", "advise_context", "should_compress"],
    },
    "prune_by_relevance": {
        "category": "Document Compression",
        "description": "Return the IDs of the nodes of a document that are most similar to a query.",
        "parameters": {
            "doc_id": "Document ID (required)",
            "query": "Query to compare the nodes with (required)",
            "keep_ratio": "Fraction of nodes to keep (default: 0.5)",
        },
        "examples": [
            {
                "description": "Find the most relevant half",
                "args": {"doc_id": "auth_doc", "query": "token refresh flow"},
            },
        ],
        "tips": [
            "Use it when you need the nodes for one task instead of a general skeleton",
            "Pass kept_node_ids to modulate_region to read the nodes",
        ],
        "related_tools": ["read_skeleton", "search_semantic", "modulate_region"],
    },
    "get_multi_level_skeleton": {
        "category": "Document Compression",
        "description": "Return a document at three levels: headline, summary and full.",
        "parameters": {
            "doc_id": "Document ID (required)",
        },
        "examples": [
            {
                "description": "Get the three levels",
                "args": {"doc_id": "system_design_doc"},
            },
        ],
        "tips": [
            "The levels contain the top 10%, the top 30% and all nodes",
            "Use read_skeleton to select nodes for a query",
        ],
        "related_tools": ["read_skeleton", "modulate_region", "advise_context"],
    },
    "advise_context": {
        "category": "Context Budget",
        "description": "Analyze the ingested documents and recommend models, documents to remove and a compression strategy.",
        "parameters": {},
        "examples": [
            {"description": "Get recommendations for all documents", "args": {}},
        ],
        "tips": [
            "Use it after you ingest several documents",
            "Use check_context_budget to check how full the context window is",
        ],
        "related_tools": ["check_context_budget", "adapt_to_context_window", "list_documents"],
    },
    "afm_add_message": {
        "category": "AFM Dialogue",
        "description": "Add a message to the dialogue history and classify its importance.",
        "parameters": {
            "role": "Role of the author: user, assistant or system (required)",
            "content": "Text of the message (required)",
            "tool_key": "Optional key that controls whether the message is visible in the context",
        },
        "examples": [
            {
                "description": "Add a message of the user",
                "args": {"role": "user", "content": "I have a peanut allergy"},
            },
            {
                "description": "Add a response of the assistant",
                "args": {"role": "assistant", "content": "Noted. I will remember that."},
            },
        ],
        "tips": [
            "Messages about allergies and other safety topics are classified as CRITICAL",
            "Older messages have a lower priority",
            "Use afm_build_context to get a context for a query",
        ],
        "related_tools": ["afm_build_context", "afm_get_stats", "afm_clear_history"],
    },
    "afm_build_context": {
        "category": "AFM Dialogue",
        "description": "Build a context for a query from the dialogue history within a token budget.",
        "parameters": {
            "current_query": "Query that the context is for (required)",
            "budget_tokens": "Maximum number of tokens in the context (required)",
            "system_preamble": "Optional system message at the start of the context",
        },
        "examples": [
            {
                "description": "Build context",
                "args": {"current_query": "What can I eat?", "budget_tokens": 500},
            },
        ],
        "tips": [
            "CRITICAL messages have priority, but a very small budget can still exclude them",
            "Returns the context and statistics",
        ],
        "related_tools": ["afm_add_message", "afm_get_stats"],
    },
    "ace_generate": {
        "category": "ACE Framework",
        "description": "Apply the bullets of a playbook to a task with a text template. No language model is called.",
        "parameters": {
            "task": "The task or query (required)",
            "context_id": "Optional playbook ID (default: 'default')",
            "max_steps": "Optional maximum number of steps (default: 5)",
            "top_k_bullets": "Optional number of bullets per step (default: 5)",
        },
        "examples": [
            {
                "description": "Apply the playbook to a task",
                "args": {"task": "Fix the login error", "max_steps": 1},
            },
        ],
        "tips": [
            "Add bullets with ace_grow_context first. Without bullets, the result has no steps",
            "Use ace_execute_cycle to run ace_generate, ace_reflect and ace_curate in one call",
            "Bullets are selected by similarity to the task and by confidence",
        ],
        "related_tools": ["ace_reflect", "ace_curate", "ace_execute_cycle"],
    },
    "check_file_sync": {
        "category": "File Sync",
        "description": "Check whether the source file of a document changed since it was ingested.",
        "parameters": {
            "file_id": "ID of the document (required)",
        },
        "examples": [
            {"description": "Check a document", "args": {"file_id": "main.py"}},
        ],
        "tips": [
            "Compares the modification time and the MD5 checksum",
            "The field in_sync is false if the file changed",
            "Use refresh_document to ingest the new version",
        ],
        "related_tools": ["refresh_document", "diff_cached_file", "get_version_history"],
    },
    "refresh_document": {
        "category": "File Sync",
        "description": "Ingest a document again from its source file.",
        "parameters": {
            "file_id": "ID of the document (required)",
        },
        "examples": [
            {"description": "Refresh a document", "args": {"file_id": "config.py"}},
        ],
        "tips": [
            "Requires that file_path was passed when the document was ingested",
            "Adds a version to the version history",
            "Use it when check_file_sync reports a change",
        ],
        "related_tools": ["check_file_sync", "get_version_history", "ingest_context"],
    },
    "check_blind_spots": {
        "category": "Detection",
        "description": "Check whether a response missed relevant parts of a document.",
        "parameters": {
            "file_id": "Document that the response is about (required)",
            "retrieved_nodes": "IDs of the nodes that you already read (required)",
            "ai_response": "The response that you wrote (required)",
        },
        "examples": [
            {
                "description": "Check a response",
                "args": {
                    "file_id": "manual",
                    "retrieved_nodes": ["manual_n0", "manual_n1"],
                    "ai_response": "Set the token in the configuration file.",
                },
            },
        ],
        "tips": [
            "Each result has an urgency, such as high or critical",
            "A high urgency means that the node is important and similar to the response",
            "Use it after you write a response",
        ],
        "related_tools": ["search_semantic", "detect_hallucination"],
    },
    "check_resource_health": {
        "category": "Resource Management",
        "description": "Return the use of storage and memory and the number of documents.",
        "parameters": {},
        "examples": [
            {"description": "Check the resources", "args": {}},
        ],
        "tips": [
            "Shows warnings at 80% of a limit",
            "Includes recommendations",
            "By default, the limits are 1 GB of storage and 1000 documents",
        ],
        "related_tools": ["check_environment", "list_documents", "delete_document"],
    },
    "check_environment": {
        "category": "Resource Management",
        "description": (
            "Check the environment: models, memory, cache, disk space and tool profile."
        ),
        "parameters": {},
        "output_fields": get_check_environment_output_fields(),
        "examples": [
            {"description": "Check the environment", "args": {}},
        ],
        "tips": [
            "Shows which embedding models are loaded",
            "Shows the hit rate of the cache",
            "Lists documents whose source file changed",
            "Shows the tool_profile with the active profile and the enabled_tools",
        ],
        "related_tools": ["check_resource_health", "check_file_sync"],
    },
    "recommend_fidelity": {
        "category": "Fidelity Advisor",
        "description": "Recommend a level of detail for a use case.",
        "parameters": {
            "use_case": "What you want to do, for example 'quick_summary' or 'detailed_analysis' (required)",
            "num_nodes": "Number of nodes that you want to read (required)",
            "token_budget": "Optional maximum number of tokens",
            "query_complexity": "Optional: 'simple', 'medium' or 'complex'",
        },
        "output_fields": get_recommend_fidelity_output_fields(),
        "examples": [
            {
                "description": "Get a recommendation for a summary",
                "args": {"use_case": "quick_summary", "num_nodes": 3},
            },
            {
                "description": "Get a recommendation for a token budget",
                "args": {"use_case": "question_answering", "num_nodes": 5, "token_budget": 1000},
            },
        ],
        "tips": [
            "Use it before modulate_region",
            "Returns a token estimate for the recommended level",
            "Suggests alternative levels",
        ],
        "related_tools": ["modulate_region", "search_semantic"],
    },
}
