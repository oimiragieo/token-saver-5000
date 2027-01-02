"""Help texts that tool_help returns: parameters, output fields, examples and tips."""

from typing import Any

from . import help_texts_data, help_texts_documents, help_texts_models

TOOL_HELP_REGISTRY: dict[str, dict[str, Any]] = {
    **help_texts_documents.HELP_TEXTS,
    **help_texts_data.HELP_TEXTS,
    **help_texts_models.HELP_TEXTS,
}

_AUTO_CATEGORY_BY_PREFIX = {
    "ace_": "ACE Framework",
    "afm_": "AFM Dialogue",
}

_AUTO_CATEGORY_BY_TOOL = {
    "adapt_to_context_window": "Document Compression",
    "batch_ingest_documents": "Batch Processing",
    "calculate_reward": "Experimental",
    "check_blind_spots": "Detection",
    "delete_document": "Document Compression",
    "detect_hallucination": "Detection",
    "diff_cached_file": "File Sync",
    "diff_reingest": "File Sync",
    "evict_stale": "Document Compression",
    "explain_compression_decision": "Visualization",
    "export_graph_graphml": "Visualization",
    "export_graph_json": "Visualization",
    "find_duplicates": "Document Compression",
    "generate_rewrite_prompt": "Document Compression",
    "generate_synthetic_tests": "Experimental",
    "get_compression_insights": "Document Compression",
    "get_compression_presets": "Document Compression",
    "get_evidence_stats": "Experimental",
    "get_stats": "Document Compression",
    "get_version_history": "File Sync",
    "ingest_directory": "Directory Ingestion",
    "ingest_multimodal": "Multimodal",
    "list_documents": "Document Compression",
    "multilevel_encode": "Document Compression",
    "multimodal_ingest": "Multimodal",
    "recommend_fidelity": "Fidelity Advisor",
    "scar_compress": "Experimental",
    "scar_get_stats": "Experimental",
    "tool_help": "Help & Documentation",
    "toon_decode": "Experimental",
    "toon_encode": "Experimental",
    "verify_compression": "Experimental",
    "visualize_graph_html": "Visualization",
}

# Arguments of the example for tools whose arguments cannot be derived from the schema.
_AUTO_EXAMPLE_ARGS: dict[str, dict[str, Any]] = {
    "batch_ingest_documents": {
        "documents": [{"file_id": "notes", "text": "The service restarts after a failure."}]
    },
    "discover_savings": {"directory": "/path/to/project"},
    "explain_compression_decision": {"file_id": "doc_1", "node_id": "doc_1_n0"},
    "export_graph_graphml": {"file_id": "doc_1", "output_path": "graph.graphml"},
    "multimodal_ingest": {"doc_id": "doc_1", "text_content": "The service restarts."},
    "set_compression_profile": {"profile_name": "balanced"},
    "toon_decode": {"toon_input": "results[2]{id,name}:\n  1,first\n  2,second"},
    "toon_encode": {"data": [{"id": 1, "name": "first"}, {"id": 2, "name": "second"}]},
    "visualize_graph_html": {"file_id": "doc_1", "output_path": "graph.html"},
}


_AUTO_RELATED_TOOLS = {
    "tool_help": ["ingest_context", "read_skeleton", "search_semantic"],
    "list_documents": ["get_stats", "delete_document", "read_skeleton"],
    "delete_document": ["list_documents", "ingest_context", "get_stats"],
    "batch_ingest_documents": ["ingest_context", "ingest_directory", "list_documents"],
    "detect_hallucination": ["search_semantic", "read_skeleton", "verify_compression"],
    "adapt_to_context_window": ["check_context_budget", "advise_context", "recommend_fidelity"],
    "multilevel_encode": ["read_skeleton", "get_multi_level_skeleton", "adapt_to_context_window"],
    "diff_cached_file": ["check_file_sync", "refresh_document", "get_version_history"],
    "diff_reingest": ["diff_cached_file", "refresh_document", "get_version_history"],
    "evict_stale": ["check_file_sync", "refresh_document", "list_documents"],
    "export_graph_json": [
        "visualize_graph_html",
        "export_graph_graphml",
        "explain_compression_decision",
    ],
    "visualize_graph_html": ["export_graph_json", "export_graph_graphml", "read_skeleton"],
    "toon_encode": ["toon_decode", "verify_compression", "create_handoff_bundle"],
    "verify_compression": ["calculate_reward", "get_evidence_stats", "read_skeleton"],
}
