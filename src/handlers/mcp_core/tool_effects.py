"""Explicit effect classifications for registered tools."""

# These are intentionally small, conservative policy tables.  Names not in a
# table are explicitly treated as validation-only/unknown rather than inferred
# from a profile or handler module name.
_DESTRUCTIVE_NAMES = frozenset(
    {
        "delete_document",
        "delete_memory",
        "invalidate_fact",
    }
)
_MUTATING_NAMES = frozenset(
    {
        "ingest_context",
        "delete_document",
        "afm_add_message",
        "afm_clear_history",
        "afm_import_history",
        "refresh_document",
        "ace_curate",
        "ace_grow_context",
        "ace_refine_context",
        "ace_execute_cycle",
        "create_handoff_bundle",
        "replay_handoff_bundle",
        "diff_reingest",
        "create_prompt_template",
        "update_prompt_template",
        "deploy_prompt_version",
        "add_memory",
        "delete_memory",
        "ingest_transcript",
        "compile_knowledge",
        "lint_knowledge",
        "create_dataset",
        "run_experiment",
        "create_connector_feed",
        "sync_connector_feed",
        "invalidate_fact",
        "set_compression_profile",
        "configure_for_client",
        "recover_session",
        "get_original_output",
    }
)
_READ_ONLY_NAMES = frozenset(
    {
        "gc_read_doc",
        "gc_search_docs",
        "read_skeleton",
        "search_semantic",
        "get_stats",
        "list_documents",
        "adapt_to_context_window",
        "recommend_fidelity",
        "check_blind_spots",
        "detect_hallucination",
        "afm_build_context",
        "afm_get_stats",
        "afm_export_history",
        "check_file_sync",
        "diff_cached_file",
        "get_version_history",
        "check_resource_health",
        "check_environment",
        "should_compress",
        "tool_help",
        "get_provider_profile",
        "estimate_model_cost",
        "assess_cache_compatibility",
        "diagnose_cache_miss",
        "list_prompt_templates",
        "get_prompt_template",
        "search_memory",
        "list_memories",
        "summarize_user_memory",
        "get_user_profile",
        "get_knowledge_index",
        "search_memory_index",
        "list_datasets",
        "get_experiment_run",
        "compare_experiment_runs",
        "list_connector_types",
        "list_connector_feeds",
        "get_connector_feed",
        "get_context_block",
        "search_timeline",
        "list_fact_history",
        "get_compression_profile",
        "get_savings_report",
        "get_savings_inline",
        "tee_store_stats",
        "discover_savings",
        "check_budget",
    }
)
_IDEMPOTENT_NAMES = _READ_ONLY_NAMES | {"delete_document", "delete_memory"}
_OPEN_WORLD_NAMES = frozenset({"gc_read_doc", "gc_search_docs", "list_connector_types"})
