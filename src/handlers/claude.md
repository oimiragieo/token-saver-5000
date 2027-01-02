# Folder guide: `src/handlers/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

Handlers of the MCP tools, grouped by subject.

_No top-level classes or functions._

#### `ace_handlers.py`

Handlers for the ACE playbook tools.

| Kind | Name |
|------|------|
| `def` | `_storage_key` |
| `def` | `_get_or_create_context` |
| `def` | `_calculate_avg_confidence` |
| `def` | `_build_success_response` |
| `def` | `_build_error_response` |
| `def` | `_add_bullet_to_context` |
| `def` | `_update_bullets_performance` |
| `def` | `_filter_and_serialize_bullets` |
| `async def` | `handle_ace_generate` |
| `async def` | `handle_ace_reflect` |
| `async def` | `handle_ace_curate` |
| `async def` | `handle_ace_grow_context` |
| `async def` | `handle_ace_refine_context` |
| `async def` | `handle_ace_get_playbook` |
| `async def` | `handle_ace_execute_cycle` |

#### `afm_handlers.py`

Handlers for the adaptive focus memory (AFM) tools.

| Kind | Name |
|------|------|
| `def` | `_resolve_afm_owner` |
| `def` | `_get_focus_manager` |
| `def` | `_afm_persistence_scope` |
| `async def` | `handle_afm_add_message` |
| `async def` | `handle_afm_build_context` |
| `async def` | `handle_afm_get_stats` |
| `async def` | `handle_afm_clear_history` |
| `async def` | `handle_afm_export_history` |
| `async def` | `handle_afm_import_history` |

#### `bundle_handlers.py`

Handlers for handoff bundles.

| Kind | Name |
|------|------|
| `def` | `_scope_kwargs` |
| `def` | `_scoped_file_id` |
| `def` | `_registry` |
| `def` | `evidence_store` |
| `def` | `get_bundle_output_fields` |
| `async def` | `handle_create_handoff_bundle` |
| `async def` | `handle_list_handoff_bundles` |
| `async def` | `handle_get_handoff_bundle` |
| `async def` | `handle_replay_handoff_bundle` |

#### `compress_manifest.py`

Shortens the tool descriptions in an MCP ``tools/list`` response.

| Kind | Name |
|------|------|
| `def` | `_estimate_tokens` |
| `def` | `_compress_description` |
| `def` | `handle_compress_manifest` |

#### `compression_handlers.py`

Handlers of the compression tools, imported from the modules that define them.

_No top-level classes or functions._

#### `compression_handlers_code_flow.py`

Handlers that select and compress the files of a code base and compare two code versions.

| Kind | Name |
|------|------|
| `def` | `_count_query_words` |
| `def` | `_select_source_files` |
| `def` | `_apply_codebase_budget` |
| `async def` | `handle_compress_codebase` |
| `async def` | `handle_verify_code_flow_delta` |

#### `compression_handlers_common.py`

Helpers, response templates and argument checks shared by the compression tool handlers.

| Kind | Name |
|------|------|
| `def` | `chunks_for_file` |
| `def` | `resolve_anchored_node_ids` |
| `def` | `classify_estimate_accuracy` |
| `def` | `_is_structured_markdown` |
| `def` | `_resolve_chunking_strategy` |
| `def` | `_scope_kwargs` |
| `def` | `analysis_tool` |
| `def` | `_scoped_file_id` |
| `def` | `_scope_filtered_results` |
| `def` | `_scope_filtered_file_ids` |
| `def` | `_scope_file_filter` |
| `def` | `_has_scope_args` |
| `def` | `_scope_filtered_duplicates` |
| `def` | `_compressor_temporal_graph` |
| `def` | `_temporal_graph` |
| `def` | `_temporal_excluded_node_ids` |
| `def` | `_temporal_filter_search_results` |
| `def` | `_scoped_global_stats` |
| `def` | `_scope_label` |
| `async def` | `_resolve_awaitable` |
| `async def` | `_call_explicit_optional_method` |
| `def` | `_generate_skeleton_with_optional_filters` |
| `def` | `_flatten_output_fields` |
| `def` | `get_search_semantic_output_fields` |
| `def` | `get_read_skeleton_output_fields` |
| `def` | `get_ingest_context_output_fields` |
| `def` | `get_recommend_fidelity_output_fields` |
| `def` | `validate_file_id` |
| `def` | `validate_node_ids` |
| `def` | `validate_token_count` |

#### `compression_handlers_extended.py`

Handlers for batches, directories and code search, and for optional analysis tools.

| Kind | Name |
|------|------|
| `def` | `_profile_ratio` |
| `def` | `_warn_if_not_persisted` |
| `def` | `_record_batch_savings` |
| `async def` | `handle_batch_ingest` |
| `def` | `_read_matching_files` |
| `def` | `_directory_entry` |
| `async def` | `handle_ingest_directory` |
| `async def` | `handle_diff_reingest` |
| `async def` | `handle_find_duplicates` |
| `async def` | `handle_get_presets` |
| `async def` | `handle_check_context_budget` |
| `async def` | `handle_prune_by_relevance` |
| `async def` | `handle_multi_level_skeleton` |
| `async def` | `handle_evict_stale` |
| `async def` | `handle_advise_context` |
| `async def` | `handle_get_compression_insights` |
| `async def` | `handle_generate_rewrite_prompt` |
| `async def` | `handle_search_code` |

#### `compression_handlers_fidelity.py`

Handler of the recommend_fidelity tool.

| Kind | Name |
|------|------|
| `async def` | `handle_recommend_fidelity` |

#### `compression_handlers_ingest.py`

Handlers that ingest, list and delete documents.

| Kind | Name |
|------|------|
| `async def` | `_ingest_source` |
| `def` | `_requested_ratio` |
| `def` | `_check_text_size` |
| `def` | `_validated_source_path` |
| `def` | `_check_text_content` |
| `def` | `_estimate_for_response` |
| `def` | `_ingest_response` |
| `def` | `_query_skeleton` |
| `async def` | `handle_ingest` |
| `async def` | `handle_get_stats` |
| `async def` | `handle_list_documents` |
| `async def` | `handle_delete_document` |

#### `compression_handlers_read.py`

Handlers that read, expand and search documents.

| Kind | Name |
|------|------|
| `def` | `_search_ranking` |
| `async def` | `_stable_prefix` |
| `def` | `_staleness_warning` |
| `async def` | `handle_read_skeleton` |
| `async def` | `handle_modulate_region` |
| `async def` | `handle_search_semantic` |
| `async def` | `handle_adapt_to_context_window` |
| `async def` | `handle_multilevel_encode` |

#### `connector_handlers.py`

Handlers for the tools that manage and synchronize connector feeds.

| Kind | Name |
|------|------|
| `def` | `_registry` |
| `def` | `_required_string` |
| `def` | `_scope_args` |
| `def` | `get_connector_output_fields` |
| `async def` | `handle_list_connector_types` |
| `async def` | `handle_create_connector_feed` |
| `async def` | `handle_list_connector_feeds` |
| `async def` | `handle_get_connector_feed` |
| `async def` | `handle_sync_connector_feed` |

#### `detection_handlers.py`

Handlers for the check_blind_spots and detect_hallucination tools.

| Kind | Name |
|------|------|
| `def` | `_scoped_file_id` |
| `def` | `_validate_file_id` |
| `async def` | `handle_check_blind_spots` |
| `async def` | `handle_detect_hallucination` |

#### `docs_handlers.py`

MCP handlers that search and read the product documentation.

| Kind | Name |
|------|------|
| `class` | `DocChunk` |
| `def` | `_slugify` |
| `def` | `_tokenize` |
| `def` | `_count_tokens` |
| `def` | `_trim_words` |
| `def` | `_docs_root` |
| `def` | `_read_bounded_bytes` |
| `def` | `_read_llms_txt` |
| `def` | `_extract_first_url` |
| `def` | `_parse_llms_txt` |
| `def` | `_build_doc_maps` |
| `def` | `_idf` |
| `def` | `_term_freq_with_stemming` |
| `def` | `_bm25_scores` |
| `def` | `_normalize_top_k` |
| `def` | `_normalize_slug_or_url` |
| `def` | `_excerpt_around_anchor` |
| `def` | `_is_documentation_url` |
| `async def` | `_fetch_url_markdown` |
| `def` | `_get_docs_load_lock` |
| `def` | `_reset_docs_cache` |
| `async def` | `_ensure_docs_loaded` |
| `async def` | `handle_gc_search_docs` |
| `async def` | `handle_gc_read_doc` |

#### `experiment_handlers.py`

Handlers for datasets and tracked experiment runs.

| Kind | Name |
|------|------|
| `def` | `_dataset_registry` |
| `def` | `_experiment_tracker` |
| `def` | `_record_metrics` |
| `def` | `_required_string` |
| `def` | `_optional_string` |
| `def` | `get_dataset_output_fields` |
| `def` | `get_experiment_output_fields` |
| `def` | `_validated_source_path` |
| `async def` | `handle_create_dataset` |
| `async def` | `handle_list_datasets` |
| `async def` | `handle_run_experiment` |
| `async def` | `handle_get_experiment_run` |
| `async def` | `handle_compare_experiment_runs` |

#### `experimental_handlers.py`

Handlers for the experimental tools.

| Kind | Name |
|------|------|
| `def` | `_scoped_doc_id` |
| `def` | `_get_toon_serializer` |
| `def` | `_get_multimodal_compressor` |
| `def` | `_get_scar_compressor` |
| `async def` | `handle_toon_encode` |
| `async def` | `handle_toon_decode` |
| `async def` | `handle_scar_compress` |
| `async def` | `handle_scar_get_stats` |
| `async def` | `handle_multimodal_ingest` |
| `def` | `_get_compression_verifier` |
| `def` | `_get_reward_calculator` |
| `def` | `_get_experience_synthesizer` |
| `async def` | `handle_verify_compression` |
| `async def` | `handle_calculate_reward` |
| `async def` | `handle_get_evidence_stats` |
| `async def` | `handle_generate_synthetic_tests` |

#### `file_sync_handlers.py`

Handlers for file synchronization and version history.

| Kind | Name |
|------|------|
| `def` | `_scope_kwargs` |
| `async def` | `handle_check_file_sync` |
| `async def` | `handle_diff_cached_file` |
| `async def` | `handle_refresh_document` |
| `async def` | `handle_get_version_history` |

#### `help_handlers.py`

Handler for the tool_help tool.

| Kind | Name |
|------|------|
| `def` | `_infer_tool_category` |
| `def` | `_placeholder_value` |
| `def` | `_schema_parameters` |
| `def` | `_schema_example_args` |
| `def` | `_auto_related_tools` |
| `def` | `get_tool_help_registry` |
| `async def` | `handle_tool_help` |

#### `help_texts_data.py`

Help texts of the tools for memories, facts, connectors, experiments and bundles.

_No top-level classes or functions._

#### `help_texts_documents.py`

Help texts of the tools for documents, context budgets, dialogue and system state.

_No top-level classes or functions._

#### `help_texts_models.py`

Help texts of the tools for models, provider caches and prompt templates.

_No top-level classes or functions._

#### `help_tool_registry.py`

Help texts that tool_help returns: parameters, output fields, examples and tips.

_No top-level classes or functions._

#### `ingest_state.py`

Steps that every ingestion tool runs before and after the compression of a document.

| Kind | Name |
|------|------|
| `def` | `_defines` |
| `async def` | `reserve_capacity` |
| `async def` | `release_capacity` |
| `async def` | `commit_capacity` |
| `async def` | `replacement_capacity` |
| `async def` | `save_document` |
| `async def` | `save_refreshed_documents` |
| `async def` | `record_source` |
| `async def` | `save_sync_metadata` |
| `async def` | `ingest_batch` |

#### `ingest_tracking.py`

Record the savings, metrics, access time and facts of an ingestion.

| Kind | Name |
|------|------|
| `def` | `record_ingest_savings` |
| `async def` | `record_ingest_history` |
| `async def` | `_fidelity_score` |
| `def` | `_record_facts` |

#### `memory_handlers.py`

Handlers for the tools that store, search, compile and check memories.

| Kind | Name |
|------|------|
| `def` | `_memory_api` |
| `def` | `_scope_args` |
| `def` | `_required_string` |
| `def` | `_optional_string` |
| `def` | `get_memory_output_fields` |
| `def` | `get_user_profile_output_fields` |
| `async def` | `handle_add_memory` |
| `async def` | `handle_search_memory` |
| `async def` | `handle_list_memories` |
| `async def` | `handle_delete_memory` |
| `async def` | `handle_summarize_user_memory` |
| `async def` | `handle_get_user_profile` |
| `async def` | `handle_ingest_transcript` |
| `async def` | `handle_compile_knowledge` |
| `async def` | `handle_get_knowledge_index` |
| `async def` | `handle_lint_knowledge` |
| `async def` | `handle_search_memory_index` |

#### `model_handlers.py`

Handlers for provider profiles, cost estimates and prompt cache telemetry.

| Kind | Name |
|------|------|
| `def` | `get_model_output_fields` |
| `def` | `get_cache_compatibility_output_fields` |
| `def` | `get_cache_telemetry_output_fields` |
| `def` | `get_cache_diagnostic_output_fields` |
| `async def` | `handle_get_provider_profile` |
| `async def` | `handle_estimate_model_cost` |
| `async def` | `handle_optimize_for_model` |
| `async def` | `handle_assess_cache_compatibility` |
| `async def` | `handle_capture_cache_telemetry` |
| `async def` | `handle_diagnose_cache_miss` |

#### `multimodal_handlers.py`

Handlers for documents with text, code, images and transcripts.

| Kind | Name |
|------|------|
| `def` | `_service` |
| `def` | `_scoped_doc_id` |
| `def` | `get_multimodal_output_fields` |
| `async def` | `handle_ingest_multimodal` |
| `async def` | `handle_search_multimodal` |

#### `prompt_handlers.py`

Handlers for prompt templates.

| Kind | Name |
|------|------|
| `def` | `_registry` |
| `def` | `_record_metrics` |
| `def` | `_required_string` |
| `def` | `_optional_string` |
| `def` | `_optional_variables` |
| `def` | `get_prompt_output_fields` |
| `def` | `get_prompt_deploy_output_fields` |
| `def` | `get_prompt_compare_output_fields` |
| `def` | `get_prompt_audit_output_fields` |
| `def` | `get_prompt_render_output_fields` |
| `def` | `get_prefix_collision_output_fields` |
| `async def` | `handle_create_prompt_template` |
| `async def` | `handle_update_prompt_template` |
| `async def` | `handle_list_prompt_templates` |
| `async def` | `handle_get_prompt_template` |
| `async def` | `handle_deploy_prompt_version` |
| `async def` | `handle_compare_prompt_versions` |
| `async def` | `handle_audit_prompt_cacheability` |
| `async def` | `handle_render_prompt_template` |
| `async def` | `handle_list_prefix_collisions` |

#### `resource_handlers.py`

Handlers for the tools check_resource_health, check_environment and should_compress.

| Kind | Name |
|------|------|
| `def` | `_flatten_output_fields` |
| `def` | `get_check_environment_output_fields` |
| `def` | `is_binary_content` |
| `async def` | `handle_check_resource_health` |
| `def` | `create_progress_bar` |
| `def` | `_model_states` |
| `def` | `_stale_documents` |
| `def` | `_visible_count` |
| `async def` | `handle_check_environment` |
| `def` | `_assessment_error` |
| `def` | `_binary_file_assessment` |
| `def` | `_token_density` |
| `def` | `_recommendation_for_size` |
| `def` | `_assumed_compression_ratio` |
| `async def` | `handle_should_compress` |

#### `result_pages.py`

Split a long text into parts that fit into a tool result.

| Kind | Name |
|------|------|
| `def` | `read_page` |

#### `temporal_handlers.py`

Handlers for facts with a period of validity and for the history of a document.

| Kind | Name |
|------|------|
| `def` | `_scope_kwargs` |
| `def` | `_scoped_file_id` |
| `def` | `_temporal_graph` |
| `def` | `get_temporal_output_fields` |
| `async def` | `handle_get_context_block` |
| `async def` | `handle_search_timeline` |
| `async def` | `handle_list_fact_history` |
| `async def` | `handle_invalidate_fact` |

#### `token_optimization_handlers.py`

Handlers for the tools that estimate tokens, choose compression settings and report savings.

| Kind | Name |
|------|------|
| `def` | `_get_journal` |
| `def` | `get_session_config_store` |
| `def` | `get_profile_manager` |
| `def` | `selected_profile` |
| `def` | `_describe_profile` |
| `async def` | `handle_estimate_tokens` |
| `async def` | `handle_configure_for_client` |
| `async def` | `handle_set_compression_profile` |
| `async def` | `handle_get_compression_profile` |
| `async def` | `handle_compress_meta_tokens` |
| `async def` | `handle_recommend_compression` |
| `async def` | `handle_recover_session` |
| `async def` | `handle_filter_cli_output` |
| `def` | `_get_tracker` |
| `async def` | `handle_get_savings_report` |
| `async def` | `handle_advise_cache_strategy` |
| `async def` | `handle_generate_structural_summary` |
| `async def` | `handle_detect_dead_code` |
| `async def` | `handle_get_savings_inline` |
| `def` | `_get_tee_store` |
| `async def` | `handle_get_original_output` |
| `async def` | `handle_list_tee_entries` |
| `async def` | `handle_tee_store_stats` |
| `async def` | `handle_discover_savings` |
| `def` | `_number` |
| `async def` | `handle_calculate_roi` |
| `async def` | `handle_check_budget` |
| `async def` | `handle_export_team_data` |
| `def` | `get_context_visibility_manager` |
| `def` | `_validate_manage_context_keys` |
| `def` | `_validate_scope_id` |
| `async def` | `handle_manage_context` |

#### `visualization_handlers.py`

Handlers for the tools that export and explain the graph of a document.

| Kind | Name |
|------|------|
| `def` | `_scoped_file_id` |
| `async def` | `handle_export_graph_json` |
| `async def` | `handle_visualize_graph_html` |
| `async def` | `handle_export_graph_graphml` |
| `async def` | `handle_explain_compression_decision` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
