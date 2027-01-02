# Folder guide: `tests/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

Test suite of gotcontext-server.

_No top-level classes or functions._

#### `conftest.py`

Shared fixtures: compressors, handler contexts, sample documents and temporary files.

| Kind | Name |
|------|------|
| `def` | `_reset_shared_state` |
| `def` | `compressor` |
| `def` | `afm` |
| `def` | `ace_framework` |
| `def` | `resource_manager` |
| `def` | `file_sync_manager` |
| `def` | `version_manager` |
| `def` | `persistence_manager` |
| `def` | `path_validator` |
| `def` | `handler_context` |
| `def` | `sample_text_short` |
| `def` | `sample_text_medium` |
| `def` | `sample_text_large` |
| `def` | `sample_code` |
| `def` | `sample_documents` |
| `def` | `sample_dialogue` |
| `def` | `temp_dir` |
| `def` | `temp_file` |
| `def` | `temp_code_file` |
| `def` | `performance_documents` |
| `def` | `large_document` |
| `def` | `parity_corpus` |
| `def` | `characterization_context_factory` |

#### `retrieval_fixture_harness.py`

Compare the rankers on the documents in ``tests/fixtures/retrieval_fixtures.py``.

| Kind | Name |
|------|------|
| `def` | `probe_model_load` |
| `def` | `node_section_marker` |
| `class` | `PerQueryResult` |
| `def` | `_rank_metrics` |
| `def` | `run_query` |
| `def` | `run_fixture` |
| `def` | `compare_paths` |
| `class` | `ClassSummary` |
| `def` | `per_class_summary` |
| `def` | `format_report` |
| `def` | `main` |
| `class` | `ThreeWayClassSummary` |
| `def` | `per_class_summary_all` |
| `def` | `format_report_all` |
| `def` | `main_all` |

#### `search_ranking_helpers.py`

Helpers that set the search ranking in all modules that read it.

| Kind | Name |
|------|------|
| `def` | `current_search_ranking` |
| `def` | `set_search_ranking` |
| `def` | `restore_search_ranking` |

#### `test_access_controls.py`

Operator restrictions: proxied tools, readable paths, documentation hosts and log content.

| Kind | Name |
|------|------|
| `def` | `_tool` |
| `class` | `TestProxyPolicy` |
| `class` | `TestReadablePaths` |
| `class` | `TestDocumentationReader` |
| `def` | `test_html_is_converted_without_a_copyleft_package` |
| `class` | `TestLogContent` |

#### `test_account_registries.py`

Account namespaces cover registries, immutable defaults and cache diagnostics.

| Kind | Name |
|------|------|
| `def` | `account` |
| `def` | `test_account_mapping_two_level_bounds_and_lru_over_idle_accounts` |
| `def` | `test_feeds_enforce_per_account_capacity_isolation_and_separate_unowned_namespace` |
| `def` | `test_default_snapshot_is_immutable_even_after_standalone_mutation` |
| `def` | `test_prompts_enforce_per_account_capacity_isolation` |
| `def` | `test_prompt_validation_failures_consume_zero_capacity` |
| `def` | `test_datasets_enforce_per_account_capacity_isolation` |
| `def` | `test_every_prompt_cache_store_has_an_account_namespace` |

#### `test_account_registry_dispatch_wiring.py`

Tool calls of one account do not affect the registries and statistics of another account.

| Kind | Name |
|------|------|
| `async def` | `test_route_tool_call_connector_and_prompt_spam_does_not_evict_other_account` |
| `async def` | `test_route_tool_call_invalid_prompt_update_and_deploy_consume_zero_capacity` |
| `async def` | `test_route_tool_call_isolates_savings_trackers_and_dataset_registry` |
| `async def` | `test_route_tool_call_resets_registry_account_contextvar_on_success_and_error` |

#### `test_account_separation.py`

Each account has its own data in the stores that the whole process shares.

| Kind | Name |
|------|------|
| `def` | `call` |
| `async def` | `test_memories_belong_to_one_account` |
| `async def` | `test_handoff_bundles_and_evidence_belong_to_one_account` |
| `async def` | `test_an_empty_evidence_store_of_the_context_is_used` |
| `async def` | `test_multimodal_documents_belong_to_one_account` |
| `async def` | `test_hidden_tool_outputs_belong_to_one_account` |
| `async def` | `test_an_output_of_two_accounts_has_two_visibility_settings` |
| `def` | `as_account` |
| `def` | `test_account_objects_creates_one_object_for_each_account` |
| `def` | `test_account_objects_removes_the_least_recently_used_object` |
| `def` | `test_account_directory_does_not_contain_the_account_name` |
| `async def` | `test_the_dispatcher_uses_the_current_account_without_one_in_the_context` |
| `async def` | `test_analysis_tools_use_the_documents_of_the_account` |
| `def` | `_detectors` |
| `def` | `test_the_removal_of_an_account_is_logged` |

#### `test_ace_context_manager_module.py`

``ACEContextManager`` is importable from its module and from ``src.server``.

| Kind | Name |
|------|------|
| `def` | `test_ace_context_manager_module_exports_class` |
| `def` | `test_server_reexports_same_ace_context_manager_class` |

#### `test_ace_framework.py`

Unit tests for the ACE framework.

| Kind | Name |
|------|------|
| `def` | `embedding_manager` |
| `def` | `sample_bullet` |
| `def` | `sample_context` |
| `def` | `test_bullet_creation` |
| `def` | `test_bullet_update_performance_success` |
| `def` | `test_bullet_update_performance_failure` |
| `def` | `test_bullet_success_rate_calculation` |
| `def` | `test_bullet_confidence_bounds` |
| `def` | `test_bullet_serialization` |
| `def` | `test_context_creation` |
| `def` | `test_context_add_bullet` |
| `def` | `test_context_update_bullet` |
| `def` | `test_context_remove_bullet` |
| `def` | `test_context_get_bullets_by_type` |
| `def` | `test_context_get_top_bullets` |
| `def` | `test_context_performance_stats` |
| `def` | `test_context_serialization` |
| `def` | `test_generator_creation` |
| `def` | `test_generator_trajectory_generation` |
| `def` | `test_generator_empty_context` |
| `def` | `test_generator_finds_relevant_bullets` |
| `def` | `test_reflector_creation` |
| `def` | `test_reflector_success_insights` |
| `def` | `test_reflector_failure_insights` |
| `def` | `test_reflector_names_the_step_that_has_no_confidence` |
| `def` | `test_curator_creation` |
| `def` | `test_curator_integrate_new_insight` |
| `def` | `test_curator_skips_insight_missing_bullet_type` |
| `def` | `test_curator_skips_insight_with_invalid_bullet_type` |
| `def` | `test_curator_integrates_valid_insight_despite_malformed_sibling` |
| `def` | `test_curator_update_similar_insight` |
| `def` | `test_curator_deduplication` |
| `def` | `_insight` |
| `def` | `test_contradicting_bullets_are_no_duplicates` |
| `def` | `test_an_insight_replaces_its_duplicate_and_not_the_opposite_bullet` |
| `def` | `test_outcomes_with_different_numbers_are_merged` |
| `def` | `test_curator_pruning` |
| `def` | `test_curator_max_bullets_limit` |
| `def` | `test_framework_creation` |
| `def` | `test_framework_create_initial_context` |
| `def` | `test_framework_execute_ace_cycle_success` |
| `def` | `test_ace_cycle_does_not_write_the_task_to_the_log` |
| `def` | `test_framework_execute_ace_cycle_failure` |
| `def` | `test_framework_iterative_improvement` |
| `def` | `test_full_ace_workflow` |
| `def` | `test_deduplication_prevents_bloat` |
| `def` | `test_guidelines_in_other_languages_are_not_merged_if_they_can_contradict` |

#### `test_ace_handlers.py`

Tests for the MCP handlers of ACE (agentic context engineering).

| Kind | Name |
|------|------|
| `def` | `mock_ace_context` |
| `def` | `mock_ace_framework` |
| `def` | `mock_context` |
| `class` | `TestHelperFunctions` |
| `class` | `TestHandleAceGenerate` |
| `class` | `TestHandleAceReflect` |
| `class` | `TestHandleAceCurate` |
| `class` | `TestHandleAceGrowContext` |
| `class` | `TestHandleAceRefineContext` |
| `class` | `TestHandleAceGetPlaybook` |
| `class` | `TestHandleAceExecuteCycle` |

#### `test_ace_handlers_rate_limit.py`

The ACE handlers report an exceeded rate limit.

| Kind | Name |
|------|------|
| `def` | `_make_mock_context` |
| `class` | `TestACEHandlersRateLimit` |

#### `test_acon_rule_optimizer.py`

Tests for the rule optimizer that learns from failed compressions.

| Kind | Name |
|------|------|
| `def` | `_sample_fixtures` |
| `class` | `TestAconRuleOptimizer` |

#### `test_adapter_restart_durability.py`

Documents and versions survive a restart, and the handlers report a failed save.

| Kind | Name |
|------|------|
| `def` | `_make_adapter_context` |
| `async def` | `test_two_tenant_adapter_restart_durability_and_delete_isolation` |
| `def` | `test_graph_links_roundtrip_and_version_manager_confinement` |
| `async def` | `test_truthful_handler_persistence_reporting_on_failure` |
| `def` | `test_empty_persistence_restore_with_real_structured_logger_emits_zero_errors` |
| `async def` | `test_delete_storage_error_allows_immediate_retry` |
| `def` | `_restart` |
| `async def` | `_skeleton` |
| `async def` | `_update` |
| `async def` | `test_strategy_and_ratio_survive_restarts_and_updates` |
| `async def` | `test_a_failed_ingestion_does_not_change_the_document` |
| `async def` | `test_statistics_are_the_same_after_a_restart` |

#### `test_adaptive_compression.py`

Tests for the adaptive skeleton ratio and for cost savings by model price.

| Kind | Name |
|------|------|
| `class` | `TestComputeAdaptiveRatio` |
| `class` | `TestAdaptiveRatioIntegration` |
| `class` | `TestComputeCostSavings` |
| `class` | `TestTokenSavingsTelemetry` |
| `class` | `TestHandlerCostSavingsIntegration` |

#### `test_adaptive_rate_allocator.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `_Chunk` |
| `class` | `_DummyCompressor` |
| `def` | `test_adaptive_allocator_complexity_and_selection` |
| `def` | `test_context_window_adapter_and_multilevel_encoder` |
| `def` | `_encoder` |
| `def` | `test_each_node_is_labelled_with_its_own_level` |
| `def` | `test_the_result_uses_the_budget_and_stays_within_it` |
| `def` | `test_a_short_document_shows_its_most_important_node` |
| `def` | `_make_semantic_node` |
| `class` | `TestAdaptiveRateAllocator` |
| `class` | `TestAdaptiveRateAllocator_boost4b` |

#### `test_afm.py`

Tests for adaptive focus memory (AFM).

| Kind | Name |
|------|------|
| `class` | `TestTokenCounter` |
| `class` | `TestMessage` |
| `class` | `TestImportanceClassifier` |
| `class` | `TestHeuristicCompressor` |
| `class` | `TestFocusManager` |
| `class` | `TestRecencyWeighting` |
| `class` | `TestScoring` |
| `def` | `test_half_life_changes_the_score_of_old_messages` |
| `def` | `test_hashing_embedder_gives_the_same_vectors_in_every_process` |
| `def` | `test_a_short_message_is_never_replaced_by_a_longer_summary` |
| `def` | `test_the_embeddings_of_all_messages_are_calculated_in_one_call` |

#### `test_afm_components.py`

Compressors, embedder, classifier and edge cases of adaptive focus memory.

| Kind | Name |
|------|------|
| `class` | `TestAFMComponents` |

#### `test_afm_handlers.py`

Tests for the MCP handlers of the dialogue memory (AFM).

| Kind | Name |
|------|------|
| `class` | `MockPackingStats` |
| `def` | `mock_context` |
| `def` | `mock_message` |
| `class` | `TestHandleAfmAddMessage` |
| `class` | `TestHandleAfmBuildContext` |
| `class` | `TestHandleAfmGetStats` |
| `class` | `TestHandleAfmClearHistory` |
| `class` | `TestHandleAfmExportHistory` |
| `class` | `TestHandleAfmImportHistory` |

#### `test_afm_handlers_rate_limit.py`

The AFM handlers report an exceeded rate limit.

| Kind | Name |
|------|------|
| `def` | `_make_mock_context` |
| `class` | `TestAFMHandlersRateLimit` |

#### `test_all_tools_have_handlers.py`

Every registered MCP tool has a handler.

| Kind | Name |
|------|------|
| `def` | `test_all_full_profile_tools_have_router_handlers` |
| `def` | `test_critical_tools_registered` |

#### `test_anchor_comi_survival.py`

Anchored nodes stay in the skeleton for a query.

| Kind | Name |
|------|------|
| `def` | `_build_sectioned_doc` |
| `def` | `_extract_anchor_ids` |
| `def` | `test_comi_coarse_pass_never_drops_explicit_anchor` |

#### `test_assessment_handlers.py`

Tests for the should_compress handler.

| Kind | Name |
|------|------|
| `class` | `TestShouldCompressExtensionDetection` |
| `class` | `TestShouldCompressContentSniffing` |
| `class` | `TestShouldCompressTokenEstimation` |
| `class` | `TestShouldCompressPathSecurity` |
| `class` | `TestShouldCompressEdgeCases` |

#### `test_async_function_chunking.py`

Async functions and methods become chunks like other functions.

| Kind | Name |
|------|------|
| `def` | `_bare` |
| `def` | `test_top_level_async_def_is_chunked` |
| `def` | `test_async_method_counted_in_class_methods` |

#### `test_async_operations.py`

Tests for asynchronous encoding, concurrent operations and timeouts.

| Kind | Name |
|------|------|
| `def` | `compressor` |
| `def` | `handler_context` |
| `class` | `TestAsyncEncoding` |
| `class` | `TestConcurrentOperations` |
| `class` | `TestHandlerAsyncConversion` |
| `class` | `TestTimeoutPrevention` |
| `class` | `TestAsyncErrorHandling` |
| `class` | `TestPerformanceCharacteristics` |

#### `test_atomic_state_writes.py`

An interrupted save must leave the previous state file readable.

| Kind | Name |
|------|------|
| `def` | `full_disk` |
| `def` | `_files` |
| `def` | `test_interrupted_version_save_keeps_the_earlier_history` |
| `def` | `test_interrupted_sync_save_keeps_the_earlier_metadata` |
| `def` | `test_interrupted_graph_save_keeps_the_earlier_graph` |

#### `test_batch_ingest_persistence.py`

Batch and directory ingest must leave the same durable state as a single ingest.

| Kind | Name |
|------|------|
| `class` | `_StubEncoder` |
| `class` | `_Log` |
| `def` | `start_server` |
| `def` | `_docs` |
| `def` | `_by_id` |
| `async def` | `test_real_adapter_tracks_ingest_filters_invalid_facts_and_forgets_on_delete` |
| `async def` | `test_update_handlers_reserve_space_before_changing_the_document` |
| `async def` | `test_restart_preserves_the_utf8_storage_charge` |
| `async def` | `test_batch_documents_survive_a_restart` |
| `async def` | `test_directory_documents_survive_a_restart_and_track_their_source` |
| `async def` | `test_directory_document_can_be_refreshed_after_a_restart` |
| `async def` | `test_batch_metadata_cannot_choose_the_tracked_source_file` |
| `async def` | `test_batch_says_when_a_document_was_not_saved` |
| `async def` | `test_batch_respects_the_document_limit` |
| `async def` | `test_failed_batch_document_gives_its_capacity_back` |
| `async def` | `test_concurrent_single_ingests_cannot_exceed_the_document_limit` |
| `async def` | `test_batch_cancelled_during_admission_or_commit_releases_all_tokens` |
| `async def` | `test_cancelled_ingest_gives_its_capacity_back` |
| `async def` | `test_batch_works_with_a_minimal_context` |
| `async def` | `test_directory_cap_is_stable_and_skips_unneeded_validation` |
| `async def` | `test_incremental_update_keeps_the_link_to_the_source_file` |

#### `test_batch_manager.py`

Progress callbacks and unreadable files in the batch manager.

| Kind | Name |
|------|------|
| `class` | `TestBatchManager` |

#### `test_batch_processing.py`

Tests for BatchCompressionManager and the batch_ingest_documents tool.

| Kind | Name |
|------|------|
| `def` | `compressor` |
| `def` | `sample_documents` |
| `def` | `handler_context` |
| `class` | `TestBasicBatchIngestion` |
| `class` | `TestConcurrentOperations` |
| `class` | `TestErrorIsolation` |
| `class` | `TestProgressTracking` |
| `class` | `TestRetryFunctionality` |
| `class` | `TestUtilityFunctions` |
| `class` | `TestMCPToolIntegration` |
| `class` | `TestPerformanceCharacteristics` |

#### `test_benchmark_guard.py`

Tests for the comparison of benchmark results with the thresholds.

| Kind | Name |
|------|------|
| `def` | `_write_json` |
| `def` | `test_evaluate_report_against_thresholds_passes_with_good_metrics` |
| `def` | `test_evaluate_report_against_thresholds_detects_regression` |
| `def` | `test_check_benchmark_guard_script_passes_and_fails` |
| `def` | `test_check_benchmark_guard_writes_summary_markdown` |
| `def` | `test_check_benchmark_guard_strict_case_set` |
| `class` | `TestBenchmarkGuard` |

#### `test_benchmark_harness.py`

Tests for the benchmark harness with its fixed corpus.

| Kind | Name |
|------|------|
| `def` | `test_load_benchmark_cases_has_expected_fixture` |
| `def` | `test_filter_cases_selects_subset` |
| `def` | `test_run_benchmark_cases_meets_golden_thresholds` |
| `def` | `test_run_benchmark_cases_query_guided_mode` |
| `def` | `test_summary_to_dict_and_write_output` |
| `def` | `test_run_benchmark_cases_includes_quality_metrics_when_query_present` |
| `def` | `test_summary_to_dict_contains_quality_metric_fields` |
| `def` | `test_run_method_comparison_includes_extractive_baseline` |

#### `test_blind_spot_detector.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `_Node` |
| `class` | `_Model` |
| `class` | `_Compressor` |
| `def` | `test_analyze_response_and_wrappers` |
| `def` | `test_halo_effect_detector_modes_and_missing_file` |
| `def` | `_make_semantic_node` |
| `class` | `TestBlindSpotDetector` |

#### `test_bootstrap.py`

Contract of the functions that build the server.

| Kind | Name |
|------|------|
| `def` | `test_bootstrap_create_server_returns_server_instance` |
| `async def` | `test_bootstrap_async_main_uses_lifespan_and_run` |
| `def` | `test_bootstrap_main_delegates_to_run_function` |
| `def` | `test_bootstrap_main_applies_the_trace_settings` |
| `async def` | `test_bootstrap_exports_the_last_traces_before_a_signal_ends_the_process` |

#### `test_bounded_evidence_and_replay_stores.py`

EvidenceStore and CompressionReplayLog drop their oldest entries above a limit.

| Kind | Name |
|------|------|
| `def` | `_make_bundle` |
| `class` | `TestEvidenceStoreEvictsOldestBeyondCap` |
| `class` | `TestVerifyChainValidAfterEviction` |
| `class` | `TestReplayLogBounded` |

#### `test_bounded_registry.py`

BoundedDict evicts the oldest key above its limit, also for bulk writes.

| Kind | Name |
|------|------|
| `def` | `test_construct_and_insert_under_cap_no_eviction` |
| `def` | `test_max_items_less_than_one_raises_value_error` |
| `def` | `test_eviction_past_cap_drops_oldest_inserted` |
| `def` | `test_fifo_position_proof_reassign_does_not_move_key` |
| `def` | `test_bulk_update_enforces_cap` |
| `def` | `test_setdefault_enforces_cap` |
| `def` | `test_ior_bulk_operator_enforces_cap` |
| `def` | `test_get_stats_reports_total_max_and_approaching_limit` |
| `def` | `test_read_paths_unaffected_below_cap` |

#### `test_bounded_registry_connector_registry.py`

The number of feeds in ConnectorRegistry is limited.

| Kind | Name |
|------|------|
| `def` | `test_connector_registry_evicts_oldest_feed_past_max_feeds` |

#### `test_bounded_registry_dataset_registry.py`

The number of datasets in DatasetRegistry is limited.

| Kind | Name |
|------|------|
| `def` | `_case` |
| `def` | `test_dataset_registry_evicts_oldest_past_max_datasets` |

#### `test_bounded_registry_experiment_tracker.py`

The number of runs in ExperimentTracker is limited.

| Kind | Name |
|------|------|
| `def` | `_make_dataset_registry` |
| `def` | `test_experiment_tracker_evicts_oldest_run_past_cap` |

#### `test_bounded_registry_memory_api.py`

The number of entries in MemoryAPI is limited.

| Kind | Name |
|------|------|
| `def` | `test_memory_api_evicts_oldest_entry_past_cap` |

#### `test_bounded_registry_prompt_registry.py`

The number of templates in PromptRegistry is limited.

| Kind | Name |
|------|------|
| `def` | `_make_registry` |
| `def` | `test_prompt_registry_evicts_oldest_template_past_cap` |

#### `test_budget_roi_and_team_export.py`

Tests for the ROI calculator, the budget monitor and the team export.

| Kind | Name |
|------|------|
| `async def` | `test_calculate_roi_defaults` |
| `async def` | `test_calculate_roi_says_when_the_price_of_a_model_is_unknown` |
| `async def` | `test_calculate_roi_custom_params` |
| `async def` | `test_calculate_roi_reports_when_savings_cover_the_price` |
| `async def` | `test_calculate_roi_rejects_values_out_of_range` |
| `async def` | `test_calculate_roi_unknown_model_uses_default` |
| `async def` | `test_calculate_roi_zero_compression` |
| `async def` | `test_calculate_roi_full_compression` |
| `async def` | `test_calculate_roi_comparison_format` |
| `class` | `TestBudgetLimit` |
| `class` | `TestTokenBudgetMonitor` |
| `class` | `TestCreateBudgetMonitor` |
| `async def` | `test_check_budget_handler_no_limits` |
| `async def` | `test_check_budget_handler_with_recording` |
| `class` | `TestTeamMemberStats` |
| `class` | `TestTeamExporter` |
| `async def` | `test_export_team_data_json` |
| `async def` | `test_export_team_data_csv` |
| `async def` | `test_export_team_data_prometheus` |
| `async def` | `test_export_team_data_empty` |
| `def` | `test_daily_and_monthly_rollover_use_utc_on_reads_and_writes` |
| `async def` | `test_budget_handler_defaults_reconfiguration_and_scopes` |
| `async def` | `test_budget_reports_the_tokens_of_each_tool_in_the_session` |
| `def` | `test_reset_clears_the_tokens_of_each_tool` |
| `def` | `test_the_projection_includes_nights_and_is_never_below_the_recorded_usage` |

#### `test_bundle_golden_outputs.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `_FakeTracker` |
| `class` | `_FakeReplay` |
| `class` | `_FakeTemporal` |
| `class` | `_FakeCompressor` |
| `def` | `test_distilled_bundle_outputs_are_stable` |

#### `test_bundle_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `_FakeTracker` |
| `class` | `_FakeReplay` |
| `class` | `_FakeTemporal` |
| `class` | `_FakeCompressor` |
| `def` | `reset_registry` |
| `def` | `handler_context` |
| `async def` | `test_create_and_fetch_handoff_bundle` |
| `async def` | `test_list_and_replay_handoff_bundle` |
| `async def` | `test_bundle_never_resolves_a_document_outside_the_callers_scope` |
| `async def` | `test_scoped_caller_does_not_fall_back_to_an_unscoped_document` |

#### `test_cache_alignment.py`

Tests for the order of prompt sections and for advice that considers the cost of the cache.

| Kind | Name |
|------|------|
| `def` | `test_cache_align_sections_sorts_by_volatility_and_pins_anchors` |
| `def` | `test_cache_align_sections_respects_max_reorder_moves` |
| `def` | `test_advise_with_cache_economics_abstains_when_tier_would_break` |
| `def` | `test_advise_with_cache_economics_caps_ratio_to_preserve_tier` |
| `def` | `test_advise_with_cache_economics_abstains_above_crossover_hit_rate` |
| `def` | `test_advise_with_cache_economics_uses_capc_net_savings_formula` |
| `def` | `test_a_document_below_the_cache_minimum_has_savings_without_a_cache` |
| `def` | `test_cache_align_sections_detects_volatile_prefix_leak_and_suppresses_breakpoints` |

#### `test_cache_compatibility.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_assess_cache_compatibility_for_gemini_cli_accepts_stats_visibility` |
| `def` | `test_assess_cache_compatibility_for_codex_flags_missing_visibility` |

#### `test_cache_diagnostics.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_diagnose_cache_miss_detects_framework_uuid_injection` |
| `def` | `test_diagnose_cache_miss_detects_timestamp_in_prefix` |
| `def` | `test_diagnose_cache_miss_reports_provider_eviction_when_prefix_matches` |
| `def` | `test_extract_section_order_reads_rendered_prompt_headers` |
| `def` | `test_detect_section_interleaving_reports_added_stable_sections` |
| `def` | `test_diagnose_cache_miss_detects_section_interleaving_before_uuid_injection` |
| `def` | `test_diagnose_cache_miss_detects_whitespace_only_semantic_drift` |
| `def` | `test_diagnose_cache_miss_detects_json_serialization_semantic_drift` |
| `def` | `_diagnose_reuse` |
| `def` | `test_diagnose_cache_miss_detects_partial_cache_reuse_underperformance` |
| `def` | `test_a_completely_cached_prefix_is_no_partial_reuse` |
| `def` | `test_a_cache_miss_costs_the_tokens_of_the_prefix` |
| `async def` | `test_diagnose_cache_miss_handler_returns_actionable_diagnostic` |
| `async def` | `test_route_tool_call_dispatches_diagnose_cache_miss` |

#### `test_cache_economics.py`

Prices of cached prefixes: crossover hit rate, highest ratio and bill per turn.

| Kind | Name |
|------|------|
| `def` | `test_presets_have_expected_parameters` |
| `def` | `test_compute_crossover_hit_rate_capc_formula` |
| `def` | `test_compute_tier_preserving_max_ratio` |
| `def` | `test_bill_prefix_turn_lcp_reads_and_writes` |
| `def` | `test_bill_prefix_turn_enforces_persistent_tier_and_token_lcp` |
| `def` | `test_bill_prefix_turn_full_miss` |
| `def` | `test_explain_analyze_trace_dataclass` |
| `def` | `test_cache_economics_requires_tiktoken_and_exposes_tokenizer_name` |
| `def` | `test_presets_use_the_prices_of_the_model_profiles` |

#### `test_cache_economics_baseline.py`

Basic behavior of SavingsTracker, CompressionAdvisor and evaluate_prompt_stability.

| Kind | Name |
|------|------|
| `def` | `_make_isolated_tracker` |
| `def` | `test_savings_tracker_baseline_record_and_report` |
| `def` | `test_compression_advisor_baseline_estimate` |
| `def` | `test_evaluate_prompt_stability_baseline` |

#### `test_cache_economics_handlers.py`

Tests for the handlers that report cache economics.

| Kind | Name |
|------|------|
| `async def` | `test_modulate_region_records_expansion_debit` |
| `async def` | `test_get_original_output_records_expansion_debit` |
| `async def` | `test_handle_advise_context_with_explain_true` |
| `def` | `test_get_tracker_does_not_overwrite_existing_model_when_omitted` |
| `def` | `test_prompt_registry_wires_cache_align_sections` |
| `def` | `test_file_sync_manager_wires_session_diff_tracker` |
| `def` | `test_advise_context_schema_declares_explain_properties` |
| `async def` | `test_check_file_sync_wires_track_or_diff_reread` |
| `async def` | `test_check_file_sync_preserves_crlf_on_reread` |

#### `test_cache_optimization.py`

Stable order of cached content and format hints per provider.

| Kind | Name |
|------|------|
| `def` | `test_cache_stable_ordering_puts_status_first` |
| `def` | `test_cache_stable_ordering_volatile_last` |
| `def` | `test_cache_stable_codex_mirrors_at_tail` |
| `def` | `test_cache_stable_unknown_provider_noop` |
| `def` | `test_cache_stable_preserves_all_values` |
| `def` | `test_cache_stable_empty_dict` |
| `def` | `test_cache_stable_google_no_stable_summary` |
| `def` | `test_cache_stable_openai_no_stable_summary_when_no_status_or_file_id` |
| `def` | `test_format_response_with_provider_applies_ordering` |
| `def` | `test_format_response_provider_none_no_reordering` |
| `def` | `test_format_response_provider_does_not_break_truncation` |
| `def` | `test_format_response_provider_backward_compat` |
| `def` | `test_detect_provider_claude` |
| `def` | `test_detect_provider_haiku_prefix` |
| `def` | `test_detect_provider_gemini` |
| `def` | `test_detect_provider_gpt` |
| `def` | `test_detect_provider_codex` |
| `def` | `test_detect_provider_o3` |
| `def` | `test_detect_provider_o1` |
| `def` | `test_detect_provider_o4` |
| `def` | `test_detect_provider_unknown` |
| `def` | `test_client_config_has_provider_field` |
| `def` | `test_client_config_claude_format_hints` |
| `def` | `test_client_config_gemini_format_hints` |
| `def` | `test_client_config_codex_format_hints` |
| `def` | `test_client_config_gpt_format_hints` |
| `def` | `test_client_config_unknown_format_hints` |
| `def` | `test_client_config_cache_stable_ordering_default_true` |
| `def` | `test_client_config_backward_compatible` |

#### `test_cache_router.py`

CacheRouter: selection of tools in four stages, state and a stable prefix.

| Kind | Name |
|------|------|
| `def` | `_make_80_tools` |
| `class` | `TestCacheRouterFourStageFilter` |
| `class` | `TestStatePreconditionsAndHallucinationGate` |
| `class` | `TestResidentPrefixStability20Turns` |
| `class` | `TestStateAndArguments` |
| `def` | `test_discover_returns_as_many_tools_as_its_schema_allows` |

#### `test_cache_stable_prefix_contract.py`

``cache_stable_prefix`` never depends on the query.

| Kind | Name |
|------|------|
| `class` | `_FakeSkeletonResponse` |
| `class` | `_FakeCompressor` |
| `def` | `_context` |
| `async def` | `_read` |
| `class` | `TestCacheStablePrefixContract` |
| `class` | `TestCacheStablePrefixContractRealCompressor` |

#### `test_cache_telemetry.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_summarize_anthropic_cache_hit_with_warning_free_result` |
| `def` | `test_summarize_openai_cached_tokens_from_nested_usage_details` |
| `def` | `test_summarize_gemini_cache_miss_emits_warning_when_hit_expected` |
| `def` | `test_summarize_gemini_usage_metadata_snake_case_payload` |
| `def` | `test_summarize_gemini_cli_stats_payload_with_camel_case_totals` |
| `def` | `test_anthropic_input_tokens_do_not_include_cached_tokens` |
| `def` | `test_gemini_response_without_a_cached_token_count_is_a_miss` |
| `def` | `test_summarize_missing_provider_field_raises_clear_error` |
| `def` | `test_normalize_cache_telemetry_flattens_validation_and_session_state` |
| `async def` | `test_capture_cache_telemetry_handler_normalizes_result` |

#### `test_cache_telemetry_contracts.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_capture_cache_telemetry_tool_schema_contract` |
| `def` | `test_diagnose_cache_miss_tool_schema_contract` |
| `async def` | `test_capture_cache_telemetry_help_documents_normalized_fields` |
| `async def` | `test_diagnose_cache_miss_help_documents_output_fields` |

#### `test_chaos_engineering.py`

Behavior when disks, models or the network fail or data is corrupt.

| Kind | Name |
|------|------|
| `def` | `_failing_disk` |
| `class` | `TestDiskFailures` |
| `class` | `TestModelCrashes` |
| `class` | `TestNetworkIssues` |
| `class` | `TestDataCorruption` |

#### `test_check_language.py`

The writing standard is checked in every file under version control.

| Kind | Name |
|------|------|
| `def` | `test_repository_follows_the_writing_standard` |
| `def` | `test_each_rule_reports_its_wording` |
| `def` | `test_code_and_sample_data_are_not_checked` |
| `def` | `test_comments_of_configuration_files_are_checked` |
| `def` | `test_arguments_select_files_and_directories` |

#### `test_chunking_and_dedup_bounds.py`

Limits of chunking and deduplication for unusual documents.

| Kind | Name |
|------|------|
| `def` | `_bare_semantic_compressor` |
| `def` | `test_dense_cjk_oversized_paragraph_splits_into_multiple_chunks` |
| `def` | `test_dense_cjk_semantic_strategy_also_splits` |
| `def` | `test_ascii_oversized_paragraph_splits_at_sentences` |
| `def` | `test_find_intra_duplicates_respects_max_nodes_cap` |
| `def` | `test_intra_dedup_bounded_time_on_large_near_duplicate_corpus` |
| `def` | `test_minified_single_line_js_multiple_functions_bounded` |
| `def` | `test_rust_generic_signature_never_bisected_mid_line` |
| `def` | `test_go_generic_signature_never_bisected_mid_line` |
| `def` | `test_split_json_records_preserves_ambiguous_leaf_types_byte_identical` |
| `def` | `test_detect_structured_content_whitespace_variants_return_none` |
| `def` | `test_needle_in_long_table_survives_at_any_position` |
| `def` | `test_fact_in_the_middle_ranks_first` |

#### `test_ci_workflows.py`

Tests for the GitHub Actions workflows and the shell entry points.

| Kind | Name |
|------|------|
| `def` | `_bash` |
| `def` | `test_bash_installer_forwards_print_config_without_writing` |
| `def` | `test_bash_entrypoints_use_lf_on_every_checkout` |
| `def` | `test_docker_runtime_install_cannot_ignore_a_failed_dependency` |
| `def` | `test_ci_workflow_exists_and_runs_canonical_validation` |
| `def` | `test_legacy_test_workflow_is_manual_deprecated_shim` |
| `def` | `test_legacy_lint_workflow_is_manual_deprecated_shim` |
| `def` | `test_skill_ci_workflow_exists` |
| `def` | `test_skill_ci_workflow_has_path_filters_and_commands` |
| `def` | `test_benchmark_guard_workflow_exists_and_has_regression_gate` |
| `def` | `test_mcp_profile_guard_workflow_exists_and_checks_core_contract` |
| `def` | `test_every_repo_path_named_in_a_workflow_exists` |
| `def` | `_workflow` |
| `def` | `_needs` |
| `def` | `test_external_actions_are_pinned_to_commit_shas` |
| `def` | `test_workflows_never_pipe_downloads_into_a_shell` |
| `def` | `test_doc_sync_failures_cannot_skip_the_test_suite` |
| `def` | `test_images_and_packages_are_published_only_after_ci_passes` |
| `def` | `test_pypi_uploads_the_license_checked_distributions_from_ci` |
| `def` | `test_image_licenses_are_checked_before_push` |
| `def` | `test_image_completes_a_real_mcp_session_before_it_is_pushed` |
| `def` | `test_docker_validation_checks_tags_and_manual_builds_default_to_local` |
| `def` | `test_image_tags_are_valid_on_version_tags_and_pull_requests` |
| `def` | `test_deploy_uses_the_same_published_digest_for_manual_and_tag_releases` |
| `def` | `test_deploy_checks_can_fail` |
| `def` | `test_ci_concurrency_group_is_unique_per_calling_workflow` |
| `def` | `test_built_wheel_is_exercised_through_a_real_mcp_session` |
| `def` | `test_ci_checks_the_writing_standard` |
| `def` | `test_benchmark_guard_runs_for_every_module_of_the_compressor` |

#### `test_claude_folder_guides.py`

The generated claude.md indexes use LF line endings.

| Kind | Name |
|------|------|
| `def` | `_iter_claude_guides` |
| `def` | `test_claude_folder_guides_have_no_crlf` |
| `def` | `test_gitattributes_sets_lf_for_claude_guides` |

#### `test_cli_benchmark.py`

Tests for the cli_benchmark package. They make no API calls.

| Kind | Name |
|------|------|
| `class` | `TestLoadManifest` |
| `class` | `TestCorpusFiles` |
| `class` | `TestLoadCorpus` |
| `class` | `TestBuildPrompt` |
| `class` | `TestParseJsonOutput` |
| `class` | `TestParseClaudeResult` |
| `class` | `TestParseGeminiResult` |
| `class` | `TestIsAvailable` |
| `class` | `TestRunPromptDryRun` |
| `class` | `TestPricing` |
| `class` | `TestCLIResult` |
| `class` | `TestComparisonResult` |
| `class` | `TestBenchmarkReport` |
| `class` | `TestAggregateRepeats` |
| `class` | `TestProjectScaffold` |
| `class` | `TestRunBenchmarkDryRun` |
| `def` | `test_compressed_size_is_counted_in_tokens_like_the_original` |
| `def` | `test_other_spellings_of_a_model_have_its_prices` |
| `def` | `test_models_with_a_provider_profile_have_their_own_prices` |

#### `test_cli_output_filters.py`

The output filters keep every problem that a command reports.

| Kind | Name |
|------|------|
| `def` | `_filter` |
| `def` | `test_pytest_failures_and_errors_are_named` |
| `def` | `test_pytest_failures_without_a_summary_are_named` |
| `def` | `test_every_failure_of_a_long_run_is_listed` |
| `def` | `test_problems_outside_the_test_details_are_kept` |
| `def` | `test_installation_problems_are_kept` |
| `def` | `test_other_output_is_not_an_installation` |
| `def` | `test_git_status_shows_conflicts_and_untracked_files` |
| `def` | `test_git_diff_counts_every_change` |
| `def` | `test_lint_output_keeps_all_rules_locations_and_other_lines` |
| `def` | `test_lint_output_shows_each_message_of_a_rule` |
| `def` | `test_text_with_slashes_is_not_a_tree` |
| `def` | `test_tree_keeps_the_directories` |
| `def` | `test_docker_output_keeps_the_status_and_following_logs` |
| `def` | `test_progress_keeps_errors_and_separates_overwritten_lines` |
| `def` | `test_json_shows_the_content_of_errors` |
| `def` | `test_terminal_codes_are_removed` |
| `def` | `test_problem_lines` |
| `def` | `test_long_lines_are_processed_quickly` |
| `def` | `test_passed_tests_without_a_summary_are_counted` |
| `def` | `test_a_failure_with_details_is_listed_once` |

#### `test_cli_output_optimizer.py`

Tests for CLIOutputOptimizer.

| Kind | Name |
|------|------|
| `class` | `TestDetectCommand` |
| `class` | `TestAnsiStrip` |
| `class` | `TestGitDiffStats` |
| `class` | `TestGitStatusCompact` |
| `class` | `TestFailureFocus` |
| `class` | `TestInstallSummary` |
| `class` | `TestLintGroup` |
| `class` | `TestJsonStructure` |
| `class` | `TestLogDedup` |
| `class` | `TestProgressStrip` |
| `class` | `TestTreeCompress` |
| `class` | `TestFilterIntegration` |
| `def` | `test_mixed_json_lint_output_preserves_unrecognized_entries` |
| `def` | `test_eslint_json_counts_every_message` |
| `def` | `test_verbose_pytest_output_is_recognized` |

#### `test_client_config.py`

Tests for src/client_config.py.

| Kind | Name |
|------|------|
| `def` | `test_configure_for_known_claude_model` |
| `def` | `test_configure_for_known_gpt_model` |
| `def` | `test_configure_for_unknown_model_uses_default` |
| `def` | `test_configure_with_explicit_context_window` |
| `def` | `test_explicit_window_overrides_model_lookup` |
| `def` | `test_skeleton_ratio_is_in_valid_range` |
| `def` | `test_skeleton_ratio_scales_with_window_size` |
| `def` | `test_1m_window_ratio` |
| `def` | `test_50k_window_ratio` |
| `def` | `test_get_recommended_ratio` |
| `def` | `test_invalid_context_window_zero_rejected` |
| `def` | `test_invalid_context_window_negative_rejected` |
| `def` | `test_a_model_with_a_price_profile_uses_its_context_window` |
| `def` | `test_model_database_has_defaults` |
| `def` | `test_model_database_default_is_100k` |
| `def` | `test_session_config_persists` |
| `def` | `test_session_config_isolated` |
| `def` | `test_get_config_returns_default_when_unset` |
| `def` | `test_session_config_overwrite` |
| `def` | `test_session_store_isolated_across_instances` |

#### `test_code_budget_knapsack.py`

Tests for the selection of code blocks with a token budget (0/1 knapsack).

| Kind | Name |
|------|------|
| `def` | `_brute_force_best_value` |
| `def` | `test_knapsack_exact_matches_brute_force` |
| `def` | `test_knapsack_handles_zero_budget_negative_budget_and_zero_cost_items` |
| `def` | `test_partition_ast_blocks_covers_kinds_and_query_boost` |
| `def` | `test_compress_code_with_knapsack_respects_budget` |
| `def` | `test_knapsack_trims_when_joined_tokens_exceed_budget` |
| `async def` | `test_mcp_compress_codebase_respects_budget_tokens` |
| `def` | `test_code_compressor_wires_optional_budget_tokens` |
| `def` | `test_solve_knapsack_exact_unit_blocks_budget_5` |
| `async def` | `test_mcp_compress_codebase_rejects_invalid_max_files` |
| `async def` | `_compress_codebase` |
| `async def` | `test_mcp_compress_codebase_handles_a_file_that_is_too_large_for_the_exact_solver` |
| `async def` | `test_mcp_compress_codebase_uses_the_query_without_tensor_grep` |
| `async def` | `test_mcp_compress_codebase_does_not_search_files_outside_the_allowed_directory` |
| `def` | `test_blocks_contain_every_line_of_the_code_once` |

#### `test_code_chunks_keep_all_text.py`

The chunks of a source file contain every character that is not white space.

| Kind | Name |
|------|------|
| `def` | `split` |
| `def` | `_characters` |
| `def` | `test_no_text_is_lost` |
| `def` | `test_functions_in_the_same_line_do_not_share_text` |
| `def` | `test_typed_functions_are_chunks_of_their_own` |
| `def` | `test_lines_are_counted_like_an_editor_counts_them` |
| `def` | `test_the_signature_shows_only_the_declaration` |
| `def` | `test_a_long_class_is_split_into_blocks` |
| `def` | `test_imports_are_recognized` |
| `def` | `test_other_statements_are_not_imports` |
| `def` | `test_an_apostrophe_in_jsx_does_not_hide_the_end_of_a_function` |
| `def` | `test_a_function_starts_in_its_own_line` |
| `def` | `test_incomplete_code_is_split_in_a_short_time` |

#### `test_code_compression_adapter.py`

Tests for CodeCompressionAdapter: skeletons, fidelity levels, search and deletion.

| Kind | Name |
|------|------|
| `class` | `TestCodeSkeletonWithNodeMap` |
| `def` | `test_search_filters_exact_file_before_ranking_and_skips_unused_models` |
| `def` | `test_search_ranks_across_batches_and_uses_one_query_per_model` |
| `class` | `TestFileIdWithSlashes` |
| `class` | `TestModulateRegionForCodeFiles` |
| `class` | `TestValidateNodeIdsWithSlashesAndColons` |
| `class` | `TestSkeletonTokensDocumentation` |
| `class` | `TestFidelityLevelBalancedDoesNotExist` |
| `class` | `TestDeletionDoesNotOverreach` |
| `class` | `TestDeleteDocumentFromMemory` |
| `def` | `_make_code_chunk` |
| `class` | `TestCodeCompressionAdapter` |
| `class` | `TestCodeCompressionAdapterProperties` |
| `class` | `TestCodeCompressionAdapterSkeleton` |
| `class` | `TestCodeCompressionAdapterCodeNodes` |

#### `test_code_compressor.py`

Tests for the AST-based compression of code. The embedding model is a mock.

| Kind | Name |
|------|------|
| `class` | `TestCodeLanguageDetection` |
| `class` | `TestPythonCodeChunking` |
| `class` | `TestJavaScriptCodeChunking` |
| `class` | `TestLineBasedChunking` |
| `class` | `TestCodeIngestion` |
| `class` | `TestCodeSkeleton` |
| `class` | `TestCodeSearch` |
| `class` | `TestCodeChunkRetrieval` |
| `class` | `TestCodeCompressorEdgeCases` |

#### `test_code_compressor_baseline.py`

Basic behavior of CodeSemanticCompressor and TOONSerializer.

| Kind | Name |
|------|------|
| `def` | `_mock_code_compressor` |
| `def` | `test_code_compressor_baseline_language_and_chunking` |
| `def` | `test_code_compressor_baseline_ingest_and_skeleton` |
| `def` | `test_toon_serializer_baseline_roundtrip_and_savings` |

#### `test_code_compressor_no_stdout_print.py`

Code ingestion writes nothing to stdout.

| Kind | Name |
|------|------|
| `class` | `TestIngestCodeFileNeverPrintsToStdout` |
| `def` | `test_no_bare_print_calls_left_in_ingest_code_file` |

#### `test_code_dependency_edges.py`

Dependency edges are built with an index of names instead of a scan for every call.

| Kind | Name |
|------|------|
| `def` | `_chunk` |
| `def` | `_naive_reference_edges` |
| `class` | `_IterCountingList` |
| `class` | `TestDependencyEdgeParity` |
| `class` | `TestDependencyEdgeComplexity` |
| `class` | `TestIngestIntegrationModelFree` |

#### `test_code_flow.py`

Tests for the control-flow and data-flow summary of a function and the check of changes.

| Kind | Name |
|------|------|
| `def` | `_fastest_ms` |
| `def` | `test_extract_code_flow_captures_cfg_dfg_and_latency` |
| `def` | `test_verify_code_flow_delta_detects_missing_branch_removed_return_dropped_call` |
| `def` | `test_verify_code_flow_delta_detects_unreached_edits` |
| `def` | `test_verify_code_flow_delta_with_expected_changes_and_syntax_error` |
| `async def` | `test_mcp_verify_code_flow_delta_and_budget_tokens_wiring` |
| `def` | `test_extract_code_flow_does_not_recurse_into_nested_scopes` |
| `def` | `test_exhaustive_branch_termination_and_preexisting_unreachable_lines` |
| `def` | `test_branch_swap_and_dfg_expression_swap_detected_within_latency_budget` |
| `def` | `test_verify_code_flow_delta_strict_expected_changes_validation` |
| `def` | `test_multiline_unreachable_edit_and_unknown_constraint_key` |
| `def` | `test_functions_with_the_same_name_are_compared_separately` |
| `def` | `test_functions_inside_compound_statements_are_compared` |
| `def` | `test_code_after_a_block_that_suppresses_exceptions_can_run` |
| `def` | `test_unreachable_code_is_found_in_every_exception_handler` |
| `def` | `test_code_that_is_nested_too_deeply_gives_no_server_error` |
| `def` | `test_cases_of_a_match_statement_are_branches` |
| `def` | `test_unreachable_code_in_and_after_a_match_statement` |
| `def` | `test_code_with_very_long_expressions_gives_a_clear_error` |

#### `test_code_graph_memory_bound.py`

Tests for building the code similarity graph in blocks.

| Kind | Name |
|------|------|
| `def` | `_emb` |
| `def` | `_reference_edges` |
| `def` | `_blockwise_edges` |
| `class` | `TestCodeBlockWiseEdgeEquivalence` |
| `class` | `TestCodeGraphBuildingMemoryBound` |

#### `test_code_outline.py`

Every line of a source file must stay available after ingestion.

| Kind | Name |
|------|------|
| `class` | `_Model` |
| `def` | `compressor` |
| `def` | `test_every_line_is_part_of_a_chunk` |
| `def` | `test_imports_contain_import_statements_only` |
| `def` | `test_skeleton_shows_complete_signatures_and_counts` |
| `def` | `test_a_code_skeleton_reports_the_size_of_the_source` |

#### `test_codex_support.py`

Support for the Codex CLI.

| Kind | Name |
|------|------|
| `class` | `TestParseCodexJsonl` |
| `class` | `TestCodexModelsInDatabase` |
| `class` | `TestCodexCompressionTriggers` |
| `class` | `TestCodexPricing` |
| `class` | `TestCodexIsAvailable` |
| `class` | `TestCodexBuildCommand` |
| `class` | `TestCodexDryRun` |
| `def` | `test_codex_cost_counts_cached_tokens_once_and_uses_the_model` |

#### `test_compress_manifest_handler.py`

Tests for the gc_compress_manifest handler.

| Kind | Name |
|------|------|
| `def` | `_call` |
| `class` | `TestCompressManifestHandlerRoundTrip` |
| `class` | `TestCompressManifestHandlerSavings` |
| `class` | `TestCompressManifestHandlerEdgeCases` |

#### `test_compression_advisor_honesty.py`

The estimated size of a skeleton is close to the size of the skeleton that the engine creates.

| Kind | Name |
|------|------|
| `def` | `_prose` |
| `def` | `_markdown` |
| `def` | `_code` |
| `class` | `_UnrelatedTexts` |
| `def` | `engine` |
| `def` | `test_the_estimate_is_close_to_the_skeleton_of_the_engine` |
| `def` | `test_all_tools_use_the_same_estimate` |
| `def` | `test_a_text_with_many_short_sections_is_better_read_directly` |
| `def` | `test_a_tiny_text_is_better_sent_unchanged` |
| `def` | `test_longer_documents_have_a_higher_estimate` |
| `def` | `test_a_skeleton_has_at_least_one_anchor_and_at_most_all_nodes` |

#### `test_compression_correctness.py`

Correctness of ingestion, retrieval, statistics and the embedding fallback.

| Kind | Name |
|------|------|
| `class` | `_FakeEmbedder` |
| `def` | `fake_embedder` |
| `def` | `_make_compressor_with_chunks` |
| `class` | `TestRrfSufficiencyReachable` |
| `class` | `TestMigDoesNotMutateImportance` |
| `class` | `TestFileIdPrefixIsolation` |
| `class` | `TestTfidfSilentFallbackRaises` |
| `class` | `TestEmbeddingManagerSingletonTier` |
| `class` | `TestScoreTypeOfTheHybridRanking` |
| `class` | `TestGetStatsNoSkeletonSideEffect` |
| `class` | `TestBm25PrefixMatch` |

#### `test_compression_handler_validation.py`

Tests of the verification, reward, stress test and preset handlers and of argument checks.

| Kind | Name |
|------|------|
| `def` | `_make_mock_context` |
| `class` | `TestHandleExplainCompressionDecision` |
| `class` | `TestHandleVerifyCompression` |
| `class` | `TestHandleCalculateReward` |
| `class` | `TestHandleGenerateSyntheticTests` |
| `class` | `TestStressTestCompression` |
| `class` | `TestStressTestAFM` |
| `class` | `TestValidateBoundaryCases` |
| `class` | `TestCompressionPresets` |
| `class` | `TestValidationHooks` |
| `class` | `TestAdaptToContextWindowError` |
| `class` | `TestMultilevelEncodeError` |
| `class` | `TestRecommendFidelityValidation` |
| `class` | `TestCompressionHandlersValidation` |
| `class` | `TestCompressionHandlersBatch` |
| `class` | `TestCompressionHandlersModulate` |

#### `test_compression_handlers.py`

Tests for the MCP handlers of the compression tools.

| Kind | Name |
|------|------|
| `class` | `TestHandleIngest` |
| `def` | `_make_async_return` |
| `class` | `TestHandleIngestF4ChunkingStrategy` |
| `class` | `TestHandleIngestRecordsSavings` |
| `class` | `TestHandleIngestF6InlineQuery` |
| `class` | `TestHandleReadSkeletonRecordsSavings` |
| `class` | `TestHandleReadSkeleton` |
| `class` | `TestHandleModulateRegionSingularNodeId` |
| `class` | `TestHandleModulateRegion` |
| `class` | `TestHandleSearchSemantic` |
| `class` | `TestSearchSemanticOutputFields` |
| `class` | `TestReadSkeletonOutputFields` |
| `class` | `TestIngestOutputFields` |
| `class` | `TestRecommendFidelityOutputFields` |
| `class` | `TestHandleGetStats` |
| `class` | `TestHandleListDocuments` |
| `class` | `TestHandleDeleteDocument` |
| `class` | `TestHandleAdaptToContextWindow` |
| `class` | `TestHandleMultilevelEncode` |
| `class` | `TestHandleRecommendFidelity` |
| `class` | `TestValidationHelpers` |
| `async def` | `test_compress_codebase_rejects_out_of_tree_directory` |
| `async def` | `test_search_code_rejects_out_of_tree_directory` |
| `async def` | `test_compress_codebase_requires_a_path_validator` |
| `async def` | `test_search_code_requires_a_path_validator` |
| `async def` | `test_search_code_separates_failures_from_searches_without_matches` |
| `async def` | `test_a_present_validator_still_admits_an_in_tree_directory` |

#### `test_compression_pipeline.py`

Tests for the read_skeleton pipeline, which runs up to three stages.

| Kind | Name |
|------|------|
| `def` | `_skeleton` |
| `def` | `test_read_skeleton_pipeline_runs_baseline_then_evidence_stages` |
| `def` | `_make_compressor_for_auto` |
| `def` | `test_auto_mode_resolves_to_evidence_aware_for_structured_doc` |
| `def` | `test_auto_mode_resolves_to_baseline_for_plain_prose` |
| `def` | `test_auto_mode_resolves_to_baseline_when_raw_text_is_none` |
| `def` | `test_auto_mode_synthesises_h1_as_query_when_no_query_supplied` |
| `def` | `test_auto_mode_uses_explicit_query_when_supplied` |
| `def` | `test_selection_mode_resolved_present_in_baseline_path` |
| `def` | `test_selection_mode_resolved_present_in_query_guided_path` |
| `def` | `test_resolve_auto_mode_detects_structured_doc` |
| `def` | `test_resolve_auto_mode_falls_back_for_plain_prose` |
| `def` | `test_resolve_auto_mode_returns_baseline_for_empty_text` |
| `def` | `test_extract_h1_query_returns_heading_text` |
| `def` | `test_extract_h1_query_returns_none_when_no_h1` |
| `def` | `test_auto_mode_with_caller_query_on_prose_resolves_to_query_guided` |
| `def` | `test_auto_mode_with_caller_query_on_structured_doc_stays_evidence_aware` |

#### `test_compression_profiles.py`

Tests for the compression profiles and the profile of a session.

| Kind | Name |
|------|------|
| `def` | `test_minimal_profile_values` |
| `def` | `test_summary_profile_values` |
| `def` | `test_balanced_profile_values` |
| `def` | `test_detailed_profile_values` |
| `def` | `test_full_profile_values` |
| `def` | `test_get_profile_by_name` |
| `def` | `test_unknown_profile_raises` |
| `def` | `test_unknown_profile_error_mentions_valid_names` |
| `def` | `test_default_profile_is_balanced` |
| `def` | `test_default_profile_matches_constants` |
| `def` | `test_list_profiles` |
| `def` | `test_list_profiles_no_duplicates` |
| `def` | `test_all_skeleton_ratios_in_range` |
| `def` | `test_all_chunk_sizes_positive` |
| `def` | `test_skeleton_ratios_increase_with_profile_intensity` |
| `def` | `test_profile_manager_set_and_get` |
| `def` | `test_profile_manager_isolated_sessions` |
| `def` | `test_profile_manager_default_when_unset` |
| `def` | `test_profile_manager_overwrite` |
| `def` | `test_profile_manager_rejects_unknown_profile` |
| `def` | `test_profile_manager_isolated_across_instances` |
| `def` | `test_apply_profile_to_params` |
| `def` | `test_explicit_params_override_profile` |
| `def` | `test_apply_profile_partial_override` |
| `def` | `test_apply_profile_does_not_mutate_params` |
| `def` | `test_apply_profile_returns_new_dict` |
| `def` | `test_compression_profile_has_description` |
| `def` | `test_compression_profile_name_matches_key` |

#### `test_compression_rewards.py`

Tests for the quality scores of a compression and their weighted total.

| Kind | Name |
|------|------|
| `class` | `TestSchemaValidationResult` |
| `class` | `TestSemanticPreservationResult` |
| `class` | `TestFidelityAdherenceResult` |
| `class` | `TestCompositionIntegrityResult` |
| `class` | `TestMemoryDisciplineResult` |
| `class` | `TestCompressionReward` |
| `class` | `TestCompressionRewardCalculator` |
| `class` | `TestProgressiveRewardShaper` |
| `class` | `TestFidelityConstants` |
| `class` | `TestCompressionRewards` |

#### `test_compression_verifier.py`

Tests for the contracts of a compression and the verification of evidence bundles.

| Kind | Name |
|------|------|
| `class` | `TestCompressionContractPreconditions` |
| `class` | `TestCompressionContractPostconditions` |
| `class` | `TestCompressionContractInvariants` |
| `class` | `TestCompressionVerifier` |
| `class` | `TestBatchVerifier` |
| `class` | `TestVerificationResult` |
| `class` | `TestContractViolation` |

#### `test_configuration_examples.py`

The example settings must describe what the server does without them.

| Kind | Name |
|------|------|
| `def` | `test_every_example_setting_is_read` |
| `def` | `test_an_unchanged_copy_sets_nothing` |
| `def` | `test_example_values_and_empty_values_are_the_defaults` |

#### `test_connector_handlers.py`

Tests for the handlers of connector feeds.

| Kind | Name |
|------|------|
| `def` | `connector_context` |
| `async def` | `test_create_list_get_and_sync_connector_feed` |
| `async def` | `test_sync_connector_feed_reservation_lifecycle` |

#### `test_connector_registry.py`

Tests for the connector registry and the state of its feeds.

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_lists_supported_connector_types` |
| `def` | `test_create_and_update_feed_sync_state` |

#### `test_connector_source_identity.py`

Different sources get different file IDs, even if the readable parts of the IDs are equal.

| Kind | Name |
|------|------|
| `def` | `test_url_queries_and_paths_do_not_collide` |
| `def` | `test_github_component_boundaries_and_refs_do_not_collide` |
| `def` | `test_sync_rejects_duplicate_source_identity` |

#### `test_content_retention.py`

Deleted documents leave no copies, and stores for original output stay within their limits.

| Kind | Name |
|------|------|
| `def` | `server` |
| `def` | `_call` |
| `def` | `_evidence` |
| `def` | `_create` |
| `def` | `test_deleted_document_leaves_no_copy` |
| `def` | `test_bundles_of_other_documents_are_kept` |
| `def` | `test_bundle_id_of_another_scope_is_not_replaced` |
| `def` | `test_number_of_bundles_is_limited` |
| `def` | `test_filtered_output_can_be_recovered` |
| `def` | `test_sessions_share_the_limit_for_saved_output` |
| `def` | `_store` |
| `def` | `_save` |
| `def` | `_list` |
| `def` | `test_saved_output_can_be_listed_and_deleted_after_a_restart` |
| `def` | `test_limits_apply_to_files_of_earlier_processes` |
| `def` | `test_failed_write_keeps_the_previous_file` |
| `def` | `test_damaged_file_is_ignored` |
| `def` | `test_saved_output_is_readable_only_by_its_owner` |
| `def` | `test_registered_outputs_are_limited` |
| `def` | `test_registered_outputs_are_limited_by_size` |

#### `test_context_blocks.py`

Tests for the context block that describes a document.

| Kind | Name |
|------|------|
| `def` | `test_build_context_block_summarizes_access_and_compression` |

#### `test_context_components_baseline.py`

Basic behavior of the components that manage_context uses.

| Kind | Name |
|------|------|
| `class` | `TestTeeStoreBaseline` |
| `class` | `TestFocusManagerBaseline` |
| `class` | `TestCompressionReplayAndACEBaseline` |
| `class` | `TestAFMMessagePositionalAndPersistence` |

#### `test_context_service.py`

The context service creates the handler context and checks tool arguments.

| Kind | Name |
|------|------|
| `class` | `_Node` |
| `def` | `test_build_context_returns_every_required_key` |
| `def` | `test_context_service_validate_file_id_not_found_has_helpful_message` |
| `def` | `test_context_service_extract_file_id` |
| `def` | `test_message_for_unknown_node_ids_names_the_ids_and_their_document` |
| `def` | `test_file_id_is_known_when_the_compressor_has_nodes_of_the_document` |

#### `test_core_optimization_equivalence.py`

Optimized code paths return the same results as straightforward reference code.

| Kind | Name |
|------|------|
| `def` | `_ref_sequential_gemini` |
| `def` | `_ref_bill_prefix_turn` |
| `def` | `_make_node` |
| `def` | `test_cold_boot_server_skips_heavy_ml_imports` |
| `def` | `test_similarity_matches_sklearn_within_1e12` |
| `def` | `test_similarity_sparse_delegates_to_sklearn` |
| `def` | `test_estimate_gemini_matches_sequential_reference` |
| `def` | `test_token_estimator_shared_encoder_and_bounded_cache` |
| `def` | `test_bill_prefix_turn_matches_direct_concatenation_lcp` |
| `def` | `test_batched_retrieval_matches_per_node_reference_including_nan_and_ragged` |
| `def` | `test_chunked_retrieval_multiblock_exact_ties_and_nan_row` |
| `def` | `test_afm_and_embeddings_broken_optional_package_fallback` |

#### `test_cross_encoder_raw_ort.py`

The cross-encoder scorer works without torch when its model is cached.

| Kind | Name |
|------|------|
| `def` | `_run` |
| `def` | `_cached_file` |
| `def` | `_default_artifacts_cached` |
| `def` | `test_the_block_itself_works` |
| `def` | `test_cross_encoder_scores_one_pair_torch_free` |
| `def` | `_real_scorer_or_skip` |
| `def` | `test_token_type_ids_populated_for_document_segment` |
| `def` | `test_feed_arrays_are_int64` |
| `def` | `test_batching_matches_singleton_on_fp32_artifact` |
| `def` | `test_logits_shape_n2_is_rejected` |
| `def` | `test_logits_shape_n1_squeezes_to_flat_list` |
| `def` | `test_is_loaded_requires_the_single_state_object` |
| `class` | `_RealTokenizerStub` |
| `def` | `test_the_default_model_is_loaded_in_a_fixed_version` |

#### `test_cross_encoder_scorer.py`

Tests for CrossEncoderScorer.

| Kind | Name |
|------|------|
| `def` | `test_empty_documents_returns_empty_without_loading` |
| `def` | `test_usable_as_injected_scorer_when_rerank_disabled_no_load` |
| `def` | `test_real_onnx_cross_encoder_ranks_relevant_above_irrelevant` |

#### `test_cujs.py`

The user journeys of scripts/benchmark_cujs.py run and return serializable results.

| Kind | Name |
|------|------|
| `def` | `cuj1` |
| `def` | `test_cuj_1_passes` |
| `def` | `test_cuj_1_finds_relevant_files` |
| `def` | `test_cuj_1_compresses_codebase` |
| `def` | `test_cuj_1_search_beats_naive` |
| `def` | `test_cuj_1_savings_above_50pct` |
| `def` | `test_cuj_1_has_configure_step` |
| `def` | `cuj2` |
| `def` | `test_cuj_2_passes` |
| `def` | `test_cuj_2_compresses_document` |
| `def` | `test_cuj_2_result_has_steps` |
| `def` | `test_cuj_2_savings_positive` |
| `def` | `test_cuj_2_output_tokens_reduced` |
| `def` | `cuj3` |
| `def` | `test_cuj_3_passes` |
| `def` | `test_cuj_3_git_diff_filtered` |
| `def` | `test_cuj_3_pytest_focuses_failures` |
| `def` | `test_cuj_3_npm_strips_progress` |
| `def` | `test_cuj_3_all_three_steps_present` |
| `def` | `test_cuj_3_savings_positive` |
| `def` | `cuj4` |
| `def` | `test_cuj_4_passes` |
| `def` | `test_cuj_4_search_finds_cache` |
| `def` | `test_cuj_4_beats_compress_all` |
| `def` | `test_cuj_4_three_strategies_compared` |
| `def` | `test_cuj_4_savings_above_90pct` |
| `def` | `cuj5` |
| `def` | `test_cuj_5_passes` |
| `def` | `test_cuj_5_recovery_has_files` |
| `def` | `test_cuj_5_recovery_has_config` |
| `def` | `test_cuj_5_recovery_compact` |
| `def` | `test_cuj_5_savings_vs_reingest` |
| `def` | `cuj6` |
| `def` | `test_cuj_6_passes` |
| `def` | `test_cuj_6_dollars_saved_positive` |
| `def` | `test_cuj_6_has_no_projection_from_seconds_of_data` |
| `def` | `test_cuj_6_breakeven_covers_the_plan_price` |
| `def` | `test_cuj_6_compression_ratio_above_10x` |
| `def` | `cuj13` |
| `def` | `test_cuj_13_passes` |
| `def` | `test_cuj_13_ingests_transcripts` |
| `def` | `test_cuj_13_compiles_articles` |
| `def` | `test_cuj_13_deduplicates` |
| `def` | `test_cuj_13_lints_knowledge` |
| `def` | `test_cuj_13_searches_compiled_index` |
| `def` | `test_cuj_13_has_all_four_steps` |
| `def` | `test_cuj_13_savings_positive` |
| `def` | `full_baseline` |
| `def` | `test_all_cujs_pass` |
| `def` | `test_baseline_has_thirteen_journeys` |
| `def` | `test_baseline_summary_populated` |
| `def` | `test_baseline_output_json_serializable` |
| `def` | `test_git_diff_fixture_has_sufficient_lines` |
| `def` | `test_pytest_fixture_has_failures` |
| `def` | `test_npm_fixture_has_warning` |

#### `test_data_dir.py`

Every store must follow GOTCONTEXT_DATA_DIR, or containers lose data outside their volume.

| Kind | Name |
|------|------|
| `def` | `workdir` |
| `def` | `_default_store_paths` |
| `def` | `test_every_store_uses_the_configured_directory` |
| `def` | `test_the_default_location_is_unchanged` |
| `def` | `test_disk_space_is_measured_where_the_data_is` |
| `def` | `test_home_shorthand_is_expanded` |
| `def` | `test_no_module_hard_codes_the_data_directory` |

#### `test_dataset_registry.py`

Tests for named experiment datasets.

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_seeded_benchmark_dataset_exists` |
| `def` | `test_create_and_get_inline_dataset` |

#### `test_dead_code_detector.py`

Tests for the detection of unused files by means of the import graph.

| Kind | Name |
|------|------|
| `def` | `test_extract_imports_from_statement` |
| `def` | `test_extract_from_imports` |
| `def` | `test_is_entry_point_server` |
| `def` | `test_is_entry_point_init` |
| `def` | `test_is_never_dead_test_prefix` |
| `def` | `test_is_never_dead_conftest` |
| `def` | `test_detect_report_fields` |
| `def` | `test_detect_test_files_live` |
| `def` | `test_detect_entry_points_live` |
| `def` | `test_detect_tokens_saved_non_negative` |
| `def` | `test_detect_tokens_saved_positive_when_dead` |
| `def` | `test_detect_empty_directory` |
| `def` | `test_detect_single_file_is_live` |
| `def` | `test_detect_imported_files_live` |
| `def` | `test_detect_unimported_file_is_dead` |
| `def` | `test_detect_handles_missing_files` |
| `def` | `test_detect_all_entry_patterns_live` |
| `def` | `test_tokens_saved_matches_a_real_tokenizer` |

#### `test_dead_code_detector_perf.py`

`detect_dead_files` resolves each path only a few times.

| Kind | Name |
|------|------|
| `def` | `_write_pkg` |
| `def` | `test_resolve_calls_do_not_grow_quadratically` |
| `def` | `test_the_import_graph_is_still_correct` |
| `def` | `test_a_broken_symlink_does_not_abort_the_scan` |

#### `test_dead_code_imports.py`

Forms of imports that the dead code detector must resolve.

| Kind | Name |
|------|------|
| `def` | `_dead` |
| `def` | `test_absolute_imports_mark_the_file_as_used` |
| `def` | `test_relative_imports_are_resolved_from_the_directory_of_the_file` |
| `def` | `test_import_of_the_parent_package_is_resolved` |
| `def` | `test_code_that_cannot_be_parsed_still_marks_its_imports` |
| `def` | `test_entry_points_match_the_complete_file_name` |
| `def` | `test_names_that_only_contain_a_test_pattern_are_examined` |
| `def` | `test_absolute_imports_are_resolved_from_the_directory_above_the_package` |
| `def` | `test_imports_from_another_directory_find_a_package_in_src` |
| `def` | `test_a_script_can_import_the_files_next_to_it` |
| `def` | `test_packages_with_the_same_name_are_kept_apart` |
| `def` | `test_a_module_in_a_package_is_not_used_by_an_import_of_the_standard_library` |

#### `test_declared_dependencies.py`

The package must declare what it imports, and nothing that it does not use.

| Kind | Name |
|------|------|
| `def` | `canonical` |
| `def` | `imported_packages` |
| `def` | `test_the_image_installs_exact_versions_of_its_requirements` |
| `def` | `test_imports_and_declared_dependencies_agree` |

#### `test_delete_document_cache_purge.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_semantic_compressor_purge_document_caches` |
| `def` | `test_code_compression_adapter_deletes_document_caches` |

#### `test_dependency_major_caps.py`

Dependencies whose API this package calls directly have an upper version limit.

| Kind | Name |
|------|------|
| `def` | `_requirement_lines` |
| `def` | `test_the_pin_carries_a_major_cap` |
| `def` | `test_both_manifests_agree_on_every_capped_package` |
| `def` | `test_the_parser_finds_requirements` |
| `def` | `_requirement_lines_from_text` |

#### `test_detection_handlers.py`

Tests for the MCP handlers that detect blind spots and unsupported statements.

| Kind | Name |
|------|------|
| `class` | `MockBlindSpot` |
| `class` | `MockBlindSpotReport` |
| `def` | `mock_context` |
| `def` | `mock_rate_limiter` |
| `class` | `TestHandleCheckBlindSpots` |
| `class` | `TestHandleDetectHallucination` |
| `class` | `TestDetectionHandlersIntegration` |

#### `test_dialogue_memory_budget.py`

The token budget of dialogue memory goes to the latest and the critical messages.

| Kind | Name |
|------|------|
| `def` | `_message` |
| `def` | `manager` |
| `def` | `_filler` |
| `def` | `test_small_budget_keeps_the_latest_and_critical_messages` |
| `def` | `test_relevant_messages_come_before_older_irrelevant_ones` |
| `def` | `test_messages_stay_in_dialogue_order` |
| `def` | `test_message_with_an_unknown_tool_key_keeps_its_text` |
| `def` | `test_timeline_accepts_updates_after_a_fact_was_invalidated` |

#### `test_distribution.py`

The files accepted here are the files published to PyPI.

| Kind | Name |
|------|------|
| `def` | `_archives` |
| `def` | `test_check_accepts_both_tags_and_rejects_surplus_files` |
| `def` | `test_check_rejects_changed_license_metadata_or_notice` |

#### `test_docs_contracts.py`

The documentation and the tool help must match the registered tools.

| Kind | Name |
|------|------|
| `def` | `test_tool_inventory_matches_the_registry_and_public_guide` |
| `def` | `test_help_registry_covers_all_registered_mcp_tools` |
| `async def` | `test_tool_help_list_reports_real_tool_count` |
| `async def` | `test_formerly_missing_tools_return_help` |

#### `test_docs_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `docs_fixture` |
| `async def` | `test_search_returns_results_above_threshold` |
| `async def` | `test_search_top_k_respected` |
| `async def` | `test_read_doc_by_slug_returns_markdown` |
| `async def` | `test_read_doc_unindexed_slug_returns_suggestions_not_noisy_blob` |
| `async def` | `test_read_doc_truncates_long_responses` |
| `async def` | `test_session_dedup_does_not_repeat_urls` |
| `def` | `test_docs_root_returns_none_when_local_path_missing` |
| `def` | `test_read_llms_txt_falls_back_to_live_url_when_local_missing` |
| `def` | `test_read_llms_txt_returns_empty_on_url_fetch_failure` |
| `async def` | `test_search_stemming_matches_morphological_variants` |
| `async def` | `test_search_short_query_requires_exact_match` |
| `def` | `test_term_freq_with_stemming_short_term_exact_only` |
| `def` | `test_term_freq_with_stemming_long_term_prefix_match` |
| `def` | `test_term_freq_with_stemming_python_does_not_match_pythonic` |
| `async def` | `test_read_doc_enforces_character_cap_on_pathological_output` |
| `async def` | `test_fetch_url_markdown_rejects_metadata_host` |
| `async def` | `test_fetch_url_markdown_rejects_private_https_host` |
| `async def` | `test_read_doc_ssrf_url_returns_error_not_fetch` |
| `async def` | `test_the_number_of_remembered_sessions_is_limited` |
| `async def` | `test_the_pages_a_session_has_seen_are_separate_for_each_scope` |

#### `test_document_handlers.py`

Additional tests for the document handlers.

| Kind | Name |
|------|------|
| `def` | `_make_handler_context` |
| `def` | `_make_mock_context` |
| `class` | `TestHandleDeleteDocument` |
| `class` | `TestHandleMultilevelEncode` |
| `class` | `TestHandleBatchIngest` |
| `class` | `TestHandleIngestDirectory` |
| `class` | `TestListDocumentsMetadata` |
| `class` | `TestDeleteDocumentErrors` |
| `class` | `TestBatchIngestRateLimit` |
| `class` | `TestIngestDirectory` |

#### `test_duplicate_scope_and_nan_queries.py`

Scope of the duplicate search, and query embeddings with NaN or infinite values.

| Kind | Name |
|------|------|
| `def` | `_node` |
| `def` | `test_find_duplicates_same_file_code_nodes_not_compared` |
| `def` | `test_max_dense_cosine_nan_query_returns_zero` |
| `def` | `test_select_skeleton_ordered_nan_query_falls_back_to_importance` |

#### `test_e2e_scenarios.py`

Workflows with research papers, code documentation and dialogue memory across several tools.

| Kind | Name |
|------|------|
| `class` | `TestResearchPaperWorkflow` |
| `class` | `TestCodebaseWorkflow` |
| `class` | `TestDialogueWorkflow` |

#### `test_edge_cases.py`

Errors and unusual input.

| Kind | Name |
|------|------|
| `class` | `TestInputValidation` |
| `class` | `TestResourceLimits` |
| `class` | `TestAFMEdgeCases` |
| `class` | `TestDataIntegrity` |
| `class` | `TestConcurrency` |
| `class` | `TestValidationHelpers` |
| `class` | `TestErrorRecovery` |
| `class` | `TestSemanticCompressorAdvanced` |
| `class` | `TestAFMAdvanced` |
| `class` | `TestFileSyncEdgeCases` |
| `class` | `TestVersionManagerEdgeCases` |

#### `test_edge_inputs.py`

Empty and unusual input gives a result instead of an exception.

| Kind | Name |
|------|------|
| `def` | `test_estimate_for_an_empty_text` |
| `def` | `test_benchmark_without_cases` |
| `def` | `test_invalid_documents_fail_a_check` |
| `def` | `test_function_that_must_not_change` |
| `def` | `test_blocks_contain_every_line_of_the_code_once` |
| `def` | `test_language_of_a_file` |
| `def` | `test_access_events_are_limited` |
| `def` | `test_embedding_cache_keeps_type_and_limit_when_it_is_loaded` |
| `async def` | `test_hidden_key_of_another_workspace_looks_like_an_unknown_key` |
| `def` | `test_cache_advice_matches_the_profile_of_the_model` |
| `def` | `test_gemini_version_decides_the_cache_type` |
| `async def` | `test_directory_is_not_scanned_without_a_path_validator` |
| `async def` | `test_search_applies_the_scope_before_the_limit` |
| `async def` | `test_files_with_the_same_name_do_not_replace_each_other` |
| `async def` | `test_matched_files_keep_the_order_of_the_matches` |
| `async def` | `test_stale_documents_have_the_same_keys_without_access_tracking` |
| `def` | `test_recommended_models_have_the_same_fields_without_documents` |
| `def` | `test_only_shortened_docstrings_end_with_an_ellipsis` |

#### `test_embedding_cache.py`

Tests for the embedding cache: expiry, eviction, errors on disk, edge cases and the singleton.

| Kind | Name |
|------|------|
| `def` | `temp_cache_file` |
| `def` | `sample_embeddings` |
| `class` | `TestTTLExpiration` |
| `class` | `TestPersistenceErrorHandling` |
| `class` | `TestEdgeCasesAndBoundaries` |
| `class` | `TestSingletonAndMemory` |
| `class` | `TestStatisticsAndFiles` |

#### `test_embedding_determinism.py`

The same text gives the same embedding bytes, also in another process.

| Kind | Name |
|------|------|
| `def` | `_assert_valid_embedding` |
| `def` | `test_same_process_embedding_is_byte_identical` |
| `def` | `test_cross_process_embedding_is_byte_identical` |

#### `test_embedding_manager.py`

Additional tests for the embedding manager.

| Kind | Name |
|------|------|
| `class` | `TestEmbeddingManager` |
| `class` | `TestONNXEmbeddingManager` |
| `class` | `TestEmbeddingManager_boost3` |
| `class` | `TestONNXEmbeddings` |
| `class` | `TestEmbeddingsImports` |
| `class` | `TestONNXEmbeddings_boost4b` |
| `def` | `test_same_text_respects_tier_normalization_and_cache_order` |
| `def` | `test_partial_cache_fallback_does_not_mix_backends_or_persist_fallback` |
| `def` | `test_tfidf_refit_does_not_reuse_vectors_from_an_old_vocabulary` |
| `def` | `test_incomplete_embedding_batch_does_not_populate_cache` |
| `def` | `test_tfidf_encodes_a_single_text` |
| `def` | `test_default_models_are_loaded_in_a_fixed_version` |
| `def` | `test_the_default_onnx_model_is_exported_from_a_fixed_version` |

#### `test_embeddings_hf_import.py`

src/embeddings.py imports enable_progress_bars from huggingface_hub.utils.tqdm.

| Kind | Name |
|------|------|
| `def` | `_make_fake_hf_tqdm` |
| `def` | `test_enable_progress_bars_imported_from_tqdm_submodule` |
| `def` | `test_enable_progress_bars_import_failure_is_swallowed` |

#### `test_embeddings_offline_recursion.py`

Encoding without any neural backend raises one clear error.

| Kind | Name |
|------|------|
| `def` | `_isolated_singleton` |
| `def` | `_force_no_sentence_transformers` |
| `def` | `test_offline_no_onnx_raises_clean_runtime_error_without_recursion` |
| `def` | `test_offline_onnx_model_unloadable_does_not_recurse` |
| `def` | `test_offline_no_onnx_request_onnx_tier_also_bounded` |
| `def` | `test_adapter_raises_immediately_when_onnx_unavailable` |
| `def` | `test_adapter_exposes_get_sentence_embedding_dimension` |

#### `test_entity_extraction_and_summary.py`

Tests for the key entities and the summary line of a node.

| Kind | Name |
|------|------|
| `def` | `_bare_compressor` |
| `class` | `TestEntityStopwordFilter` |
| `class` | `TestEntityMarkdownLinkStrip` |
| `class` | `TestSummaryMarkdownStrip` |

#### `test_env_settings.py`

Numbers from environment variables.

| Kind | Name |
|------|------|
| `def` | `test_a_missing_or_empty_variable_has_the_default` |
| `def` | `test_values_are_converted` |
| `def` | `test_an_error_names_the_variable` |

#### `test_error_helpers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `TestErrorTypes` |
| `class` | `TestErrorHelpers` |

#### `test_estimate_accuracy_relative.py`

`estimate_accuracy` depends on the relative error of the estimate.

| Kind | Name |
|------|------|
| `class` | `TestMeasuredDocuments` |
| `class` | `TestScaleInvariance` |
| `class` | `TestBandsAreOrdered` |
| `class` | `TestDegenerateInputs` |
| `class` | `TestZeroAndInfiniteRatios` |

#### `test_estimate_positive_ratio.py`

The estimated compression ratio is positive for every skeleton ratio.

| Kind | Name |
|------|------|
| `def` | `test_estimate_ratio_stays_positive_for_high_skeleton_ratio` |
| `def` | `test_a_lower_skeleton_ratio_gives_a_higher_estimate` |
| `def` | `test_medium_doc_never_predicts_expansion` |

#### `test_evidence_bundle.py`

Tests for evidence bundles, contract checks and the hash chain of EvidenceStore.

| Kind | Name |
|------|------|
| `class` | `TestContractCheck` |
| `class` | `TestContractResult` |
| `class` | `TestQualityMetrics` |
| `class` | `TestEvidenceBundle` |
| `class` | `TestEvidenceStore` |
| `class` | `TestGlobalStore` |
| `class` | `TestStoredBundles` |
| `class` | `TestEvidenceBundleEdgeCases` |
| `class` | `TestEvidenceBundle_boost4b` |

#### `test_experience_synthesis.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `TestSyntheticDocument` |
| `class` | `TestStressTestResult` |
| `class` | `TestExperienceSynthesizerDocuments` |
| `class` | `TestExperienceSynthesizerDialogues` |
| `class` | `TestExperienceSynthesizerACE` |
| `class` | `TestBoundaryTestSuite` |
| `class` | `TestRandomGeneration` |
| `class` | `TestTestCategories` |
| `class` | `TestStressTestInfrastructure` |
| `class` | `TestMixedLanguageDocument` |
| `class` | `TestDeepNestedStructure` |
| `def` | `test_stress_and_edge_case_tests_work_with_the_real_compressor` |

#### `test_experiment_golden_reports.py`

Experiment reports compared with stored results.

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_experiment_run_shape_is_stable` |

#### `test_experiment_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `experiment_context` |
| `async def` | `test_create_list_run_get_and_compare_experiment` |
| `async def` | `test_experiment_tools_are_registered_and_routable` |

#### `test_experiment_tracker.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_run_and_compare_experiments` |
| `def` | `test_get_unknown_run_raises` |
| `def` | `test_each_case_is_compressed_once` |

#### `test_experimental_handlers.py`

Tests for the experimental handlers.

| Kind | Name |
|------|------|
| `def` | `mock_handler_context` |
| `class` | `TestTOONEncode` |
| `class` | `TestTOONDecode` |
| `class` | `TestSCARCompress` |
| `class` | `TestSCARTargetDimension` |
| `class` | `TestSCARGetStats` |
| `class` | `TestMultimodalIngest` |
| `class` | `TestExperimentalHandlerRegistry` |
| `class` | `TestMCPCoreIntegration` |
| `class` | `TestOptionalDependencies` |
| `def` | `_has_pillow` |
| `def` | `_make_mock_context` |
| `class` | `TestExperimentalHandlers` |

#### `test_export_path_confinement.py`

Graph exports may only create new files inside the export directory (CWE-22, CWE-73).

| Kind | Name |
|------|------|
| `def` | `exports` |
| `def` | `context` |
| `async def` | `test_export_writes_inside_the_export_directory` |
| `async def` | `test_exports_reject_paths_outside_the_export_directory` |
| `async def` | `test_exports_never_overwrite_or_follow_an_existing_entry` |
| `async def` | `test_exports_require_the_matching_extension` |
| `async def` | `test_failed_export_leaves_nothing_behind` |
| `def` | `test_default_export_directory_sits_with_the_engine_data` |
| `def` | `test_the_export_directory_can_start_with_the_home_directory` |

#### `test_extractive_anchor.py`

Tests for `_extractive_anchor_content`.

| Kind | Name |
|------|------|
| `def` | `_bare` |
| `def` | `test_empty_text_or_zero_budget_returns_empty` |
| `def` | `test_keeps_multiple_sentences_up_to_budget` |
| `def` | `test_at_least_one_sentence_even_if_over_budget` |
| `def` | `test_strips_markdown_noise` |
| `def` | `test_budget_truncates_before_second_sentence` |
| `def` | `test_deterministic_source_order_preserved` |
| `def` | `test_strips_bold_italic_emphasis` |

#### `test_extractive_baseline.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_extractive_compressor_prioritizes_query_relevant_sentences` |
| `def` | `test_text_of_stop_words_is_compressed` |
| `def` | `test_cached_results_belong_to_one_token_limit` |

#### `test_extractive_lora.py`

Tests for the optional extractive model that runs as a local HTTP server.

| Kind | Name |
|------|------|
| `class` | `TestLoopbackUrlValidation` |
| `class` | `TestIntentBudgetAndExtractiveness` |
| `class` | `TestExtractiveLoRAAdapter` |
| `class` | `TestExtractiveLoraSecurityAndTokenEstimator` |
| `class` | `TestCacheOfResults` |

#### `test_feature_checks.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_offline_checks_pass` |
| `def` | `test_live_mode_fails_closed_without_budget_or_provider` |

#### `test_fidelity_advisor.py`

Recommendations of a fidelity level for a token budget.

| Kind | Name |
|------|------|
| `def` | `test_lowest_level_is_recommended_if_no_level_fits` |
| `def` | `test_recommendation_stays_within_a_budget_that_some_level_fits` |
| `def` | `test_tasks_that_need_the_original_text_get_it_for_every_model` |
| `def` | `test_a_small_budget_gives_a_warning_if_the_task_needs_the_original_text` |

#### `test_file_id_prefix_isolation.py`

Operations on one document must not include documents whose id starts with the same text.

| Kind | Name |
|------|------|
| `class` | `_Node` |
| `async def` | `test_handle_ingest_persists_only_own_chunks_not_prefix_sibling` |
| `async def` | `test_handle_diff_reingest_persists_only_own_chunks_not_prefix_sibling` |
| `def` | `test_resolve_anchored_node_ids_excludes_prefix_sibling` |
| `def` | `_plain_semantic_compressor` |
| `def` | `_doc_graph` |
| `async def` | `test_delete_confirmation_count_excludes_prefix_sibling` |
| `async def` | `test_delete_document_removes_only_own_chunks_from_plain_compressor` |
| `async def` | `test_connector_sync_persists_only_own_chunks_not_prefix_sibling` |
| `async def` | `test_refresh_document_persists_only_own_chunks_not_prefix_sibling` |
| `class` | `_FakeCodeModel` |
| `def` | `_code_chunk` |
| `def` | `test_search_code_file_id_filter_excludes_prefix_sibling` |
| `class` | `_FakeScarModel` |
| `def` | `_scar_node` |
| `def` | `test_search_with_alignment_file_id_filter_excludes_prefix_sibling` |

#### `test_file_size_ratchet.py`

Limits on the size of files and functions.

| Kind | Name |
|------|------|
| `def` | `_python_files` |
| `def` | `_over` |
| `def` | `test_the_walk_sees_a_real_population` |
| `def` | `test_oversized_file_count_only_ever_shrinks` |
| `def` | `test_functions_are_not_longer_than_the_limit` |

#### `test_file_sync.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `TestFileSyncManager` |
| `class` | `TestVersionManager` |
| `class` | `TestACEContextManager` |
| `class` | `TestIntegration` |
| `class` | `TestThreadSafety` |
| `def` | `test_checksums_work_where_md5_is_blocked_for_security_purposes` |
| `def` | `test_refreshed_document_keeps_its_source` |

#### `test_file_sync_handlers.py`

Tests for the MCP handlers of file synchronization.

| Kind | Name |
|------|------|
| `class` | `TestHandleCheckFileSync` |
| `class` | `TestHandleDiffCachedFile` |
| `class` | `TestHandleRefreshDocument` |
| `class` | `TestHandleGetVersionHistory` |
| `class` | `TestFileSyncHandlersIntegration` |
| `async def` | `test_rereading_a_file_is_tracked_for_each_account` |

#### `test_file_sync_manager.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `TestFileSyncManager` |

#### `test_filter_rules.py`

Tests for the filter rules that users define in TOML files.

| Kind | Name |
|------|------|
| `class` | `TestFilterRule` |
| `class` | `TestFilterRulePipeline` |
| `class` | `TestFilterRuleSet` |
| `class` | `TestFilterRuleEngineLoad` |
| `class` | `TestFilterRuleEngineApply` |
| `class` | `TestFilterRuleEngineVerify` |
| `class` | `TestConfigPaths` |
| `def` | `test_cli_applies_project_rules_before_global_rules` |
| `def` | `test_cli_custom_rules_take_precedence_over_optional_binary` |

#### `test_functional.py`

Functional tests with the real embedding model.

| Kind | Name |
|------|------|
| `class` | `TestBasicFunctionality` |
| `class` | `TestBlindSpotDetection` |
| `class` | `TestSCARFunctionality` |
| `class` | `TestEdgeCases` |

#### `test_gated_rank_fusion.py`

Tests for gated rank fusion, ``GOTCONTEXT_SEARCH_RANKING=auto`` (experimental).

| Kind | Name |
|------|------|
| `class` | `TestQueryHasLexicalShape` |
| `class` | `TestOnlyDoubleQuotesMarkAPhrase` |
| `class` | `TestBm25Top1IsDiscriminative` |
| `class` | `TestGateUsesPrefixMatchingOfBm25Scorer` |
| `class` | `TestGateShouldFuseGCombinator` |
| `class` | `_FakeEmbedder` |
| `def` | `fake_embedder` |
| `def` | `_make_compressor_with_chunks` |
| `def` | `_set_ranking` |
| `class` | `TestAutoEqualsVectorWhenGateClosed` |
| `class` | `TestAutoEqualsHybridWhenGateOpen` |
| `class` | `TestRankingsWithoutAGate` |
| `class` | `TestScoreTypeNamesTheRankerThatRan` |

#### `test_gemini_support.py`

Tests for the support of the Gemini CLI.

| Kind | Name |
|------|------|
| `def` | `estimator` |
| `def` | `test_gemini_estimate_ascii_only` |
| `def` | `test_gemini_estimate_non_ascii` |
| `def` | `test_gemini_estimate_mixed` |
| `def` | `test_gemini_estimate_long_text_fallback` |
| `def` | `test_gemini_estimate_exactly_100k_uses_per_char_formula` |
| `def` | `test_gemini_estimate_empty` |
| `def` | `test_gemini_estimate_single_ascii` |
| `def` | `test_gemini_estimate_four_ascii` |
| `def` | `test_estimate_all_includes_gemini` |
| `def` | `test_estimate_all_gemini_value_matches_estimate_gemini` |
| `def` | `test_estimate_all_gemini_is_non_negative` |
| `def` | `test_proportional_truncation_preserves_head_and_tail` |
| `def` | `test_proportional_truncation_sets_truncated_true` |
| `def` | `test_proportional_truncation_no_continuation_token` |
| `def` | `test_proportional_small_response_unchanged` |
| `def` | `test_default_strategy_is_paginate` |
| `def` | `test_head_strategy_keeps_first_n_chars` |
| `def` | `test_head_strategy_small_response_passes_through` |
| `def` | `test_proportional_preview_stays_within_the_hard_limit` |
| `def` | `test_header_added_when_tool_name_provided` |
| `def` | `test_header_under_200_chars` |
| `def` | `test_header_is_first_key` |
| `def` | `test_header_contains_tool_name` |
| `def` | `test_header_contains_token_saver_brand` |
| `def` | `test_no_header_when_tool_name_omitted` |
| `def` | `test_header_format_includes_pipe_separators` |
| `def` | `test_urgency_normal_no_change` |
| `def` | `test_urgency_compact_caps_ratio` |
| `def` | `test_urgency_compact_caps_fidelity` |
| `def` | `test_urgency_compact_preserves_already_compact_ratio` |
| `def` | `test_urgency_compact_preserves_already_compact_fidelity` |
| `def` | `test_urgency_emergency_forces_minimal` |
| `def` | `test_urgency_emergency_overrides_already_minimal` |
| `def` | `test_urgency_unknown_raises_error` |
| `def` | `test_urgency_does_not_mutate_input` |
| `def` | `test_urgency_returns_new_dict` |
| `def` | `test_gemini_2_5_pro_in_database` |
| `def` | `test_gemini_2_5_flash_in_database` |
| `def` | `test_gemini_3_1_pro_in_database` |
| `def` | `test_gemini_3_1_flash_in_database` |
| `def` | `test_gemini_3_1_flash_lite_in_database` |
| `def` | `test_gemini_context_window_is_1m` |
| `def` | `test_existing_models_context_windows_unchanged` |
| `def` | `test_compression_triggers_dict_exists` |
| `def` | `test_gemini_compression_trigger_is_50pct` |
| `def` | `test_claude_compression_trigger_is_93pct` |
| `def` | `test_gpt4o_compression_trigger_is_1` |
| `def` | `test_default_compression_trigger` |
| `def` | `test_compression_trigger_stored_in_config` |
| `def` | `test_from_model_reads_compression_trigger` |
| `def` | `test_from_model_claude_compression_trigger` |
| `def` | `test_from_model_unknown_model_gets_default_trigger` |
| `def` | `test_gemini_model_gets_lower_ratio_than_claude` |
| `def` | `test_get_recommended_ratio_with_compression_trigger` |
| `def` | `test_get_recommended_ratio_default_trigger_is_0_80` |
| `def` | `test_compression_trigger_does_not_break_ratio_range` |

#### `test_generic_conservative_strategy.py`

Tests for the generic fallback strategy of CLIOutputOptimizer.

| Kind | Name |
|------|------|
| `def` | `_retry_storm_lines` |
| `def` | `_distinct_batch_lines` |
| `def` | `_python_traceback_lines` |
| `def` | `build_retry_storm_fixture` |
| `class` | `TestStrategyMapAndFilterWiring` |
| `def` | `_py_traceback` |
| `class` | `TestLogOutputGenericFallback137c` |
| `class` | `TestCrResolve` |
| `class` | `TestProgressNoiseDrop` |
| `class` | `TestExactDupCollapse` |
| `class` | `TestMaskedNearDupCollapse` |
| `class` | `TestDistinctNumericData` |
| `class` | `TestStructuredContentBypass` |
| `class` | `TestLengthCeiling` |
| `class` | `TestStackFrameElision` |
| `class` | `TestBlankRunCollapse` |
| `class` | `TestTimestampOnlyLineDrop` |
| `class` | `TestRetryStormFixture` |
| `class` | `TestUniqueProse` |

#### `test_github_connector.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_collects_repo_files_into_documents` |

#### `test_graceful_shutdown.py`

The server saves its state and ends when it receives a stop signal.

| Kind | Name |
|------|------|
| `def` | `test_stdio_server_saves_its_state_and_ends` |

#### `test_graph_memory_bound.py`

Tests for building the similarity graph in blocks.

| Kind | Name |
|------|------|
| `def` | `_make_l2_normalised` |
| `def` | `_reference_edges` |
| `def` | `_blockwise_edges` |
| `class` | `TestBlockWiseEdgeEquivalence` |
| `class` | `TestGraphBuildingMemoryBound` |

#### `test_graph_visualizer.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `_isolated_export_dir` |
| `def` | `_make_mock_compressor` |
| `def` | `_make_semantic_node` |
| `class` | `TestHandleVisualizeGraphHtml` |
| `class` | `TestHandleExportGraphGraphml` |
| `class` | `TestGraphVisualizerExplainDecision` |
| `class` | `TestGraphVisualizerHtml` |
| `class` | `TestGraphVisualizerExportGraphml` |
| `class` | `TestGraphVisualizerRenderAscii` |
| `class` | `TestGraphVisualizer` |
| `class` | `TestGraphVisualizer_boost4` |

#### `test_handler_chunk_selection_boundary.py`

The handlers select the chunks of exactly one document.

| Kind | Name |
|------|------|
| `class` | `_Node` |
| `def` | `_corpus` |
| `class` | `TestPrefixSiblingIsolation` |
| `class` | `TestCodeNodeIdsAlsoIsolate` |
| `class` | `TestOrdering` |
| `class` | `TestEmptyAndMissing` |

#### `test_handler_encode_offload.py`

read_skeleton and search_semantic run their computation outside the event loop.

| Kind | Name |
|------|------|
| `def` | `_loop_thread_id` |
| `class` | `_RecordingCompressor` |
| `def` | `_search_context` |
| `class` | `TestSearchSemanticOffload` |
| `class` | `TestReadSkeletonOffload` |

#### `test_header_aware_chunking.py`

Markdown documents with headings are split into one chunk per section.

| Kind | Name |
|------|------|
| `def` | `compressor` |
| `def` | `test_header_section_surfaces_at_top_with_matching_query` |
| `def` | `test_structured_gate_triggers_on_headings_without_list_items` |
| `def` | `test_later_parts_of_a_long_section_are_found_by_its_heading` |
| `def` | `test_list_structured_doc_still_splits` |
| `def` | `test_heading_metadata_stored_on_nodes` |

#### `test_health.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `TestBasicHealthChecks` |
| `class` | `TestComponentHealth` |
| `class` | `TestHealthStatus` |
| `class` | `TestCaching` |
| `class` | `TestPerformanceMetrics` |
| `class` | `TestDiagnostics` |
| `class` | `TestComponentHealthDataclass` |
| `class` | `TestHealthStatusEnum` |
| `class` | `TestEdgeCases` |
| `def` | `test_embedding_check_reports_the_dimension` |

#### `test_help_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `async def` | `test_read_skeleton_help_includes_query_guided_params` |
| `async def` | `test_search_semantic_help_includes_evidence_aware_params` |
| `async def` | `test_modulate_region_help_uses_fidelity_level_parameter_name` |
| `async def` | `test_cache_compatibility_help_includes_visibility_controls` |
| `async def` | `test_tool_list_response_contains_total_tools` |
| `async def` | `test_check_environment_help_mentions_tool_profile_diagnostics` |
| `async def` | `test_check_environment_help_output_fields_match_runtime_keys` |
| `async def` | `test_check_environment_help_output_fields_match_canonical_schema` |
| `async def` | `test_search_semantic_help_output_fields_match_canonical_schema` |
| `async def` | `test_search_semantic_help_output_fields_cover_runtime_keys` |
| `async def` | `test_read_skeleton_help_output_fields_match_canonical_schema` |
| `async def` | `test_read_skeleton_help_output_fields_cover_runtime_keys` |
| `async def` | `test_ingest_context_help_output_fields_match_canonical_schema` |
| `async def` | `test_ingest_context_help_output_fields_cover_runtime_keys` |
| `async def` | `test_recommend_fidelity_help_output_fields_match_canonical_schema` |
| `async def` | `test_recommend_fidelity_help_output_fields_cover_runtime_keys` |
| `async def` | `test_high_value_tools_have_help_entries` |
| `async def` | `test_tool_list_response_mentions_real_workflow_tools` |
| `async def` | `test_check_environment_names_the_configured_models` |
| `def` | `test_every_example_matches_the_schema_of_its_tool` |
| `async def` | `test_an_example_without_a_stored_document_succeeds` |

#### `test_history_compaction.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_history_compaction_preserves_recent_turns_at_tail` |

#### `test_http_server.py`

Tests for the HTTP server: endpoints, status codes, configuration, start and shutdown.

| Kind | Name |
|------|------|
| `class` | `TestHTTPEndpoints` |
| `class` | `TestHTTPIntegration` |
| `class` | `TestHTTPConfiguration` |
| `class` | `TestHTTPLifecycle` |
| `def` | `test_get_http_config_structure` |
| `def` | `test_is_http_enabled_function_exists` |
| `async def` | `test_create_app_returns_application` |
| `async def` | `test_handler_functions_are_async` |
| `async def` | `test_handlers_accept_request_parameter` |
| `class` | `TestHTTPEdgeCases` |

#### `test_hybrid_retrieval.py`

Tests for ``GOTCONTEXT_SEARCH_RANKING=hybrid``.

| Kind | Name |
|------|------|
| `class` | `_FakeEmbedder` |
| `def` | `fake_embedder` |
| `def` | `_make_compressor_with_chunks` |
| `class` | `TestBM25Utils` |
| `class` | `TestBM25ScoresForNodes` |
| `class` | `TestIdfScope` |
| `class` | `TestRRFFuse` |
| `class` | `TestSearchSemanticWithScoresPathDispatch` |
| `class` | `TestScoreTypeInHandlerResponse` |

#### `test_identifier_preservation.py`

Tests for the preservation of identifiers in compressed text.

| Kind | Name |
|------|------|
| `class` | `TestExtractCriticalIdentifiers` |
| `class` | `TestApplyIdentifierGuard` |
| `class` | `TestInterceptorIdentifierPreservation` |
| `class` | `TestBounds` |
| `class` | `TestIdentifierClassesShareTheFooter` |

#### `test_ingest_content_preservation.py`

Ingest keeps every word of a document and nothing of its previous version.

| Kind | Name |
|------|------|
| `class` | `_KeywordEncoder` |
| `def` | `encoder` |
| `def` | `compressor` |
| `def` | `_nodes` |
| `def` | `_words` |
| `def` | `_assert_nothing_lost` |
| `def` | `test_near_identical_records_all_survive_ingest` |
| `def` | `test_near_identical_long_clauses_all_survive_ingest` |
| `def` | `test_near_duplicates_do_not_crowd_distinct_passages_out_of_the_skeleton` |
| `def` | `test_pick_diverse_leaves_near_duplicates_until_last` |
| `def` | `test_oversized_section_keeps_the_text_right_after_its_heading` |
| `def` | `_assert_exact_slices` |
| `async def` | `test_nodes_are_exact_slices_of_the_source` |
| `def` | `test_records_are_exact_slices_of_the_source` |
| `async def` | `test_every_type_of_line_ending_separates_paragraphs` |
| `def` | `_reingest_sync` |
| `def` | `_reingest_diff` |
| `def` | `test_reingest_leaves_nothing_of_the_old_version` |
| `def` | `test_late_failure_keeps_previous_chunks_graph_and_metadata` |
| `async def` | `test_diff_reuses_vectors_counts_repeated_text_and_preserves_metadata` |
| `def` | `test_managed_model_reuses_exact_vectors_across_documents` |
| `def` | `test_failed_model_output_is_not_cached` |
| `def` | `test_wrong_embedding_count_leaves_existing_graph_intact` |
| `def` | `test_failed_reingest_keeps_the_previous_version` |
| `def` | `test_code_reingest_leaves_nothing_of_the_old_version` |
| `async def` | `test_reingest_as_another_content_type_replaces_the_document` |
| `async def` | `test_completed_async_ingests_release_per_document_locks` |
| `async def` | `test_partial_legacy_vectors_keep_text_readable` |
| `async def` | `test_prune_uses_the_document_encoder_for_code_and_text` |
| `async def` | `test_prune_explains_incompatible_restored_vectors` |

#### `test_ingest_estimate_response.py`

The ingest_context response contains the estimate of the compression advisor.

| Kind | Name |
|------|------|
| `def` | `_make_context` |
| `def` | `_make_skeleton` |
| `def` | `_make_estimate` |
| `async def` | `test_ingest_surfaces_reasoning_confidence_and_estimated_compressed` |
| `async def` | `test_ingest_small_doc_returns_note` |
| `def` | `test_hidden_boilerplate_hoisted_to_header_once` |

#### `test_ingestion_paths.py`

Every way to ingest a document keeps its facts, its file name and its link to the source.

| Kind | Name |
|------|------|
| `async def` | `call` |
| `def` | `context` |
| `def` | `active_text` |
| `async def` | `test_directory_and_batch_ingestion_record_facts` |
| `async def` | `test_an_update_replaces_the_facts` |
| `async def` | `test_files_with_unusual_names_are_ingested` |
| `def` | `test_the_id_of_a_path_is_valid_and_unique` |
| `async def` | `test_an_invalid_feed_name_is_rejected` |
| `async def` | `test_a_change_during_the_ingestion_is_reported` |
| `async def` | `test_windows_line_endings_are_not_a_change` |
| `async def` | `test_a_document_without_an_access_can_be_stale` |
| `async def` | `test_a_search_survives_the_replacement_of_a_document` |
| `async def` | `test_the_timeline_lists_an_access_once` |
| `async def` | `test_a_result_does_not_repeat_the_skeleton` |
| `async def` | `test_levels_and_rewrite_prompts_follow_the_order_of_the_text` |
| `async def` | `test_a_rewrite_prompt_needs_an_existing_document` |
| `async def` | `test_versions_are_numbered_and_measured` |
| `async def` | `test_a_feed_continues_after_a_document_that_fails` |

#### `test_installer_files.py`

The installer writes files that clients read and leaves everything else as it was.

| Kind | Name |
|------|------|
| `def` | `launcher` |
| `def` | `test_agents_file_keeps_text_around_the_section` |
| `def` | `test_section_of_earlier_releases_is_replaced_without_other_text` |
| `def` | `test_edited_section_without_markers_is_left_to_the_user` |
| `def` | `test_agents_section_names_existing_tools` |
| `def` | `test_changed_files_keep_other_entries_and_their_permissions` |
| `def` | `test_failed_write_leaves_the_file_intact` |
| `def` | `test_linked_configuration_stays_a_link` |
| `def` | `test_project_server_goes_to_the_file_claude_code_reads` |
| `def` | `test_uninstall_also_finds_the_earlier_project_file` |
| `def` | `test_vs_code_uses_its_own_key` |
| `def` | `test_vs_code_entry_of_earlier_releases_is_moved` |
| `def` | `test_project_code_cannot_replace_the_server` |
| `def` | `test_portable_entry_contains_no_machine_or_editor_specific_values` |
| `def` | `test_invalid_configuration_is_reported_and_kept` |
| `def` | `test_server_key_applies_to_installation` |
| `def` | `test_codex_output_explains_how_to_register_the_server` |
| `def` | `test_server_command_belongs_to_the_python_that_runs_the_installer` |
| `def` | `test_python_3_10_gets_no_option_that_it_does_not_know` |
| `def` | `test_agent_option_uses_the_given_file` |
| `def` | `test_agent_option_refuses_a_server_key` |
| `def` | `test_settings_of_the_user_survive_a_second_installation` |
| `def` | `test_uninstall_removes_the_entry_from_a_linked_file` |
| `def` | `_printed_config` |
| `def` | `test_printed_configuration_is_the_one_that_would_be_written` |
| `def` | `test_printed_configuration_for_codex_is_its_toml_entry` |

#### `test_integration_workflows.py`

Workflows across several features, with real components instead of mocks.

| Kind | Name |
|------|------|
| `class` | `TestBasicWorkflows` |
| `class` | `TestFileSyncWorkflows` |
| `class` | `TestVersionHistory` |
| `class` | `TestACEWorkflows` |
| `class` | `TestAFMWorkflows` |
| `class` | `TestBatchProcessingIntegration` |
| `class` | `TestCrossFeatureIntegration` |

#### `test_internal_document_ids.py`

The internal identifier of a document gives no access to it from another scope.

| Kind | Name |
|------|------|
| `def` | `_tools_with_a_document` |
| `def` | `_arguments` |
| `async def` | `test_a_tool_rejects_the_internal_id_of_another_scope` |
| `async def` | `test_the_internal_id_is_accepted_together_with_its_scope` |
| `async def` | `test_errors_name_a_missing_document_without_its_scope` |

#### `test_js_nested_brace_chunking.py`

JavaScript and TypeScript functions are extracted with their nested blocks.

| Kind | Name |
|------|------|
| `def` | `_cc` |
| `def` | `_body` |
| `def` | `test_nested_if_block_keeps_tail` |
| `def` | `test_object_literal_braces_preserved` |
| `def` | `test_brace_inside_string_does_not_close_early` |
| `def` | `test_brace_inside_comment_does_not_close_early` |
| `def` | `test_unbalanced_function_does_not_crash` |
| `def` | `test_two_top_level_functions_both_captured_full` |
| `def` | `test_simple_function_is_kept` |
| `def` | `test_regex_char_class_brace_not_structural` |
| `def` | `test_regex_looking_like_block_comment_not_dropped` |
| `def` | `test_return_regex_with_brace_not_truncated` |
| `def` | `test_division_not_misread_as_regex` |

#### `test_knowledge_compiler.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `reset_memory` |
| `def` | `_populate_memories` |
| `class` | `TestConceptArticle` |
| `class` | `TestKnowledgeCompiler` |
| `def` | `_files_below` |
| `def` | `test_every_category_gives_one_file_in_the_output_directory` |
| `def` | `test_categories_with_similar_names_get_separate_files` |

#### `test_knowledge_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `memory_context` |
| `async def` | `test_ingest_transcript_handler` |
| `async def` | `test_ingest_transcript_mode_decisions` |
| `async def` | `test_ingest_transcript_empty_text_rejected` |
| `async def` | `test_ingest_transcript_invalid_mode_rejected` |
| `async def` | `test_ingest_transcript_with_scoping` |
| `async def` | `test_compile_knowledge_handler` |
| `async def` | `test_compile_knowledge_empty` |
| `async def` | `test_compile_knowledge_write_files` |
| `async def` | `test_compile_knowledge_rejects_traversal_output_dir` |
| `async def` | `test_get_knowledge_index_handler` |
| `async def` | `test_lint_knowledge_handler` |
| `async def` | `test_lint_knowledge_does_not_block_other_requests` |
| `async def` | `test_lint_knowledge_invalid_stale_days` |
| `async def` | `test_search_memory_index_handler` |
| `async def` | `test_search_memory_index_no_match` |
| `async def` | `test_search_memory_index_requires_query` |
| `async def` | `test_knowledge_tools_registered_in_router` |

#### `test_knowledge_lint.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `reset_memory` |
| `def` | `_utc_iso` |
| `def` | `_make_memory` |
| `class` | `TestLintFinding` |
| `class` | `TestLintReport` |
| `class` | `TestStaleCheck` |
| `class` | `TestDuplicateCheck` |
| `class` | `TestContradictionCheck` |
| `class` | `TestACEDecayCheck` |
| `class` | `TestOrphanCheck` |
| `class` | `TestLintFromAPI` |
| `def` | `test_two_prohibitions_do_not_contradict_each_other` |

#### `test_kubernetes_manifests.py`

The Kubernetes manifests run a server that MCP clients can use, and keep its data.

| Kind | Name |
|------|------|
| `def` | `load` |
| `def` | `settings` |
| `def` | `pod` |
| `def` | `container` |
| `def` | `test_every_setting_is_read` |
| `def` | `test_pods_serve_mcp_and_health_on_the_ports_that_are_published` |
| `def` | `test_the_token_comes_from_a_secret_that_applying_never_overwrites` |
| `def` | `test_exactly_one_pod_owns_the_persistent_data` |
| `def` | `test_node_maintenance_is_not_blocked` |
| `def` | `test_the_network_policy_names_every_source` |
| `def` | `test_kustomization_applies_everything_that_any_cluster_accepts` |
| `def` | `alert_rules` |
| `def` | `test_alerts_use_metrics_that_exist` |
| `def` | `test_alerts_link_to_instructions_that_exist` |
| `def` | `test_manifests_make_no_promises_about_savings` |
| `def` | `test_prometheus_reads_the_metrics_of_the_pod_once` |

#### `test_lazy_docs_and_runtime_defaults.py`

Download of the documentation, working directories, HTTP defaults and cache cleanup.

| Kind | Name |
|------|------|
| `def` | `test_docs_handlers_cold_import_zero_network_and_fast` |
| `class` | `_FakeUrllibResponse` |
| `async def` | `test_docs_handlers_lazy_fetch_single_flight_and_ttl_cache` |
| `async def` | `test_docs_handlers_transient_failure_backoff_and_retry` |
| `async def` | `test_docs_handlers_local_fast_path_and_bounded_read` |
| `def` | `test_read_bounded_bytes_rejects_zero_arg_read_without_unbounded_fallback` |
| `async def` | `test_upstream_client_passes_cwd_to_stdio_server_parameters` |
| `async def` | `test_upstream_client_real_subprocess_cwd_smoke` |
| `def` | `test_proxy_cli_exposes_upstream_cwd` |
| `def` | `test_proxy_cli_forwards_upstream_cwd_to_stdio_params` |
| `def` | `test_http_server_default_host_is_localhost` |
| `async def` | `test_http_metrics_bearer_auth_matrix` |
| `def` | `test_dockerfile_pins_external_images_and_sets_http_host` |
| `def` | `test_dependabot_keeps_the_python_version_of_the_image` |
| `def` | `test_embedding_cache_del_does_not_swallow_base_exceptions` |
| `def` | `test_embedding_cache_del_handles_os_error_cleanly` |

#### `test_lifecycle_service.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_lifecycle_startup_invokes_load_steps_in_order` |
| `def` | `test_lifecycle_shutdown_calls_save_and_never_suppresses_exceptions` |

#### `test_manage_context.py`

Tests for manage_context, and for redaction and scope isolation in TeeStore.

| Kind | Name |
|------|------|
| `class` | `TestTeeStoreSecurityAndTokens` |
| `class` | `TestContextVisibilityManager` |
| `class` | `TestManageContextMCPTool` |
| `class` | `TestScopesAndPersistence` |
| `def` | `test_mixed_manage_rollback_on_tee_persist_failure` |

#### `test_mcp_chain_imports_without_torch.py`

The MCP handlers work without torch.

| Kind | Name |
|------|------|
| `def` | `_run` |
| `def` | `test_the_block_itself_works` |
| `def` | `test_adaptive_rate_allocator_imports_without_torch` |
| `def` | `test_the_mcp_handler_chain_imports_without_torch` |
| `def` | `test_the_server_context_builds_without_torch` |
| `def` | `test_the_allocator_works_without_torch` |
| `def` | `test_the_symbol_still_resolves_without_torch_and_says_which_path` |

#### `test_mcp_context_surfaces.py`

Tests for the prompts and resources of the MCP server.

| Kind | Name |
|------|------|
| `class` | `Tooling` |
| `def` | `test_get_prompt_returns_prompt_messages` |
| `def` | `test_list_prompts_returns_supported_prompt_names` |
| `def` | `test_list_resources_includes_catalog_and_status` |
| `def` | `test_list_resource_templates_includes_tool_help` |
| `async def` | `test_read_resource_returns_tool_catalog_json` |
| `async def` | `test_read_resource_returns_tool_help_template_payload` |
| `async def` | `test_read_resource_returns_installation_status` |
| `async def` | `test_read_resource_returns_install_modes_with_guided_setup_command` |

#### `test_mcp_contracts_extended.py`

The schemas and responses of MCP tools keep the fields that clients use.

| Kind | Name |
|------|------|
| `def` | `_make_mock_skeleton` |
| `def` | `test_core_stable_schema_contracts_cover_expected_fields` |
| `def` | `test_file_sync_tools_accept_scope_fields` |
| `def` | `test_secondary_document_tools_accept_scope_fields` |
| `def` | `test_model_optimization_tools_expose_expected_contracts` |
| `async def` | `test_ingest_runtime_output_matches_canonical_contract` |
| `async def` | `test_read_and_search_runtime_outputs_match_canonical_contracts` |

#### `test_mcp_http.py`

MCP over HTTP: access with a token, local files, and concurrent requests.

| Kind | Name |
|------|------|
| `def` | `http_env` |
| `async def` | `running_endpoint` |
| `async def` | `test_a_standard_client_with_the_token_can_call_tools` |
| `async def` | `test_requests_are_logged_by_the_handlers_of_the_process` |
| `async def` | `test_requests_without_the_token_are_refused` |
| `async def` | `test_a_call_needs_no_earlier_session` |
| `async def` | `test_browser_oversized_and_misdirected_requests_are_refused` |
| `def` | `test_stdio_stays_the_default` |
| `def` | `test_http_defaults_are_local_and_the_token_stays_out_of_logs` |
| `def` | `test_unsafe_or_mistyped_settings_stop_the_server` |
| `def` | `test_remote_callers_reach_no_local_files_by_default` |
| `async def` | `test_every_tool_that_takes_a_path_refuses_it` |
| `async def` | `test_the_server_keeps_answering_while_a_document_is_ingested` |

#### `test_mcp_packaging.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_distribution_keeps_the_mit_notice_and_current_terms` |
| `def` | `test_version_specific_grant_preserves_standard_busl_terms` |
| `def` | `test_source_only_version_matches_project_and_follows_last_mit_release` |
| `def` | `test_package_and_log_version_follow_the_installed_distribution` |
| `def` | `test_module_installer_updates_the_requested_config` |
| `def` | `test_onnx_installs_include_the_export_backend` |
| `def` | `test_pyproject_declares_mcp_console_scripts` |
| `def` | `test_claude_desktop_config_example_uses_token_saver_command` |
| `def` | `test_claude_code_config_example_uses_token_saver_command` |
| `def` | `test_merge_mcp_server_adds_token_saver_entry` |
| `def` | `test_remove_mcp_server_preserves_other_servers` |
| `def` | `test_remove_mcp_server_cleans_empty_mcp_servers_block` |
| `def` | `test_install_mcp_writes_token_saver_entry` |
| `def` | `test_uninstall_mcp_removes_token_saver_and_preserves_other_servers` |
| `def` | `test_project_config_is_in_the_project_root` |
| `def` | `test_render_mcp_config_returns_full_mcp_payload` |
| `def` | `test_render_mcp_config_supports_custom_server_key` |
| `def` | `test_render_mcp_config_portable_contains_no_paths` |
| `def` | `test_install_project_mcp_writes_repo_scoped_config` |
| `def` | `test_uninstall_project_mcp_deletes_empty_config_file` |
| `def` | `test_install_project_mcp_preserves_existing_servers` |
| `def` | `test_install_portable_project_mcp_preserves_existing_servers` |
| `def` | `test_inspect_mcp_installation_reports_missing_configs` |
| `def` | `test_inspect_mcp_installation_reports_portable_project_config` |
| `def` | `test_inspect_mcp_installation_reports_desktop_config` |
| `def` | `test_resolve_project_root_for_cli_defaults_to_cwd` |
| `def` | `test_recommend_setup_target_prefers_portable_project_for_repo_like_directory` |
| `def` | `test_recommend_setup_target_defaults_to_desktop_for_plain_directory` |
| `def` | `test_build_status_report_recommends_follow_up_command` |

#### `test_mcp_registry.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_registry_is_the_schema_and_handler_join` |
| `def` | `test_setup_is_a_projection_of_registry_and_profiles_are_unchanged` |
| `def` | `test_execution_metadata_has_typed_policy_homes_and_independent_flags` |
| `def` | `test_every_handler_proxy_resolves_to_a_real_module_attribute` |
| `def` | `test_registry_build_rejects_an_unresolved_handler` |
| `async def` | `test_registry_handler_proxy_observes_runtime_handler_patches` |
| `async def` | `test_get_multi_level_skeleton_routes_to_the_live_handler` |
| `def` | `test_registry_build_rejects_non_coroutine_handler` |
| `def` | `test_registered_tool_rejects_non_callable_handler` |
| `def` | `test_registered_tool_rejects_non_coroutine_handler` |
| `def` | `test_every_tool_states_whether_it_changes_data` |
| `def` | `test_clients_receive_the_effects_of_every_tool` |
| `def` | `test_models_named_in_tool_descriptions_have_a_profile` |
| `def` | `test_effect_lists_contain_only_registered_tools` |
| `def` | `test_clearing_the_history_is_marked_as_destructive` |

#### `test_mcp_resources_protocol.py`

Every resource the server lists can be read through the protocol.

| Kind | Name |
|------|------|
| `def` | `contents` |
| `def` | `test_listed_resources_are_readable` |
| `def` | `test_resource_template_is_readable` |

#### `test_mcp_routing.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `TestSetupMCPTools` |
| `class` | `TestRouteToolCall` |
| `class` | `TestRouterIntegrity` |
| `def` | `test_schemas_list_the_scope_fields` |

#### `test_mcp_scope_properties.py`

Every MCP tool schema lists the properties that select a scope.

| Kind | Name |
|------|------|
| `def` | `_tool_properties` |
| `def` | `test_ace_tools_have_scope_properties` |
| `def` | `test_prompt_tools_have_scope_properties` |
| `def` | `test_model_tools_have_scope_properties` |
| `def` | `test_experiment_tools_have_scope_properties` |

#### `test_mcp_tooling_gateway.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_gateway_reexports_supported_profiles` |
| `def` | `test_gateway_resolve_profile_falls_back_to_full` |
| `async def` | `test_gateway_route_tool_call_delegates` |
| `def` | `test_gateway_remembers_the_selected_profile` |

#### `test_media_metadata.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_detect_media_kind_recognizes_supported_types` |
| `def` | `test_inspect_media_path_reports_file_metadata` |
| `def` | `test_inspect_media_path_requires_existing_file` |
| `def` | `test_summarize_payload_bytes_counts_text_and_binary` |

#### `test_memory_contracts.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_memory_tools_are_registered_in_mcp_core` |
| `def` | `test_knowledge_tools_are_registered_in_mcp_core` |
| `async def` | `test_memory_tools_have_help_entries` |
| `async def` | `test_router_dispatches_memory_tools` |
| `async def` | `test_router_dispatches_knowledge_tools` |

#### `test_memory_golden_profiles.py`

Memory profiles compared with stored results.

| Kind | Name |
|------|------|
| `def` | `test_profile_output_shape_is_stable` |

#### `test_memory_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `memory_context` |
| `async def` | `test_add_search_list_and_delete_memory` |
| `async def` | `test_summarize_and_profile_handlers` |
| `async def` | `test_a_memory_with_invalid_metadata_is_not_stored` |

#### `test_memory_optimization.py`

Tests for the ONNX and TF-IDF embeddings, the embedding cache and the choice of a tier.

| Kind | Name |
|------|------|
| `class` | `TestONNXEmbeddings` |
| `class` | `TestTFIDFEmbeddings` |
| `class` | `TestLRUEmbeddingCache` |
| `class` | `TestEmbeddingTierSwitching` |

#### `test_memory_service.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_add_list_search_and_delete_memory` |
| `def` | `test_scope_isolation_matches_phase_one_tenancy_rules` |
| `def` | `test_user_summary_and_profile_are_derived_from_explicit_memories` |
| `def` | `test_search_finds_words_in_any_script` |
| `def` | `test_search_scores_of_english_text_are_stable` |

#### `test_meta_tokens.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `make_compressor` |
| `class` | `TestFindRepeatedSubsequences` |
| `class` | `TestRankBySavings` |
| `class` | `TestCompress` |
| `class` | `TestDecompress` |
| `class` | `TestMetaTokenEntry` |

#### `test_metrics.py`

Tests for the Prometheus metrics and for the collector without prometheus_client.

| Kind | Name |
|------|------|
| `def` | `metrics` |
| `class` | `TestBasicMetrics` |
| `class` | `TestCardinalityControl` |
| `class` | `TestSingleton` |
| `class` | `TestPrometheusOutput` |
| `class` | `TestGracefulDegradation` |
| `class` | `TestReset` |
| `class` | `TestEdgeCases` |

#### `test_mig_lambda_routing.py`

The selection of skeleton nodes uses the redundancy weight of MIGScorer (COMI).

| Kind | Name |
|------|------|
| `def` | `_build_compressor_with_doc` |
| `class` | `TestPresetExposesLambdaRedundancy` |
| `class` | `TestGenerateSkeletonUsesMigLambdaOnQuery` |
| `class` | `TestA2VectorizedPathPreserved` |

#### `test_mig_scoring.py`

Tests for the scores by marginal information gain (COMI, arXiv 2602.01719).

| Kind | Name |
|------|------|
| `class` | `TestMIGConfig` |
| `class` | `TestMIGScorer` |
| `class` | `TestTokenRefinerMIG` |
| `def` | `test_zero_vectors_in_mig_do_not_trigger_uniform_fallback` |
| `def` | `test_short_words_with_a_meaning_survive_without_a_query` |

#### `test_migrate_pickle.py`

Pickle storage files are converted to the current format.

| Kind | Name |
|------|------|
| `def` | `storage` |
| `def` | `_document` |
| `def` | `_run` |
| `def` | `test_converts_documents_graphs_and_dialogues` |
| `def` | `test_keeps_a_newer_document` |
| `class` | `_Payload` |
| `def` | `test_rejects_other_classes_and_keeps_the_file` |
| `def` | `test_dry_run_changes_nothing` |

#### `test_mmr_vectorization_equivalence.py`

The vectorized MMR selection returns the same nodes in the same order as a simple loop.

| Kind | Name |
|------|------|
| `def` | `_reference_select_skeleton_nodes` |
| `class` | `_FakeModel` |
| `def` | `_make_nodes` |
| `def` | `_random_unit` |
| `def` | `_build_compressor` |
| `def` | `_params` |
| `class` | `TestMMRSelectionEquivalence` |
| `class` | `TestMMRSpeedup` |

#### `test_model_accounting_hypothesis.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_cost_savings_match_the_token_counts` |

#### `test_model_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `async def` | `test_get_provider_profile_handler` |
| `async def` | `test_estimate_model_cost_handler` |
| `async def` | `test_optimize_for_model_handler` |
| `async def` | `test_assess_cache_compatibility_handler` |
| `async def` | `test_capture_cache_telemetry_handler_warns_on_expected_cache_miss` |
| `async def` | `test_capture_cache_telemetry_handler_emits_observability_payload` |
| `async def` | `test_capture_cache_telemetry_handler_validates_prompt_expectation` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_stale_expectation_warning` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_stale_sibling_coherence` |
| `async def` | `test_capture_cache_telemetry_handler_adds_diagnostic_with_actual_prefix` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_section_interleaving` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_cache_creation_churn` |
| `async def` | `test_diagnose_cache_miss_handler_requires_known_prompt_id` |
| `async def` | `test_capture_cache_telemetry_handler_records_session_metrics` |
| `async def` | `test_capture_cache_telemetry_handler_records_openai_session_cached_tokens` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_prefix_siblings` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_cache_health_degradation` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_prefix_integrity_on_cache_hit` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_prefix_drift_trend` |
| `async def` | `test_capture_cache_telemetry_handler_surfaces_cross_label_cache_skew` |

#### `test_model_optimizer.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_optimize_for_high_cost_model_biases_toward_compaction` |
| `def` | `test_optimize_for_large_context_model_can_keep_more_detail` |
| `def` | `test_optimize_for_model_includes_prompt_structure_guidance` |
| `def` | `test_optimize_for_codex_family_includes_routing_stickiness_guidance` |
| `def` | `test_optimize_for_model_includes_cache_threshold_guidance` |
| `def` | `test_advise_cache_threshold_reports_gap_when_below_minimum` |
| `def` | `test_build_prompt_cache_key_is_stable_for_same_inputs` |
| `def` | `test_summarize_provider_cache_usage_uses_provider_profile_costs` |

#### `test_multi_agent_setup.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `TestDetectAgentConfigPath` |
| `class` | `TestInstallAgentConfig` |
| `class` | `TestUninstallAgentConfig` |
| `class` | `TestInspectAllAgents` |
| `class` | `TestFormatAllAgentsReport` |
| `class` | `TestBuildAgentsMdSection` |

#### `test_multimodal_compressor.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `_DummyEncoder` |
| `class` | `_DummyManager` |
| `def` | `test_multimodal_node_defaults` |
| `def` | `test_ingest_search_get_content_and_summary` |
| `def` | `test_search_image_query_returns_empty_when_encoder_absent` |
| `def` | `_compressor` |
| `def` | `test_image_can_be_passed_as_a_path` |
| `def` | `test_projects_with_similar_ids_stay_separate` |
| `def` | `test_embeddings_of_different_sizes_are_not_compared` |
| `def` | `test_a_project_without_items_is_empty` |
| `class` | `TestMultimodalCompressor` |
| `class` | `TestMultimodalCompressor_boost4` |

#### `test_multimodal_handlers.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `FakeMultimodalService` |
| `async def` | `test_ingest_multimodal_uses_scoped_doc_id_and_returns_visible_doc_id` |
| `async def` | `test_search_multimodal_returns_visible_doc_id` |
| `async def` | `test_search_multimodal_requires_image_path_for_image_queries` |

#### `test_multimodal_ingestion.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_build_multimodal_request_normalizes_supported_payloads` |
| `def` | `test_text_documents_keep_their_titles_without_images` |
| `def` | `test_build_multimodal_request_rejects_video_payloads` |
| `def` | `test_build_multimodal_request_requires_audio_transcripts` |
| `def` | `test_build_multimodal_request_requires_supported_content` |
| `def` | `test_estimate_multimodal_payload_bytes_counts_binary_and_text` |
| `def` | `_texts` |
| `def` | `test_a_new_version_replaces_every_part_of_the_document` |
| `def` | `test_the_store_removes_the_document_that_was_ingested_first` |

#### `test_node_identity.py`

Tests for the functions that parse node identifiers.

| Kind | Name |
|------|------|
| `def` | `test_extract_file_id_from_text_node_suffix` |
| `def` | `test_extract_file_id_from_code_node` |
| `def` | `test_extract_file_id_ignores_non_index_n_segments` |
| `def` | `test_collect_file_ids_supports_mixed_node_formats` |

#### `test_nonlatin_and_code_entity_edgecases.py`

Summaries and key entities for non-Latin text and for code.

| Kind | Name |
|------|------|
| `def` | `_c` |
| `def` | `test_nonlatin_summary_strips_markdown_heading` |
| `def` | `test_latin_summary_still_strips_heading` |
| `def` | `test_summary_strips_blockquote_markers` |
| `def` | `test_summary_keeps_midline_greater_than_comparison` |
| `def` | `test_punctuation_only_fragment_still_skipped` |
| `def` | `test_extractive_anchor_keeps_nonlatin_sentence` |
| `def` | `test_mid_content_heading_marker_stripped_all_langs` |
| `def` | `test_hash_not_at_line_start_preserved` |
| `def` | `test_code_syntax_entity_recovers_clean_identifier` |
| `def` | `test_legit_entities_with_dots_slashes_underscores_preserved` |
| `def` | `test_apostrophe_entity_not_truncated` |
| `def` | `test_cjk_summary_selects_first_sentence_not_whole_paragraph` |
| `def` | `test_japanese_summary_selects_first_sentence` |
| `def` | `test_fullwidth_question_exclamation_terminators_split` |
| `def` | `test_cjk_split_keeps_latin_first_sentence` |
| `def` | `test_extractive_anchor_respects_cjk_sentence_boundary` |

#### `test_observability.py`

Tests for tracing with OpenTelemetry.

| Kind | Name |
|------|------|
| `async def` | `_read` |
| `def` | `reset_singleton` |
| `def` | `mock_tracer` |
| `def` | `observability_enabled` |
| `def` | `recording_observability` |
| `def` | `observability_disabled` |
| `class` | `TestBasicTracing` |
| `class` | `TestAsyncContextPropagation` |
| `class` | `TestExceptionHandling` |
| `class` | `TestTraceContext` |
| `class` | `TestConfiguration` |
| `class` | `TestOTLPExport` |
| `class` | `TestGracefulDegradation` |
| `class` | `TestNoOpSpan` |
| `class` | `TestAdvancedFeatures` |
| `class` | `TestIntegration` |
| `class` | `TestPerformance` |
| `class` | `_FakeTracker` |
| `class` | `_FakeReplay` |
| `class` | `_FakeTemporal` |
| `class` | `_FakeCompressor` |
| `def` | `memory_context` |
| `def` | `connector_context` |
| `def` | `reset_bundle_registry` |
| `def` | `_observe_mock` |
| `async def` | `test_memory_handlers_emit_trace` |
| `async def` | `test_connector_handlers_emit_trace` |
| `async def` | `test_bundle_handlers_emit_trace` |
| `async def` | `test_model_handlers_emit_trace` |
| `class` | `TestObservability` |
| `class` | `TestMetrics` |
| `class` | `TestHealth` |
| `class` | `TestObservability_boost4b` |
| `class` | `TestStructuredLogging` |
| `class` | `TestHealth_boost4b` |

#### `test_observability_contracts.py`

Metrics and warnings that the handlers record.

| Kind | Name |
|------|------|
| `def` | `_make_ingest_context` |
| `async def` | `test_handle_ingest_logs_metrics_warning_on_metrics_failure` |
| `async def` | `test_handle_ingest_logs_persistence_error_but_returns_success` |
| `async def` | `test_handle_search_semantic_logs_access_tracking_warning` |
| `def` | `test_observability_defaults_to_local_only_export_in_development` |
| `def` | `test_an_exception_is_recorded_once` |

#### `test_onnx_torch_free_path.py`

The ONNX embedder works without torch and returns the same vectors.

| Kind | Name |
|------|------|
| `def` | `_model_is_cached` |
| `class` | `_StubSession` |
| `class` | `_StubTokenizer` |
| `def` | `_manager_with_stubs` |
| `def` | `test_raw_path_honours_the_per_model_pooling_selector` |
| `def` | `test_token_type_ids_are_sent_only_when_the_session_declares_them` |
| `def` | `test_an_all_padding_row_does_not_become_nan` |
| `def` | `test_a_cold_model_routes_to_the_export_path` |
| `def` | `test_a_real_encode_does_not_load_torch` |

#### `test_opencode_support.py`

Models, cache strategies, prices and the benchmark provider for OpenCode.

| Kind | Name |
|------|------|
| `class` | `TestModelDatabase` |
| `class` | `TestCacheStrategyAdvisor` |
| `class` | `TestPricing` |
| `class` | `TestBenchmarkProvider` |
| `class` | `TestMCPCacheStrategyTool` |

#### `test_outbound_address_policy.py`

fetch_url connects only to public addresses.

| Kind | Name |
|------|------|
| `async def` | `test_fetch_denies_every_nonpublic_dns_answer` |
| `async def` | `test_fetch_public_control_keeps_host_sni_and_pinning` |
| `async def` | `test_site_local_only_dns_answer_never_reaches_transport` |

#### `test_output_determinism.py`

The output does not depend on the hash seed of the process.

| Kind | Name |
|------|------|
| `def` | `test_extract_key_entities_first_occurrence_deterministic` |
| `def` | `test_extract_key_entities_dedup_preserves_order` |
| `def` | `test_skeleton_deterministic_same_process` |
| `def` | `_run_worker` |
| `def` | `test_skeleton_deterministic_across_hashseed` |

#### `test_package_layout.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_semantic_modulator_package_exposes_version` |
| `def` | `test_mcp_registry_wrapper_matches_legacy_setup` |
| `async def` | `test_mcp_router_wrapper_exposes_route_tool_call` |
| `def` | `test_bootstrap_wrapper_exposes_server_factory` |
| `def` | `test_server_uses_the_tooling_gateway` |

#### `test_pagerank_numpy_fallback.py`

PageRank works without SciPy, which the Docker image does not contain.

| Kind | Name |
|------|------|
| `def` | `test_pagerank_numpy_small_graph` |
| `def` | `test_compute_pagerank_falls_back_when_scipy_missing` |
| `def` | `test_compute_pagerank_uses_networkx_when_available` |

#### `test_parity_characterization.py`

Results of the main MCP tools for a small document.

| Kind | Name |
|------|------|
| `async def` | `test_core_compression_flow_characterization` |
| `async def` | `test_query_guided_read_uses_baseline_cache_prefix` |

#### `test_parity_e2e.py`

A workflow across memory, prompts, experiments, connectors and models.

| Kind | Name |
|------|------|
| `def` | `platform_context` |
| `async def` | `test_platform_workflow_spans_memory_prompt_experiment_connector_and_model` |
| `async def` | `test_workspace_scopes_isolate_memory_and_connector_outputs` |

#### `test_path_patterns.py`

Include and exclude patterns apply to paths inside the scanned directory.

| Kind | Name |
|------|------|
| `def` | `test_matches` |
| `def` | `test_many_wildcards_are_matched_quickly` |
| `def` | `_tree` |
| `def` | `test_excluded_directories_are_not_entered` |
| `def` | `test_ingest_directory_leaves_out_dependencies_by_default` |
| `def` | `test_schema_lists_the_exclusions_that_apply` |
| `def` | `test_source_files_of_a_directory_with_special_characters_in_its_name` |

#### `test_path_validator.py`

Tests for PathValidator, which prevents path traversal (CWE-22).

| Kind | Name |
|------|------|
| `def` | `temp_project_dir` |
| `def` | `validator_with_temp_dir` |
| `class` | `TestPathTraversalPrevention` |
| `class` | `TestAbsolutePathValidation` |
| `class` | `TestSymlinkResolution` |
| `class` | `TestRelativePathHandling` |
| `class` | `TestInputValidation` |
| `class` | `TestDefaultBehavior` |
| `class` | `TestHelperMethods` |
| `class` | `TestMultipleAllowedDirectories` |
| `class` | `TestIntegration` |
| `class` | `TestValidateS3Bucket` |
| `def` | `test_a_symbolic_link_can_be_an_allowed_directory` |

#### `test_performance.py`

Throughput, latency, memory use, cache effectiveness and bursts of requests.

| Kind | Name |
|------|------|
| `class` | `TestThroughputPerformance` |
| `class` | `TestLatencyPerformance` |
| `class` | `TestMemoryUsagePerformance` |
| `class` | `TestCacheEffectiveness` |
| `class` | `TestBurstCapacity` |

#### `test_persistence.py`

Storage without ChromaDB, with a mocked ChromaDB client, and with damaged or old files.

| Kind | Name |
|------|------|
| `class` | `TestSaveGraphDataSafe` |
| `class` | `TestLoadGraphDataSafe` |
| `class` | `TestChromaDBPaths` |
| `class` | `TestAfmHistory` |
| `class` | `TestClearAll` |
| `class` | `TestChromaDBInitFailure` |
| `class` | `TestPersistenceChromaDB` |
| `class` | `TestPersistenceLoadGraphSafe` |
| `class` | `TestPersistenceAFMHistory` |
| `class` | `TestPersistenceLoadDocJSON` |
| `class` | `TestPersistence` |
| `def` | `test_lists_of_documents_and_sessions_are_sorted` |

#### `test_persistence_chroma.py`

Documents in ChromaDB keep the same data as in JSON files, and both storages work side by side.

| Kind | Name |
|------|------|
| `def` | `_document` |
| `def` | `_json_manager` |
| `def` | `test_a_document_has_the_same_content_in_both_storages` |
| `def` | `test_a_document_can_have_more_nodes_than_one_batch_of_chromadb` |
| `def` | `test_json_documents_stay_available_after_chromadb_is_installed` |
| `def` | `test_the_newer_version_is_used_after_chromadb_was_not_installed_for_a_time` |
| `def` | `test_documents_of_earlier_versions_can_be_loaded` |
| `def` | `test_deleted_text_is_removed_from_the_database_file` |
| `def` | `_index_folders` |
| `def` | `test_replaced_and_deleted_documents_leave_no_index_folder` |
| `def` | `test_index_folders_of_earlier_versions_are_removed` |
| `def` | `test_index_folders_are_kept_if_their_names_have_an_unknown_meaning` |

#### `test_persistence_orchestration_service.py`

The persistence service restores stored documents and file sync records at start.

| Kind | Name |
|------|------|
| `def` | `test_load_file_sync_metadata_imports_when_present` |
| `def` | `test_save_file_sync_metadata_warns_when_not_saved` |
| `def` | `_stored_documents` |
| `def` | `_load` |
| `def` | `test_stored_documents_are_available_after_a_restart` |
| `def` | `test_a_damaged_document_does_not_prevent_the_start` |

#### `test_persistence_recovery.py`

Tests for the persistence of documents, AFM history and file synchronization metadata.

| Kind | Name |
|------|------|
| `def` | `temp_storage_dir` |
| `def` | `persistence_manager` |
| `def` | `sample_document_data` |
| `class` | `TestDocumentPersistence` |
| `class` | `TestAFMHistoryPersistence` |
| `class` | `TestFileSyncMetadataPersistence` |
| `class` | `TestErrorHandlingAndRecovery` |
| `class` | `TestConcurrentAccess` |
| `class` | `TestStorageStatsAndUtilities` |
| `class` | `TestAtomicWriteCreatesParentDirectories` |
| `def` | `test_saving_a_session_without_vectors_removes_the_earlier_ones` |

#### `test_personalization.py`

User profiles that are built from stored memories.

| Kind | Name |
|------|------|
| `def` | `test_build_user_profile_extracts_preferences_and_topics` |
| `def` | `test_summarize_user_memories_returns_compact_summary_view` |
| `def` | `test_rejected_things_are_not_listed_as_preferred` |

#### `test_prepare_raw_chunks.py`

JSON arrays, JSON Lines and CSV are split into records. Other text goes to the text chunker.

| Kind | Name |
|------|------|
| `def` | `_bare_compressor` |
| `def` | `test_json_array_uses_record_chunking_not_text_chunker` |
| `def` | `test_prose_falls_through_to_text_chunker` |
| `def` | `test_json_array_kind_but_unsplittable_falls_back` |
| `def` | `test_jsonl_uses_record_chunking_not_text_chunker` |
| `def` | `test_jsonl_kind_but_unsplittable_falls_back` |
| `def` | `test_csv_uses_record_chunking_header_as_own_node` |
| `def` | `test_csv_multiline_quoted_falls_through` |
| `def` | `test_ingest_applies_chunk_target_before_embedding` |
| `def` | `test_custom_jsonl_group_budget_keeps_oversized_records_atomic` |

#### `test_presets_citations_and_streaming.py`

Citations, automatic ratio, validation hooks, presets, token thresholds and streaming.

| Kind | Name |
|------|------|
| `class` | `TestCitationTags` |
| `class` | `TestAutoRatioMCPExposure` |
| `class` | `TestInputValidationHooks` |
| `class` | `TestCompressionPresets` |
| `class` | `TestTokenThresholdMonitor` |
| `class` | `TestMemoryClassification` |
| `class` | `TestStreamingCompression` |
| `class` | `TestDiffAwareReingestion` |
| `class` | `TestMultimodalProduction` |
| `class` | `TestSCARTrainingPipeline` |
| `class` | `TestCrossDocumentDedup` |

#### `test_progress_service.py`

Text progress bars for token usage.

| Kind | Name |
|------|------|
| `def` | `test_progress_service_render_empty_bar` |
| `def` | `test_progress_service_render_warning_and_crit_states` |

#### `test_prompt_cache_audit.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_audit_prompt_cacheability_accepts_canonical_order` |
| `def` | `test_audit_prompt_cacheability_flags_out_of_order_query` |
| `def` | `test_audit_prompt_cacheability_flags_volatile_ids_in_stable_prefix` |
| `async def` | `test_audit_prompt_cacheability_handler_returns_structured_result` |
| `def` | `test_evaluate_prompt_stability_returns_prefix_fingerprint` |
| `def` | `test_evaluate_prompt_stability_flags_volatile_content_for_enforcement` |

#### `test_prompt_cache_audit_contracts.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_prompt_cache_audit_tool_is_registered` |
| `async def` | `test_prompt_cache_audit_help_is_documented` |

#### `test_prompt_cache_validation.py`

Expected cache hits are recorded and compared with the usage that a provider reports.

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_record_expectation_marks_cache_friendly_prompt_as_expected_hit` |
| `def` | `test_validate_provider_response_warns_on_unexpected_cache_miss` |
| `def` | `test_invalidate_expectations_for_redeployed_label_marks_expectation_stale` |
| `def` | `test_validate_provider_response_reports_stale_expectation_details` |
| `def` | `test_validate_provider_response_reports_stale_colliding_sibling` |
| `def` | `test_validate_provider_response_reports_clean_sibling_coherence` |
| `def` | `test_validate_provider_response_reports_section_interleaving_drift` |
| `def` | `test_validate_provider_response_reports_semantic_equivalence_drift` |
| `def` | `test_validate_provider_response_reports_partial_cache_reuse_underperformance` |
| `def` | `test_validate_provider_response_reports_repeated_cache_creation_churn` |
| `def` | `test_validate_provider_response_reports_missing_expectation` |
| `def` | `test_record_session_telemetry_aggregates_cache_metrics` |
| `def` | `test_record_session_telemetry_uses_openai_cached_tokens_field` |
| `def` | `test_record_session_telemetry_uses_gemini_cached_content_token_count` |
| `def` | `test_record_session_telemetry_adds_degradation_warning_for_repeated_misses` |
| `def` | `test_record_expectation_tracks_cross_template_prefix_collisions` |
| `def` | `test_repeated_renders_of_one_template_are_no_collision` |
| `def` | `test_record_session_telemetry_establishes_label_cache_health_baseline` |
| `def` | `test_record_session_telemetry_flags_cache_health_degradation` |
| `def` | `test_record_session_telemetry_does_not_flag_small_cache_health_variance` |
| `def` | `test_validate_provider_response_reports_prefix_integrity_match` |
| `def` | `test_validate_provider_response_reports_prefix_integrity_drift_even_on_cache_hit` |
| `def` | `test_validate_provider_response_tracks_prefix_drift_frequency` |
| `def` | `test_record_session_telemetry_detects_cross_label_cache_skew_for_shared_prefix` |
| `def` | `test_record_session_telemetry_does_not_flag_cross_label_skew_for_different_prefixes` |
| `def` | `test_first_difference_is_the_position_in_the_prefix` |

#### `test_prompt_caching.py`

Responses are structured so that providers can cache the prompt prefix.

| Kind | Name |
|------|------|
| `class` | `TestACEBulletDisplayDict` |
| `class` | `TestACEContextDisplayDict` |
| `class` | `TestACEHandlersCacheOptimized` |
| `class` | `TestSkeletonQueryPlacement` |

#### `test_prompt_contracts.py`

The prompt registry tools are registered, documented in the help and routed to handlers.

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_prompt_tools_are_registered_in_mcp_core` |
| `async def` | `test_prompt_tools_have_help_entries` |
| `async def` | `test_router_dispatches_prompt_registry_tools` |

#### `test_prompt_handlers.py`

MCP handlers that create, update, deploy, compare, audit and render prompt templates.

| Kind | Name |
|------|------|
| `def` | `prompt_context` |
| `async def` | `test_create_and_list_prompt_templates` |
| `async def` | `test_update_deploy_get_and_compare_prompt_templates` |
| `async def` | `test_deploy_prompt_version_handler_reports_prefix_change` |
| `async def` | `test_deploy_prompt_version_handler_reports_prefix_collisions` |
| `async def` | `test_deploy_prompt_version_handler_rejects_unacknowledged_prefix_change` |
| `async def` | `test_audit_prompt_cacheability_handler_flags_ordering_issues` |
| `async def` | `test_render_prompt_template_handler_returns_stability_guard` |
| `async def` | `test_render_prompt_template_handler_can_enforce_stability` |
| `async def` | `test_render_prompt_template_handler_returns_rendered_sections` |

#### `test_prompt_registry.py`

Prompt templates: versions, deployment labels, comparison and rendering.

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_seeded_templates_exist_from_compression_presets` |
| `def` | `test_create_update_get_deploy_prompt_template` |
| `def` | `test_update_template_reports_authoring_stable_prefix_analysis` |
| `def` | `test_create_template_reports_initial_stable_prefix_analysis` |
| `def` | `test_compare_versions_returns_changed_fields_and_diff` |
| `def` | `test_compare_versions_identifies_volatile_only_changes` |
| `def` | `test_render_prompt_template_builds_cache_friendly_sections` |
| `def` | `test_render_prompt_template_rejects_missing_variables` |
| `def` | `test_render_keeps_braces_that_are_no_placeholder` |
| `def` | `test_render_refuses_a_format_that_creates_a_very_long_text` |
| `def` | `test_render_names_the_placeholders_without_a_value` |
| `def` | `test_deploy_version_reports_prefix_change_when_repointing_label` |
| `def` | `test_deploy_version_rejects_prefix_change_without_explicit_acknowledgement` |

#### `test_prompt_versioning_golden.py`

The comparison of two prompt versions has the expected fields and values.

| Kind | Name |
|------|------|
| `def` | `setup_function` |
| `def` | `test_prompt_version_comparison_has_stable_shape` |

#### `test_provider_profiles.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_get_provider_profile_returns_known_model` |
| `def` | `test_provider_profile_supports_alias_lookup` |
| `def` | `test_provider_profile_supports_gemini_3_alias_lookup` |
| `def` | `test_provider_profile_supports_codex_alias_lookup` |
| `def` | `test_provider_profile_exposes_cache_threshold_guidance` |
| `def` | `test_unknown_model_raises_value_error` |
| `def` | `test_list_provider_profiles_includes_multiple_providers` |
| `def` | `test_gemini_flash_is_cheaper_than_pro` |
| `def` | `test_gemini_auto_priced_between_pro_and_flash` |
| `def` | `test_gemini_flash_alias_resolves` |
| `def` | `test_gpt5_mini_cheaper_than_full` |
| `def` | `test_gpt41_mini_cheaper_than_full` |
| `def` | `test_mini_aliases_resolve` |
| `def` | `test_opus_4_7_is_registered` |
| `def` | `test_opus_4_7_aliases_resolve` |
| `def` | `test_opus_4_6_still_resolves_with_hyphen_alias` |
| `def` | `test_gpt_5_6_family_registered` |
| `def` | `test_gpt_5_6_alias_resolves_to_sol` |
| `def` | `test_minimum_cacheable_tokens_matches_verified_provider_docs` |
| `def` | `test_claude_mythos_5_minimum_cacheable_tokens_is_unverified_placeholder` |
| `def` | `test_gpt_5_5_instant_profile` |
| `def` | `test_both_price_tables_agree` |

#### `test_proxy_baseline.py`

Meta-tools, text compression and default options of the proxy.

| Kind | Name |
|------|------|
| `class` | `TestBaselineSchemaCompressor` |
| `class` | `TestBaselineResponseInterceptor` |
| `class` | `TestBaselineProxyServer` |

#### `test_proxy_cli.py`

The options of the proxy command and the savings that the proxy records.

| Kind | Name |
|------|------|
| `class` | `TestProxyCLIDryRun` |
| `class` | `TestProxySavingsTracking` |
| `class` | `TestProxySessionMetrics` |
| `class` | `TestInterceptionStatsProperties` |

#### `test_proxy_core.py`

Tests for ResponseInterceptor, SchemaCompressor, ToolIndex, ProxyServer and ProxyConfig.

| Kind | Name |
|------|------|
| `class` | `TestResponseInterceptor` |
| `class` | `TestToolIndex` |
| `class` | `TestSchemaCompressor` |
| `class` | `TestProxyConfig` |
| `class` | `TestProxyServer` |
| `def` | `test_the_tool_count_leaves_out_blocked_tools` |
| `def` | `test_a_call_through_invoke_tool_is_counted_once` |
| `def` | `test_savings_are_counted_in_tokens_and_not_estimated_from_characters` |
| `def` | `test_a_result_that_would_not_need_fewer_tokens_is_unchanged` |

#### `test_proxy_fidelity.py`

The proxy returns tool results unchanged in meaning and starts any upstream command.

| Kind | Name |
|------|------|
| `def` | `_expand` |
| `def` | `test_default_proxy_result_can_be_restored_exactly` |
| `def` | `test_json_stays_json_with_every_setting` |
| `def` | `test_word_removal_keeps_code_and_layout` |
| `def` | `test_repeated_phrases_round_trip_for_random_layouts` |
| `def` | `test_ordinary_text_with_a_rule_is_not_mistaken_for_a_dictionary` |
| `def` | `test_tool_list_without_schema_compression_hides_refused_tools` |
| `class` | `TestCommandLine` |
| `def` | `_call_through_proxy` |
| `def` | `test_proxy_forwards_environment_and_ends_slow_calls` |
| `def` | `test_calls_after_the_end_of_the_upstream_server_explain_the_problem` |
| `def` | `test_summary_covers_only_the_current_session` |

#### `test_proxy_read_guard.py`

File reads pass through the proxy unchanged, and the options of ProxyServer are applied.

| Kind | Name |
|------|------|
| `class` | `TestByteExactReadGuard` |
| `class` | `TestProxyServerOptions` |
| `class` | `TestProxyCliOptions` |
| `class` | `TestDualPathBoundaryAndCallToolResult` |

#### `test_pruning_decay_and_replay.py`

Optional compression features that work on embeddings, access times and past results.

| Kind | Name |
|------|------|
| `class` | `TestAttentionPruning` |
| `class` | `TestSemanticChunking` |
| `class` | `TestIntraDocDedup` |
| `class` | `TestContextDecay` |
| `class` | `TestFidelityScoring` |
| `class` | `TestMultiLevelSkeleton` |
| `class` | `TestQueryAdaptiveCompression` |
| `class` | `TestContextAdvisor` |
| `class` | `TestCompressionReplay` |
| `class` | `TestGenerativeRewrite` |
| `class` | `TestMcpToolsUseTheFeatures` |

#### `test_public_benchmark.py`

Thresholds for the public benchmark and the features it covers.

| Kind | Name |
|------|------|
| `class` | `TestDocumentCompression` |
| `class` | `TestMeasuredCompressionRatios` |
| `class` | `TestCLIOutputOptimizer` |
| `class` | `TestSchemaCompression` |
| `class` | `TestROICalculator` |
| `class` | `TestToolProfiles` |
| `class` | `TestFeatureImports` |

#### `test_quality_gate.py`

The graders in ``src/quality_gate.py`` accept correct skeletons and reject damaged ones.

| Kind | Name |
|------|------|
| `def` | `_sections` |
| `def` | `_build_correct_skeleton` |
| `class` | `TestAnswerabilityGrader` |
| `class` | `TestByteIdentityGrader` |
| `class` | `TestSourceOrderGrader` |
| `def` | `_make_compressor_with_raw_chunks` |
| `class` | `TestModulateRegionRoundtripGrader` |
| `class` | `TestGateItselfIsNotBroken` |
| `def` | `_probe_model_load` |
| `class` | `TestRealCompressorIntegration` |
| `class` | `TestRealCompressorSourceOrderEndToEnd` |
| `class` | `TestBidirectionalCompressorEvaluation` |

#### `test_quality_predictor.py`

Estimates of the quality of a compression, and the choice of a profile by minimum quality.

| Kind | Name |
|------|------|
| `def` | `make_predictor` |
| `class` | `TestPredictQuality` |
| `class` | `TestExtractEntities` |
| `class` | `TestComputeEntityRetention` |
| `class` | `TestComputeCoverage` |
| `class` | `TestSimulateCompression` |
| `class` | `TestPredictAllProfiles` |
| `class` | `TestAutoSelectProfile` |
| `def` | `test_coverage_ignores_punctuation_in_the_compressed_text` |

#### `test_query_adaptive_budget_floor.py`

A query does not reduce the skeleton below the requested ratio.

| Kind | Name |
|------|------|
| `def` | `_build_ten_topic_doc` |
| `def` | `_anchor_count` |
| `class` | `TestQueryAdaptiveBudgetNeverCollapsesBelowFloor` |

#### `test_query_guided_compression.py`

Skeletons for a query show the passages that match it.

| Kind | Name |
|------|------|
| `def` | `_extract_anchor_ids` |
| `def` | `test_read_skeleton_query_guided_adds_selection_metadata` |
| `def` | `test_query_guided_header_skeleton_count_matches_rendered_anchors` |
| `def` | `test_query_guided_anchors_include_top_semantic_hit` |
| `def` | `test_retrieve_evidence_detects_insufficient_query_signal` |
| `def` | `test_read_skeleton_evidence_aware_includes_status_and_skeleton` |

#### `test_rate_limiter.py`

Basic behavior of the rate limiter.

| Kind | Name |
|------|------|
| `class` | `TestRateLimiter` |

#### `test_rate_limiter_concurrency.py`

The configured rate holds for concurrent callers.

| Kind | Name |
|------|------|
| `def` | `test_concurrent_calls_wait_for_their_own_token` |
| `def` | `test_call_larger_than_the_burst_waits_and_completes` |
| `def` | `test_non_blocking_call_is_refused_while_others_wait` |
| `def` | `test_cancelled_call_returns_its_token` |
| `def` | `test_wall_clock_changes_do_not_matter` |
| `def` | `test_rates_come_from_the_environment` |
| `def` | `test_invalid_rate_names_the_setting` |

#### `test_read_path_confinement.py`

Tools that read caller-supplied paths must stay inside the allowed directories (CWE-22).

| Kind | Name |
|------|------|
| `def` | `allowed` |
| `def` | `context` |
| `def` | `_dataset_args` |
| `async def` | `test_create_dataset_reads_allowed_files` |
| `async def` | `test_create_dataset_rejects_outside_paths_without_revealing_existence` |
| `async def` | `test_create_dataset_caps_the_file_size` |
| `async def` | `test_create_dataset_fails_closed_without_a_validator` |
| `async def` | `test_detect_dead_code_scans_only_allowed_directories` |
| `async def` | `test_detect_dead_code_fails_closed_without_a_validator` |
| `async def` | `test_directory_scans_do_not_block_other_calls` |

#### `test_read_skeleton_auto_fidelity.py`

read_skeleton uses the adaptive skeleton ratio unless the caller sets one.

| Kind | Name |
|------|------|
| `def` | `_build_multi_node_doc` |
| `def` | `_count_anchor_nodes` |
| `def` | `_count_hidden_nodes` |
| `class` | `TestProductionReadSkeletonIsFaithful` |
| `class` | `TestExplicitAggressiveModePreserved` |
| `class` | `TestHiddenLineCarriesSummary` |
| `class` | `TestAdaptiveCurveHasNoCliff` |

#### `test_readme_and_public_guides.py`

The README and the guides describe the current interface.

| Kind | Name |
|------|------|
| `def` | `_read` |
| `def` | `test_github_displays_the_product_readme` |
| `def` | `test_readme_and_docs_index_link_to_existing_files` |
| `def` | `test_readme_mentions_multi_tenant_and_web_api_positioning` |
| `def` | `test_saas_multi_tenant_guide_exists_and_covers_scope_fields` |
| `def` | `test_workflow_orchestration_guide_exists_and_covers_core_sequences` |
| `def` | `test_gitignore_separates_workspaces_from_public_inputs` |
| `def` | `test_public_checkout_has_no_tracked_ignored_files` |

#### `test_regex_runtime.py`

Regular expressions take time proportional to their input, whatever it contains.

| Kind | Name |
|------|------|
| `def` | `_blob` |
| `def` | `_patterns` |
| `def` | `test_patterns_are_linear` |
| `def` | `test_large_unbroken_output_is_processed_quickly` |
| `def` | `test_paths_with_positions_are_kept` |
| `def` | `test_deeply_nested_json_is_returned_unchanged` |
| `def` | `test_json_structure_shows_booleans_as_json` |

#### `test_reingest_and_duplicate_handlers.py`

Re-ingestion of changed documents, search for duplicates, and the handlers that use them.

| Kind | Name |
|------|------|
| `class` | `TestComputeAdaptiveRatioValidation` |
| `class` | `TestComputeCostSavingsNegative` |
| `class` | `TestFindDuplicatesNullGuard` |
| `class` | `TestDiffReingestNullGuard` |
| `class` | `TestHandleIngestProtection` |
| `class` | `TestAtomicPersistence` |
| `class` | `TestNewMCPHandlers` |
| `class` | `TestToolRegistration` |
| `class` | `TestFindDuplicatesTimeout` |
| `class` | `TestFindDuplicatesTenantScoping` |
| `def` | `_batch_context` |
| `class` | `TestHandleBatchIngestTenantScoping` |
| `class` | `TestValidationHooksDestructive` |
| `class` | `TestMetricsWiring` |

#### `test_release_contract.py`

The deployment files use a fixed image digest. Nothing is pushed or applied to a cluster.

| Kind | Name |
|------|------|
| `def` | `test_manual_scripts_render_the_digest_before_any_apply` |
| `def` | `test_render_rejects_mutable_or_malformed_refs` |
| `def` | `test_render_requires_one_placeholder_and_a_digest` |

#### `test_reliability.py`

Timeouts, circuit breaker, retries and rate limits.

| Kind | Name |
|------|------|
| `async def` | `test_timeout_manager_successful_operation` |
| `async def` | `test_timeout_manager_timeout_exceeded` |
| `async def` | `test_timeout_manager_configured_timeout` |
| `async def` | `test_timeout_manager_explicit_timeout_override` |
| `async def` | `test_circuit_breaker_closed_state` |
| `async def` | `test_circuit_breaker_opens_after_threshold` |
| `async def` | `test_circuit_breaker_rejects_when_open` |
| `async def` | `test_circuit_breaker_half_open_after_timeout` |
| `async def` | `test_circuit_breaker_reopens_on_half_open_failure` |
| `async def` | `test_circuit_breaker_reset` |
| `async def` | `test_retry_policy_success_no_retry` |
| `async def` | `test_retry_policy_success_after_retries` |
| `async def` | `test_retry_policy_exhausted` |
| `async def` | `test_retry_policy_exponential_backoff` |
| `async def` | `test_retry_policy_non_retryable_exception` |
| `async def` | `test_rate_limiter_within_capacity` |
| `async def` | `test_rate_limiter_burst_capacity` |
| `async def` | `test_rate_limiter_refill` |
| `async def` | `test_rate_limiter_blocking_wait` |
| `async def` | `test_rate_limiter_non_blocking_reject` |
| `async def` | `test_rate_limiter_statistics` |
| `def` | `test_get_rate_limiter` |
| `def` | `test_get_rate_limiter_not_configured` |
| `def` | `test_configure_rate_limiter` |
| `async def` | `test_timeout_with_retry_integration` |
| `async def` | `test_circuit_breaker_with_retry_integration` |
| `async def` | `test_circuit_breaker_counts_consecutive_failures` |
| `async def` | `test_cancelled_trial_call_does_not_block_the_circuit_breaker` |

#### `test_rerank_wire.py`

The rerank stage sorts the candidates by the scores of the scorer and keeps them on errors.

| Kind | Name |
|------|------|
| `class` | `_Chunk` |
| `def` | `_bare` |
| `def` | `test_rerank_pool_reorders_by_injected_scorer` |
| `def` | `test_rerank_pool_is_fail_safe_on_scorer_error` |
| `def` | `test_rerank_pool_single_candidate_is_noop` |

#### `test_reranker_gate.py`

The rerank stage and the condition under which it runs.

| Kind | Name |
|------|------|
| `def` | `_run` |
| `def` | `_ids` |
| `def` | `test_disabled_is_noop` |
| `def` | `test_fewer_than_two_candidates_is_noop` |
| `def` | `test_empty_query_is_noop` |
| `def` | `test_reorders_by_rerank_score` |
| `def` | `test_pool_truncation_keeps_tail_in_place` |
| `def` | `test_confidence_skip_fires_on_separated_top1` |
| `def` | `test_confidence_skip_does_not_fire_on_close_scores` |
| `def` | `test_scorer_wrong_length_fails_safe` |
| `def` | `test_scorer_receives_query_and_texts` |
| `def` | `test_ties_preserve_retrieval_order` |

#### `test_resource_handlers.py`

Resource health, environment diagnostics, progress bars and the should_compress tool.

| Kind | Name |
|------|------|
| `def` | `mock_context` |
| `def` | `mock_context_with_validator` |
| `def` | `get_context_for_tempfile` |
| `class` | `TestCreateProgressBar` |
| `class` | `TestHandleCheckResourceHealth` |
| `class` | `TestHandleCheckEnvironment` |
| `class` | `TestHandleShouldCompress` |
| `class` | `TestIsBinaryContent` |
| `class` | `TestBinaryFileDetection` |

#### `test_resource_manager.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_document_limit_checks_and_register_unregister` |
| `def` | `test_check_then_register_race_over_admits_past_the_storage_limit` |
| `def` | `test_reserve_document_closes_the_admission_race` |
| `def` | `test_reserve_document_thread_race_admits_only_one` |
| `async def` | `test_reserve_document_async_race_admits_only_one` |
| `def` | `test_reserve_document_release_on_failure_frees_the_slot` |
| `def` | `test_health_summary_stats_and_cleanup_recommendation` |
| `def` | `test_memory_health_paths_with_monkeypatched_psutil` |
| `async def` | `test_async_wrappers_delegate` |
| `def` | `_make_mock_context` |
| `class` | `TestResourceManager` |
| `class` | `TestResourceHandlers` |
| `class` | `TestResourceHandlersDiagnostics` |

#### `test_resource_reservation_contract.py`

Resources are reserved before a document is ingested, so that requests cannot exceed a limit.

| Kind | Name |
|------|------|
| `def` | `test_reserve_commit_release_lifecycle` |
| `def` | `test_reserve_release_lifecycle` |
| `def` | `test_concurrent_reservations_cannot_exceed_capacity` |
| `def` | `test_same_document_cannot_displace_a_live_reservation` |
| `def` | `test_pending_replacement_only_reserves_growth_and_never_credits_a_shrink` |

#### `test_response_formatter.py`

Size limits and metadata of tool responses.

| Kind | Name |
|------|------|
| `def` | `formatter` |
| `def` | `small_formatter` |
| `def` | `_make_response` |
| `def` | `test_format_response_under_limit_passes_through` |
| `def` | `test_format_response_preserves_original_data_keys` |
| `def` | `test_token_estimates_included_in_every_response` |
| `def` | `test_token_estimates_have_numeric_values` |
| `def` | `test_truncated_flag_false_for_small_response` |
| `def` | `test_truncated_flag_set_when_paginated` |
| `def` | `test_format_response_at_soft_limit_strips_metadata` |
| `def` | `test_metadata_keys_stripped_when_serialized_size_exceeds_soft_limit` |
| `def` | `test_format_response_at_hard_limit_paginates` |
| `def` | `test_paginated_response_contains_preview` |
| `def` | `test_continuation_token_is_none_when_not_paginated` |
| `def` | `test_pagination_continuation_token_is_deterministic` |
| `def` | `test_different_data_produces_different_tokens` |
| `def` | `test_custom_limits_via_constructor` |
| `def` | `test_default_limits_match_constants` |
| `def` | `test_empty_response_handling` |
| `def` | `test_nested_json_response_measurement` |
| `def` | `test_format_response_does_not_mutate_input` |
| `def` | `test_response_with_list_value` |
| `def` | `test_proportional_truncation_keeps_the_start_and_the_end_within_the_limit` |

#### `test_result_pages.py`

A long original is returned completely, in parts that fit into a tool result.

| Kind | Name |
|------|------|
| `def` | `pages` |
| `def` | `test_the_pages_contain_the_complete_text` |
| `def` | `test_a_page_ends_after_a_line` |
| `async def` | `test_a_long_original_can_be_read_completely` |
| `async def` | `test_an_offset_needs_one_key` |

#### `test_retrieval_fixture_corpus.py`

Queries and documents for the comparison of rankers, and the harness that runs them.

| Kind | Name |
|------|------|
| `class` | `TestParaphraseQueriesHaveZeroContentOverlap` |
| `class` | `TestLexicalTrapConstructionIsValid` |
| `class` | `TestQueryClassCoverage` |
| `class` | `TestChunkCountEngagesRanker` |
| `def` | `by_path` |
| `class` | `TestHarnessRunsEndToEndOnBothPaths` |

#### `test_router_binding.py`

The router binding registers all MCP handlers and turns exceptions into error results.

| Kind | Name |
|------|------|
| `class` | `FakeServer` |
| `def` | `test_router_binding_registers_list_and_call_handlers` |
| `async def` | `test_router_binding_call_handler_wraps_result_and_errors` |
| `async def` | `test_sdk_receives_tool_error_flag` |

#### `test_runtime_optimization_equivalence.py`

Optimized runtime functions give the same results as simple reference implementations.

| Kind | Name |
|------|------|
| `def` | `_scalar_knapsack_reference` |
| `def` | `_naive_filter_tools_reference` |
| `def` | `_ref_decimal_ctx` |
| `def` | `_ref_is_numeric` |
| `def` | `_ref_to_decimal` |
| `def` | `_ref_export_bound` |
| `def` | `_ref_quantize` |
| `def` | `_ref_dequantize` |
| `def` | `_assert_exact_value_and_type` |
| `class` | `TestCLIOutputOptimizerPerfAndParity` |
| `class` | `TestCodeBudgetKnapsackPerfAndParity` |
| `class` | `TestCacheRouterPerfAndParity` |
| `class` | `TestToonQuantizationPerfAndParity` |

#### `test_runtime_service.py`

RuntimeService runs the server on the stdio streams and validates its run request.

| Kind | Name |
|------|------|
| `class` | `_FakeCtx` |
| `async def` | `test_runtime_service_runs_server_with_stdio_streams` |
| `async def` | `test_runtime_service_logs_startup_event` |

#### `test_s3_connector.py`

The S3 connector converts objects to documents and validates the bucket name.

| Kind | Name |
|------|------|
| `def` | `test_collects_s3_objects_into_documents` |
| `def` | `test_rejects_bucket_name_with_consecutive_dots` |

#### `test_savings_dashboard.py`

The savings dashboard combines the savings of all session journals.

| Kind | Name |
|------|------|
| `def` | `tmp_storage` |
| `def` | `_create_session_db` |
| `class` | `TestSavingsDashboard` |
| `class` | `TestFormatters` |
| `class` | `TestArgParser` |
| `def` | `test_partial_report_closes_unreadable_journal_and_keeps_good_rows` |
| `def` | `test_savings_cutoff_skips_old_payloads_before_decoding` |

#### `test_savings_discover.py`

Estimation of possible savings for texts, files, directories and lists of items.

| Kind | Name |
|------|------|
| `class` | `TestSavingsOpportunity` |
| `class` | `TestDiscoveryReport` |
| `class` | `TestAnalyzeText` |
| `class` | `TestAnalyzeFile` |
| `class` | `TestScanDirectory` |
| `class` | `TestAnalyzeItems` |
| `class` | `TestFormatReport` |
| `class` | `TestConstants` |
| `def` | `test_skipped_directories_are_relative_to_the_scanned_directory` |

#### `test_savings_expansion_debit.py`

SavingsTracker subtracts the tokens of expanded content from the savings.

| Kind | Name |
|------|------|
| `def` | `_make_tracker` |
| `def` | `test_savings_event_backward_compatible_defaults` |
| `def` | `test_record_expansion_debit_reduces_cumulative_savings` |
| `def` | `test_record_expansion_debit_clamps_negative_input` |
| `def` | `test_expansion_debit_persists_across_journal_recovery` |
| `def` | `test_savings_only_journal_recovers_net_tokens_without_ingest` |
| `def` | `test_mixed_legacy_ingest_savings_and_debit_recovery` |
| `def` | `test_savings_dashboard_includes_expansion_debits` |
| `def` | `test_distinct_file_ids_with_identical_tokens_do_not_collide` |
| `def` | `test_read_skeleton_and_doc_id_alias_do_not_suppress_legacy_ingest` |
| `def` | `test_replay_keeps_order_and_zero_savings_across_restarts` |
| `async def` | `test_recover_session_reports_real_ingests_only_once` |
| `def` | `test_later_revision_of_same_file_is_not_a_duplicate` |

#### `test_savings_tracker.py`

Savings of each operation, totals, projections, model prices and the session journal.

| Kind | Name |
|------|------|
| `def` | `_make_tracker` |
| `class` | `TestRecord` |
| `class` | `TestGetReportEmpty` |
| `class` | `TestGetReportSingleEvent` |
| `class` | `TestGetReportMultipleEvents` |
| `class` | `TestROICalculations` |
| `class` | `TestGetInlineSummary` |
| `class` | `TestModelPricing` |
| `class` | `TestJournalPersistence` |
| `class` | `TestJSONSerialisable` |
| `def` | `test_a_report_for_another_model_uses_its_prices` |

#### `test_scar_alignment_scores.py`

Alignment scores are normalized, and invalid weights are rejected.

| Kind | Name |
|------|------|
| `def` | `test_search_with_alignment_scores_are_normalized` |
| `def` | `test_search_with_alignment_rejects_invalid_weight` |
| `def` | `test_scar_uses_encoder_dimension` |
| `def` | `test_alignment_module_accepts_a_batch` |

#### `test_scar_compressor.py`

Learnable compression, alignment scores, search and adaptive fidelity of the SCAR compressor.

| Kind | Name |
|------|------|
| `class` | `TestScarCompressor` |
| `class` | `TestSCAREnhancedCompressor` |

#### `test_schema_compactor.py`

Compaction of tool schemas at the levels L0 to L3, and validation of tool arguments.

| Kind | Name |
|------|------|
| `class` | `TestL0AndL1Compaction` |
| `class` | `TestL3AdaptivePinned` |
| `class` | `TestPreBindingValidator` |

#### `test_schema_levels.py`

Tests for SchemaCompressionLevel and RouterPolicy.

| Kind | Name |
|------|------|
| `class` | `TestSchemaCompressionLevel` |
| `class` | `TestRouterPolicy` |

#### `test_schema_stability.py`

The tool schemas are the same for every call and contain no changing values.

| Kind | Name |
|------|------|
| `def` | `all_tools` |
| `def` | `tool_names` |
| `def` | `test_tool_schemas_are_alphabetically_ordered` |
| `def` | `test_schema_output_is_deterministic` |
| `def` | `test_schema_hash_stable` |
| `def` | `test_tool_descriptions_contain_no_dynamic_content` |
| `def` | `test_no_description_contains_runtime_value` |
| `def` | `test_all_tools_have_non_empty_description` |
| `def` | `test_all_tools_have_input_schema` |
| `def` | `test_all_tools_have_unique_names` |
| `def` | `test_core_stable_profile_contains_required_tools` |
| `def` | `test_core_stable_is_subset_of_full` |
| `def` | `test_full_profile_has_more_tools_than_core_stable` |

#### `test_scope_isolation_and_onnx_batching.py`

Isolation between tenants, limits of the URL fetcher and batching of the ONNX embedder.

| Kind | Name |
|------|------|
| `async def` | `test_advise_context_isolates_tenant_docs_and_explain_text` |
| `async def` | `test_generate_rewrite_prompt_blocks_cross_tenant_doc_read` |
| `async def` | `test_modulate_region_and_validate_node_ids_block_cross_tenant_nodes` |
| `async def` | `test_temporal_fact_history_and_invalidate_fact_enforce_scope` |
| `async def` | `test_check_environment_filters_counts_and_stale_documents_by_scope` |
| `def` | `test_persistence_afm_history_rejects_path_traversal_and_isolates_accounts` |
| `async def` | `test_afm_handlers_isolate_focus_manager_and_disk_across_accounts` |
| `async def` | `test_ace_contexts_and_handlers_isolate_accounts` |
| `async def` | `test_experiment_tracker_isolates_runs_across_accounts` |
| `async def` | `test_token_optimization_stores_isolate_accounts` |
| `def` | `test_is_private_ip_blocks_non_global_and_site_local` |
| `def` | `test_is_blocked_hostname_normalizes_trailing_dot` |
| `async def` | `test_fetch_url_rejects_userinfo_and_fragments` |
| `async def` | `test_fetch_url_bounds_dns_resolution_timeout` |
| `async def` | `test_fetch_url_passes_trust_env_false_and_accept_encoding_identity` |
| `async def` | `test_fetch_url_rejects_compressed_content_encoding_and_uses_aiter_raw` |
| `def` | `_build_heterogeneous_raw_manager` |
| `def` | `test_onnx_raw_ort_microbatches_length_sorts_and_preserves_order_and_parity` |
| `def` | `test_onnx_optimum_fallback_microbatches_length_sorts_and_preserves_order` |
| `async def` | `test_fetch_url_uses_dedicated_dns_workers_and_catches_asyncio_timeout` |
| `async def` | `test_fetch_url_enforces_single_total_wall_clock_deadline_on_slow_drip` |
| `async def` | `test_afm_owner_ignores_untrusted_user_id_argument` |
| `async def` | `test_validate_file_id_and_detection_never_enumerate_foreign_tenants` |
| `async def` | `test_evict_stale_check_env_and_replay_insights_isolate_tenants` |
| `def` | `test_persistence_afm_history_handles_storage_dir_oserror` |
| `def` | `test_onnx_encode_batched_empty_input_derives_embedding_dim` |

#### `test_scope_separation.py`

The data that a tool stores with scope fields is not visible from another scope.

| Kind | Name |
|------|------|
| `def` | `call` |
| `async def` | `test_prompt_templates` |
| `async def` | `test_a_changed_default_template_stays_in_its_scope` |
| `async def` | `test_datasets` |
| `async def` | `test_journals_and_savings` |
| `async def` | `test_a_session_without_other_fields_keeps_its_journal_file` |
| `async def` | `test_settings_without_a_scope_apply_until_the_scope_has_its_own` |
| `async def` | `test_playbooks` |
| `async def` | `test_saved_originals_belong_to_one_user` |
| `async def` | `test_experiment_identifiers_do_not_count_the_runs_of_other_scopes` |
| `async def` | `test_totals_without_a_scope_contain_only_documents_without_a_scope` |
| `async def` | `test_a_file_name_cannot_name_a_document_of_another_scope` |
| `async def` | `test_names_with_the_reserved_prefix_are_rejected` |

#### `test_scoped_persistence_security.py`

Storage of scoped documents, and protection against path traversal (CWE-22) and forged scopes.

| Kind | Name |
|------|------|
| `def` | `_make_chunks` |
| `def` | `_create_dir_link` |
| `def` | `test_valid_scoped_roundtrip_precomposed_and_kwargs` |
| `def` | `test_hostile_scoped_tokens_rejected` |
| `def` | `test_hostile_raw_ids_spoofing_and_double_scoping_rejected` |
| `def` | `test_chromadb_no_hyphen_underscore_collision_or_metadata_file_id_overwrite` |
| `def` | `test_json_listing_skips_malformed_and_tampered_sc_records` |
| `def` | `test_chromadb_sidecar_preflight_confinement_and_legacy_fallback` |
| `def` | `test_external_validation_hooks_reject_reserved_scope_prefix` |
| `def` | `test_symlink_or_junction_confinement_protects_external_sentinel` |
| `def` | `test_symlinked_target_file_confinement_protects_external_sentinel` |
| `def` | `test_chroma_interrupted_replacement_keeps_entire_previous_revision` |
| `def` | `test_chroma_old_collection_upgrade_and_delete` |
| `def` | `test_chroma_retirement_retry_preserves_json_names_and_prevents_resurrection` |

#### `test_scoped_storage_upgrade.py`

Scoped documents survive a restart for every identity format, and an upgrade from 0.11.0.

| Kind | Name |
|------|------|
| `def` | `_chunks` |
| `def` | `_json_manager` |
| `def` | `_write_0_11_0_document` |
| `def` | `test_every_accepted_identity_is_saved_and_restored` |
| `def` | `test_unusable_identities_are_still_rejected` |
| `def` | `test_0_11_0_document_is_listed_loaded_and_deleted` |
| `def` | `test_saving_replaces_the_0_11_0_files` |
| `def` | `test_a_failed_save_keeps_the_0_11_0_files` |
| `def` | `test_0_11_0_file_with_another_owner_is_not_served` |
| `def` | `test_0_11_0_version_history_is_loaded_and_moved` |

#### `test_search_compress_pipeline.py`

Search and compression of the files in benchmarks/corpus/code.

| Kind | Name |
|------|------|
| `def` | `_corpus_exists` |
| `def` | `test_search_finds_auth_files` |
| `def` | `test_search_finds_database_files` |
| `def` | `test_search_finds_api_files` |
| `def` | `test_search_compress_result_fields` |
| `def` | `test_search_compress_fewer_than_naive` |
| `def` | `test_search_compress_fewer_than_compress_all` |
| `def` | `test_search_vs_naive_savings_positive` |
| `def` | `test_search_vs_compress_all_savings_nonneg` |
| `def` | `test_max_files_limit` |
| `def` | `test_stages_populated` |
| `def` | `test_search_method_is_string` |
| `def` | `test_empty_directory` |
| `def` | `test_nonexistent_directory` |
| `def` | `test_glob_fallback_works` |
| `def` | `test_compression_ratio_reasonable` |
| `def` | `test_files_scanned_matches_directory` |
| `def` | `test_run_benchmark_function` |
| `def` | `test_directory_without_python_files_is_searched` |

#### `test_search_scope_and_vector_upgrade.py`

Search ranks only documents in scope, and only vectors of the active embedding model.

| Kind | Name |
|------|------|
| `def` | `adapter` |
| `def` | `_restore` |
| `class` | `_Persistence` |
| `def` | `_context` |
| `def` | `_search` |
| `def` | `test_vectors_of_another_model_are_replaced_before_ranking` |
| `def` | `test_query_guided_skeleton_replaces_only_the_vectors_it_ranks` |
| `def` | `test_current_vectors_are_kept` |
| `def` | `test_an_update_does_not_reuse_vectors_of_another_model` |
| `def` | `test_pruning_replaces_vectors_of_another_model` |
| `def` | `test_scar_counts_only_the_vectors_of_the_named_document` |
| `def` | `test_other_scopes_cannot_crowd_out_results` |
| `def` | `test_find_duplicates_never_reports_other_scopes` |
| `def` | `test_plain_search_uses_the_configured_ranking` |
| `def` | `test_unknown_ranking_is_reported_and_replaced_by_the_default` |
| `def` | `test_onnx_pooling_matches_the_published_model_configuration` |
| `def` | `test_a_query_skeleton_compares_vectors_of_one_model` |

#### `test_search_without_sklearn.py`

Searching works in the Docker image, which does not contain scikit-learn.

| Kind | Name |
|------|------|
| `def` | `call` |
| `async def` | `test_documents_can_be_searched_and_bundled` |
| `async def` | `test_code_can_be_searched` |
| `async def` | `test_mixed_content_can_be_ingested_and_searched` |
| `def` | `test_only_the_replacement_uses_the_scikit_learn_function` |

#### `test_segment_compression_cache.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_segment_cache_reuses_cached_result_for_same_query_and_method` |

#### `test_selection_strategy_toggle.py`

Selection strategies of read_skeleton.

| Kind | Name |
|------|------|
| `def` | `_build_compressor_with_doc` |
| `class` | `TestSelectionStrategyToggle` |

#### `test_semantic_compressor_unit.py`

Chunks, graph, PageRank, skeletons, entities, search and errors of SemanticCompressor.

| Kind | Name |
|------|------|
| `class` | `TestSemanticNodeDataclass` |
| `class` | `TestTokenCounting` |
| `class` | `TestTextChunking` |
| `class` | `TestEntityExtraction` |
| `class` | `TestSummaryGeneration` |
| `class` | `TestGraphBuilding` |
| `class` | `TestPageRankImportance` |
| `class` | `TestSkeletonGeneration` |
| `class` | `TestFidelityModulation` |
| `class` | `TestSemanticSearch` |
| `class` | `TestInputValidation` |
| `class` | `TestGetStats` |
| `class` | `TestCompressorConfiguration` |
| `class` | `TestEdgeCasesAndRobustness` |
| `class` | `TestIntegrationScenarios` |
| `class` | `TestPageRankCaching` |

#### `test_semantic_fidelity.py`

Token counts and format of the skeletons of short documents.

| Kind | Name |
|------|------|
| `def` | `sample_document` |
| `def` | `compressor` |
| `def` | `count_tokens` |
| `class` | `TestCompressionValidation` |

#### `test_server_aliases.py`

Class overrides of the server are collected from aliases, and unknown keys are rejected.

| Kind | Name |
|------|------|
| `def` | `test_build_server_class_overrides_collects_required_aliases` |
| `def` | `test_build_server_class_overrides_missing_alias_raises_helpful_error` |
| `def` | `test_allowed_factory_override_keys_include_server_and_app_keys` |
| `def` | `test_validate_override_keys_rejects_unknown_entries` |
| `def` | `test_validate_override_keys_accepts_none_and_known_entries` |

#### `test_server_factory_service.py`

Server factory service: core components, class overrides and wiring of the layers.

| Kind | Name |
|------|------|
| `def` | `test_factory_build_creates_core_components_and_services` |
| `def` | `test_factory_build_uses_cwd_and_home_for_path_validator` |
| `def` | `test_factory_build_default_delegates_to_build_with_production_wiring` |
| `def` | `test_factory_build_default_rejects_unknown_override_keys` |
| `def` | `test_resolve_class_overrides_merges_known_keys_and_defaults` |
| `def` | `test_build_default_uses_resolve_class_overrides_result_for_build_wiring` |
| `def` | `test_build_kwargs_from_resolved_classes_maps_expected_build_arguments` |
| `def` | `test_build_helpers_expose_expected_default_configs` |
| `def` | `test_build_uses_helper_configs_for_constructor_kwargs` |
| `def` | `test_build_class_dispatch_uses_subclass_helper_overrides` |
| `def` | `test_build_logging_helpers_expose_expected_payloads` |
| `def` | `test_build_class_dispatch_uses_subclass_logging_helper_overrides` |
| `def` | `test_build_service_layer_wires_adapter_dependencies` |
| `def` | `test_build_delegates_service_layer_construction_through_helper` |
| `def` | `test_build_core_runtime_layer_wires_foundational_dependencies` |
| `def` | `test_build_delegates_core_runtime_construction_through_helper` |
| `def` | `test_class_names_and_class_arguments_agree` |

#### `test_server_lifecycle.py`

The server loads its state at the start and saves it at shutdown, also after an error.

| Kind | Name |
|------|------|
| `class` | `TestServerLifecycle` |
| `async def` | `test_server_initialization_sequence` |

#### `test_server_runtime_wrapper.py`

SemanticModulatorServer.run() passes the server, logger and streams to the runtime service.

| Kind | Name |
|------|------|
| `async def` | `test_server_run_delegates_to_runtime_service` |

#### `test_server_service_adapter.py`

ServerServiceAdapter passes calls to the persistence, context and progress services.

| Kind | Name |
|------|------|
| `def` | `test_adapter_delegates_persistence_load_calls_with_expected_args` |
| `def` | `test_adapter_delegates_context_and_progress_helpers` |

#### `test_server_unit.py`

Initialization, loading of documents and validation helpers of the server, and ACE contexts.

| Kind | Name |
|------|------|
| `class` | `TestACEContextManager` |
| `class` | `TestSemanticModulatorServerInitialization` |
| `class` | `TestLoadPersistedDocuments` |
| `class` | `TestLoadFileSyncMetadata` |
| `class` | `TestSaveFileSyncMetadata` |
| `class` | `TestBuildContext` |
| `class` | `TestValidateFileId` |
| `class` | `TestValidateNodeIds` |
| `class` | `TestValidateTokenCount` |
| `class` | `TestCreateProgressBar` |

#### `test_server_wiring_contract.py`

The server uses the components that its factory returns.

| Kind | Name |
|------|------|
| `def` | `test_server_constructor_relies_on_factory_for_runtime_and_adapter` |

#### `test_session_continuity.py`

Skeletons after the client has compacted its context.

| Kind | Name |
|------|------|
| `def` | `_make_large_document` |
| `class` | `TestSkeletonSurvivesJsonRoundTrip` |
| `class` | `TestSkeletonSurvivesTruncation` |
| `class` | `TestSkeletonSelfContained` |
| `class` | `TestCompressionPreservesKeyInformation` |

#### `test_session_diff_tracker.py`

A repeated read of a file returns a marker, a diff or the full content.

| Kind | Name |
|------|------|
| `def` | `test_first_read_returns_full_and_reread_unchanged_returns_marker` |
| `def` | `test_small_edit_returns_unified_diff` |
| `def` | `test_large_edit_returns_full_content` |
| `def` | `test_force_full_bypasses_unchanged_and_diff` |
| `def` | `test_lru_eviction_at_max_entries` |
| `def` | `test_adding_final_newline_reconstructs_byte_exact` |
| `def` | `test_lf_to_crlf_conversion_preserves_exact_sha256` |
| `def` | `test_long_single_line_patch_falls_back_to_full` |
| `def` | `test_diff_mode_reconstruction_matches_bytes_and_sha256` |

#### `test_session_journal.py`

Events, summaries, persistence and SQLite settings of the session journal.

| Kind | Name |
|------|------|
| `def` | `_make_journal` |
| `class` | `TestWriteEvent` |
| `class` | `TestRecover` |
| `class` | `TestSessionIsolation` |
| `class` | `TestPersistence` |
| `class` | `TestWALMode` |
| `class` | `TestContextDigest` |

#### `test_skeleton_ratio_knob.py`

The skeleton_ratio argument of ingest_context changes the result.

| Kind | Name |
|------|------|
| `def` | `_multi_section_doc` |
| `def` | `_count_anchors` |
| `class` | `TestSkeletonRatioValidation` |
| `class` | `TestSkeletonRatioTakesEffect` |

#### `test_skill_external_adapters.py`

The skill converts LangChain, LlamaIndex and JSON input to text and metadata.

| Kind | Name |
|------|------|
| `class` | `_LangChainDoc` |
| `class` | `_LlamaNode` |
| `def` | `test_normalize_langchain_like_objects` |
| `def` | `test_normalize_llamaindex_like_objects` |
| `def` | `test_infer_adapter_for_json_shapes` |
| `def` | `test_adapt_input_to_text_auto_and_metadata` |
| `def` | `test_json_input_stays_json` |

#### `test_skill_pipeline.py`

Order, asynchronous stages and errors of the compression pipeline of the skill.

| Kind | Name |
|------|------|
| `def` | `test_pipeline_runs_stages_in_order` |
| `async def` | `test_pipeline_async_supports_sync_and_async_stages` |
| `def` | `test_pipeline_error_contains_stage_name` |

#### `test_skill_scripts.py`

The command-line scripts of the skill run without the package ``src``.

| Kind | Name |
|------|------|
| `def` | `_run` |
| `def` | `_run_skill` |
| `def` | `test_profile_tokens_help` |
| `def` | `test_compress_context_help` |
| `def` | `test_validate_evidence_help` |
| `def` | `test_skill_workflow_help` |
| `def` | `test_profile_tokens_json_output` |
| `def` | `test_compress_context_evidence_aware_output` |
| `def` | `test_validate_evidence_exit_codes` |
| `def` | `test_validate_evidence_rejects_an_unrelated_question_by_default` |
| `def` | `test_evidence_threshold_follows_the_embedding_model` |
| `def` | `test_skill_workflow_end_to_end` |
| `def` | `test_portable_skill_compress_context_includes_explainability_fields` |
| `def` | `test_portable_skill_workflow_includes_explainability_fields` |
| `def` | `test_skill_benchmark_toon_vs_json_guard_contract` |
| `def` | `test_skill_scripts_are_self_contained_without_project_src_imports` |
| `def` | `test_portable_skill_compress_context_accepts_langchain_json_adapter` |
| `def` | `test_an_unreadable_input_file_is_a_usage_error` |
| `def` | `test_invalid_input_does_not_look_like_insufficient_evidence` |

#### `test_skill_structured_controls.py`

Tags in the text control which segments the skill keeps and how much it compresses them.

| Kind | Name |
|------|------|
| `def` | `test_structured_preserve_tag_keeps_segment` |
| `def` | `test_structured_rate_tag_overrides_global_ratio_for_tagged_block` |
| `def` | `test_structured_invalid_marker_raises_clear_error` |
| `def` | `test_a_question_finds_its_sentence_in_every_script` |

#### `test_source_order_render_surfaces.py`

Code skeletons and multi-level skeletons keep the order of the document.

| Kind | Name |
|------|------|
| `def` | `_chunk` |
| `class` | `TestCodeSkeletonRendersInSourceOrder` |
| `class` | `TestMultiLevelSkeletonRendersInInputOrder` |

#### `test_stdio_server_e2e.py`

The server process works from ingestion to deletion of a document over stdio and HTTP.

| Kind | Name |
|------|------|
| `def` | `test_handlers_only_subscript_context_keys_the_server_supplies` |
| `def` | `test_document_lifecycle_over_stdio` |
| `def` | `test_document_lifecycle_over_http` |

#### `test_storage_id_path_escape.py`

file_id and session_id cannot point outside their storage directory.

| Kind | Name |
|------|------|
| `class` | `TestValidateSafeStorageId` |
| `class` | `TestIngestFileIdEscapeRejected` |
| `class` | `TestDeleteDocumentFileIdEscapeRejected` |
| `class` | `TestBatchIngestDocumentsFileIdEscapeRejected` |
| `class` | `TestPersistenceManagerRejectsEscapingFileId` |
| `class` | `TestSessionJournalRejectsUnsafeSessionId` |
| `class` | `TestIdsThatNameAnotherDocument` |

#### `test_structural_summary.py`

Structural summaries of code: imports, classes, signatures and fields without function bodies.

| Kind | Name |
|------|------|
| `def` | `_auth_code` |
| `def` | `_auth_path` |
| `def` | `test_detect_python` |
| `def` | `test_detect_javascript` |
| `def` | `test_detect_typescript` |
| `def` | `test_detect_unknown` |
| `def` | `test_detect_no_extension` |
| `def` | `test_summary_contains_class_name` |
| `def` | `test_summary_contains_function_names` |
| `def` | `test_summary_no_function_bodies` |
| `def` | `test_summary_has_imports` |
| `def` | `test_summary_preserves_type_hints` |
| `def` | `test_summary_savings_above_80pct` |
| `def` | `test_summary_token_count_smaller` |
| `def` | `test_summary_result_fields` |
| `def` | `test_summary_line_count_correct` |
| `def` | `test_summary_dataclass_fields_shown` |
| `def` | `test_summary_empty_file` |
| `def` | `test_summary_syntax_error_fallback` |
| `def` | `test_summary_generic_fallback_non_python` |
| `def` | `test_signature_contains_every_kind_of_parameter` |
| `def` | `test_signature_with_variable_arguments_before_keywords` |
| `def` | `test_imports_are_listed_once_and_keep_their_level` |
| `def` | `test_deeply_nested_code_gets_a_generic_summary` |
| `def` | `test_the_outline_of_other_languages_has_all_declarations` |
| `def` | `test_words_in_imports_are_not_counted_as_symbols` |
| `def` | `test_a_form_feed_does_not_start_a_line` |
| `def` | `test_the_language_of_every_tested_file_is_known` |

#### `test_structured_bundles.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `_sample_evidence` |
| `def` | `_sample_artifact` |
| `def` | `setup_function` |
| `def` | `test_registry_stores_and_lists_scoped_bundles` |
| `def` | `test_registry_rejects_scope_mismatch_on_get` |
| `def` | `test_registry_replays_bundle_in_requested_format` |

#### `test_structured_content.py`

Detection of structured content and splitting into records.

| Kind | Name |
|------|------|
| `class` | `TestDetectStructuredContent` |
| `class` | `TestSplitJsonRecords` |
| `class` | `TestGroupPartsBySize` |
| `class` | `TestCutBeforeRecords` |
| `class` | `TestSplitJsonlRecords` |
| `class` | `TestSplitCsvRecords` |

#### `test_structured_logging.py`

Structured logging.

| Kind | Name |
|------|------|
| `def` | `reset_logger` |
| `def` | `get_logger_with_capture` |
| `class` | `TestBasicLogging` |
| `class` | `TestJSONFormatter` |
| `class` | `TestHumanFormatter` |
| `class` | `TestContextPropagation` |
| `class` | `TestOpenTelemetryIntegration` |
| `class` | `TestConfiguration` |
| `class` | `TestPerformance` |
| `class` | `TestContextVariables` |
| `class` | `TestErrorHandling` |
| `class` | `TestContextMerging` |
| `class` | `TestLogLevelFiltering` |
| `class` | `TestRequestIDGeneration` |
| `class` | `TestEdgeCases` |
| `def` | `test_records_of_other_loggers_are_json_without_secrets` |
| `def` | `test_libraries_with_their_own_handler_write_only_json` |
| `def` | `test_progress_bars_of_libraries_are_switched_off` |

#### `test_summary_admonition_strip.py`

Admonition markers of MkDocs, such as `!!! note`, do not become summaries.

| Kind | Name |
|------|------|
| `def` | `_bare` |
| `class` | `TestSummaryAdmonitionStrip` |

#### `test_tee_recovery.py`

Storage of original outputs: modes, limits, persistence, statistics and identifiers.

| Kind | Name |
|------|------|
| `class` | `TestTeeEntry` |
| `class` | `TestTeeStoreModes` |
| `class` | `TestTeeStoreOperations` |
| `class` | `TestTeeStoreListDelete` |
| `class` | `TestTeeStoreEviction` |
| `class` | `TestTeeStorePersistence` |
| `class` | `TestTeeStoreStats` |
| `class` | `TestCreateTeeStore` |
| `class` | `TestGenerateId` |

#### `test_temporal_graph.py`

Facts are recorded, become invalid and can be searched in the timeline.

| Kind | Name |
|------|------|
| `def` | `test_record_document_state_and_invalidation` |
| `def` | `test_reingest_invalidates_removed_facts` |
| `def` | `test_a_replaced_text_is_returned_for_the_time_when_it_was_valid` |
| `def` | `test_a_fact_is_not_valid_before_its_first_observation` |
| `def` | `test_a_removed_fact_is_returned_for_the_time_before_its_removal` |
| `def` | `test_new_metadata_does_not_hide_an_unchanged_text` |
| `def` | `test_search_timeline_filters_by_query` |
| `def` | `test_timestamp_coercion_is_utc_for_naive_dates_and_accepts_unix_strings` |
| `def` | `test_an_invalid_time_is_named_in_the_error` |
| `def` | `test_a_time_outside_the_supported_range_does_not_change_a_fact` |
| `def` | `test_the_history_has_a_limit` |

#### `test_temporal_handlers.py`

Tools for the history of facts, and filters of the timeline.

| Kind | Name |
|------|------|
| `async def` | `test_temporal_handlers_round_trip` |
| `async def` | `test_temporal_handlers_include_invalidated_when_requested` |
| `async def` | `test_tools_do_not_return_a_text_from_after_the_time_as_of` |
| `async def` | `test_timeline_filters_apply_to_access_and_replay_events` |
| `async def` | `test_timeline_without_a_scope_contains_only_events_without_a_scope` |

#### `test_temporal_hypothesis.py`

An invalidated fact is visible before the time of its invalidation and not after it.

| Kind | Name |
|------|------|
| `def` | `test_invalidated_facts_are_visible_before_but_not_after` |

#### `test_tenancy_hypothesis.py`

Property-based tests of scoped document identifiers.

| Kind | Name |
|------|------|
| `def` | `test_unscoped_round_trip_preserves_raw_file_id` |
| `def` | `test_scoped_round_trip_preserves_visible_identity` |
| `def` | `test_scope_matching_rejects_other_workspaces` |
| `def` | `test_partial_scope_filters_only_requested_dimensions` |

#### `test_tenancy_scoping.py`

Documents of different tenants have separate ids and are isolated from each other.

| Kind | Name |
|------|------|
| `def` | `test_scoped_identity_round_trip` |
| `def` | `test_persistence_scopes_same_file_id` |
| `async def` | `test_handler_scope_isolates_same_file_id` |

#### `test_tensor_grep_integration.py`

Calls of the command tg of tensor-grep and parsing of its output.

| Kind | Name |
|------|------|
| `def` | `_make_completed_process` |
| `def` | `_make_popen` |
| `class` | `TestIsAvailable` |
| `class` | `TestGetRepoMap` |
| `class` | `TestCodeSearch` |
| `class` | `TestASTSearch` |
| `class` | `TestGetContextRender` |
| `class` | `TestScanRuleset` |

#### `test_text_files.py`

Files with a byte order mark, as written by Windows editors and PowerShell.

| Kind | Name |
|------|------|
| `class` | `_AnyPath` |
| `def` | `test_the_byte_order_mark_selects_the_encoding` |
| `def` | `test_big_endian_text_and_short_files` |
| `def` | `test_invalid_bytes_are_replaced_or_reported` |
| `def` | `test_an_imported_file_is_not_dead_if_the_importing_file_starts_with_a_mark` |
| `def` | `test_code_with_a_mark_is_parsed` |
| `def` | `test_filter_rules_with_a_mark_are_used` |
| `def` | `test_a_mark_is_not_a_change_of_the_file` |

#### `test_token_estimation.py`

TokenEstimator.

| Kind | Name |
|------|------|
| `def` | `estimator` |
| `def` | `test_fast_estimate_uses_len_div_4` |
| `def` | `test_fast_estimate_on_short_text` |
| `def` | `test_fast_estimate_on_empty_string` |
| `def` | `test_json_estimate_uses_len_div_2` |
| `def` | `test_json_estimate_on_empty_string` |
| `def` | `test_byte_count_is_exact` |
| `def` | `test_byte_count_on_empty_string` |
| `def` | `test_unicode_content_byte_difference` |
| `def` | `test_ascii_bytes_equal_char_count` |
| `def` | `test_accurate_count_is_positive_for_nonempty` |
| `def` | `test_accurate_count_zero_for_empty` |
| `def` | `test_accurate_count_matches_tiktoken` |
| `def` | `test_fallback_when_tiktoken_unavailable` |
| `def` | `test_estimate_all_returns_dict` |
| `def` | `test_estimate_all_has_required_keys` |
| `def` | `test_empty_string_returns_zeros` |
| `def` | `test_estimate_all_values_are_non_negative` |
| `def` | `test_estimate_all_json_estimate_gte_fast_estimate` |
| `def` | `test_code_content_estimation` |
| `def` | `test_code_content_byte_count_matches_utf8` |
| `def` | `test_bytes_field_matches_count_bytes` |
| `def` | `test_estimated_field_matches_estimate_fast` |
| `def` | `test_json_estimated_field_matches_estimate_json` |
| `def` | `test_literal_tokenizer_markers_are_ordinary_document_text` |

#### `test_token_refiner.py`

Removal of filler words.

| Kind | Name |
|------|------|
| `def` | `make_refiner` |
| `class` | `TestScoreToken` |
| `class` | `TestScoreTokens` |
| `class` | `TestRefineRemoval` |
| `class` | `TestRefinePreservation` |
| `class` | `TestRefineShortSentences` |
| `class` | `TestRefineEdgeCases` |
| `class` | `TestRefineCompressionRatio` |
| `class` | `TestRefinedResult` |
| `class` | `TestCustomConfiguration` |
| `def` | `test_words_that_express_possibility_or_duty_are_kept` |

#### `test_token_savings.py`

Token counts of skeletons, fidelity levels and searches on small synthetic documents.

| Kind | Name |
|------|------|
| `def` | `_node_tokens` |
| `class` | `TestTokenSavings` |
| `class` | `TestSCARTokenSavings` |
| `class` | `TestEndToEndSavings` |

#### `test_tool_arguments.py`

Values that JSON allows, but that cannot be stored or used in a calculation.

| Kind | Name |
|------|------|
| `def` | `test_text_is_valid_after_cleaning` |
| `def` | `test_numbers_that_cannot_be_used_are_reported` |
| `def` | `test_deeply_nested_values_are_reported` |
| `def` | `call` |
| `def` | `test_a_cut_message_does_not_make_the_conversation_unusable` |
| `def` | `test_a_huge_number_does_not_make_the_budget_unusable` |
| `def` | `test_ratios_outside_their_range_are_refused` |
| `def` | `test_a_session_id_can_be_longer_than_a_file_name` |

#### `test_tool_call_metrics.py`

Every tool call must appear in the metrics, including the calls that fail.

| Kind | Name |
|------|------|
| `def` | `server` |
| `def` | `call` |
| `def` | `value` |
| `def` | `test_successful_and_failed_calls_are_counted` |
| `def` | `test_names_of_unknown_tools_do_not_create_series` |
| `def` | `test_active_documents_follow_deletions` |
| `def` | `test_a_server_without_the_metrics_library_still_answers` |
| `def` | `test_disabled_collector_accepts_every_recording` |
| `def` | `test_failed_calls_are_logged_with_the_type_of_the_error` |

#### `test_tool_policy_enforcement.py`

Tool policies, schema levels and the forwarding of calls through the proxy.

| Kind | Name |
|------|------|
| `def` | `_sample_tools` |
| `class` | `TestSymmetricPolicyNormalization` |
| `class` | `TestSearchToolsTopKBounds` |
| `class` | `TestInactiveMetaToolsAndMalformedRouterArgs` |
| `class` | `TestLosslessL0LiteralPreservation` |
| `class` | `TestCallToolResultAndPreconditionTransport` |
| `class` | `TestSchemaIdentifiersAndConditions` |

#### `test_tool_profile_service.py`

The profile service returns the active tool profile and logs a warning for an unknown name.

| Kind | Name |
|------|------|
| `def` | `test_profile_bootstrap_returns_active_profile_and_names` |
| `def` | `test_profile_bootstrap_logs_fallback_warning` |

#### `test_tool_profiles.py`

Content of the tool profiles core_stable and full.

| Kind | Name |
|------|------|
| `def` | `test_core_stable_profile_contract` |
| `def` | `test_full_profile_contains_core_stable_tools` |

#### `test_tool_settings_take_effect.py`

Settings that a tool accepts must change what the server does.

| Kind | Name |
|------|------|
| `def` | `compressor` |
| `def` | `_anchors` |
| `class` | `TestContextWindowAdaptation` |
| `class` | `TestCompressionProfile` |
| `def` | `test_connectors_refuse_items_without_content` |
| `def` | `test_scorer_settings_are_applied` |
| `async def` | `test_multimodal_ingest_refuses_images` |
| `class` | `TestEvidenceThreshold` |
| `def` | `test_mistakes_in_filter_rules_are_reported` |
| `class` | `TestEmbeddingTier` |

#### `test_toon_bundle_roundtrip.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_handoff_bundle_toon_roundtrip` |

#### `test_toon_quantization.py`

Quantization of numeric columns in the TOON format.

| Kind | Name |
|------|------|
| `def` | `test_quantize_dequantize_within_eps_max_across_bit_widths` |
| `def` | `test_quantize_handles_constant_none_bool_and_empty_rows` |
| `def` | `test_quantize_rejects_non_finite_and_invalid_bits` |
| `def` | `test_quantize_preserves_53_bit_integer_precision_and_extreme_floats` |
| `def` | `test_quantize_mixed_large_int_and_float_preserves_precision` |

#### `test_toon_round_trip.py`

The output of toon_encode can be read back without changes.

| Kind | Name |
|------|------|
| `def` | `_call` |
| `def` | `test_rows_survive_a_round_trip` |
| `def` | `test_tools_return_the_encoded_data` |
| `def` | `test_single_object_is_returned_as_a_row` |
| `def` | `test_data_without_objects_is_rejected` |
| `def` | `test_invalid_input_is_reported` |
| `def` | `test_bundle_text_survives_a_round_trip` |
| `def` | `test_schema_accepts_a_list` |

#### `test_toon_savings_not_overstated.py`

`estimate_token_savings` reports the saving that tiktoken measures.

| Kind | Name |
|------|------|
| `def` | `_payload` |
| `def` | `_real_savings_pct` |
| `def` | `test_the_reported_saving_matches_a_real_tokenizer` |
| `def` | `test_toon_really_does_save_a_lot` |
| `def` | `test_it_does_not_divide_by_zero_on_empty_input` |
| `def` | `test_toon_encode_handler_compares_with_compact_json` |
| `def` | `test_estimator_normalizes_a_pretty_printed_baseline` |
| `def` | `test_estimator_does_not_zero_out_non_json_input` |

#### `test_toon_serializer.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `def` | `test_serialize_search_results_handles_types_and_empty` |
| `def` | `test_serialize_domain_helpers_and_stats` |
| `def` | `test_format_response_variants_and_savings` |

#### `test_training_utils.py`

(No module docstring.)

| Kind | Name |
|------|------|
| `class` | `_TinyCompressor` |
| `def` | `_tiny_config` |
| `def` | `test_dataset_contracts_and_synthetic_data_shapes` |
| `def` | `test_trainer_compressor_train_eval_checkpoint` |
| `def` | `test_trainer_alignment_train_eval` |
| `def` | `test_a_training_with_fewer_than_three_steps_can_use_the_step_scheduler` |

#### `test_transcript_extractor.py`

Extraction of decisions and other insights from transcripts.

| Kind | Name |
|------|------|
| `def` | `reset_memory` |
| `class` | `TestSplitSentences` |
| `class` | `TestHasSignal` |
| `class` | `TestStripRolePrefix` |
| `class` | `TestExtractInsights` |
| `class` | `TestIngestTranscript` |

#### `test_url_fetcher.py`

Protection against SSRF, allowed content types, size limit and errors of the URL fetcher.

| Kind | Name |
|------|------|
| `def` | `_make_transport` |
| `async def` | `test_fetch_url_happy_path_returns_decoded_text` |
| `async def` | `test_fetch_url_returns_json_content` |
| `async def` | `test_http_scheme_rejected` |
| `async def` | `test_ftp_scheme_rejected` |
| `async def` | `test_no_hostname_rejected` |
| `async def` | `test_301_redirect_rejected` |
| `async def` | `test_302_redirect_rejected` |
| `async def` | `test_307_redirect_rejected` |
| `async def` | `test_content_length_header_too_large` |
| `async def` | `test_body_too_large_no_content_length` |
| `async def` | `test_exactly_10_mb_is_allowed` |
| `async def` | `test_size_cap_aborts_stream_without_buffering_whole_body` |
| `async def` | `test_binary_content_type_rejected` |
| `async def` | `test_image_content_type_rejected` |
| `async def` | `test_text_html_allowed` |
| `async def` | `test_application_xml_allowed` |
| `async def` | `test_application_yaml_allowed` |
| `async def` | `test_application_x_yaml_allowed` |
| `async def` | `test_non_2xx_status_raises_error` |
| `async def` | `test_server_error_raises_error` |
| `async def` | `test_urlfetcherror_has_code_attribute` |
| `def` | `test_urlfetcherror_construction` |
| `async def` | `test_identity_encoding_controls_keep_request_pinning` |
| `async def` | `test_encoded_response_rejected_before_iteration_or_decoder` |
| `async def` | `test_gzip_expansion_rejected_before_decompression` |
| `async def` | `test_an_http_error_is_not_reported_as_a_private_address` |
| `async def` | `test_a_failed_connection_is_not_reported_as_a_private_address` |
| `def` | `test_an_unknown_host_is_not_reported_as_a_private_address` |
| `def` | `_resolve_to` |
| `async def` | `test_the_next_address_is_used_if_one_does_not_accept_a_connection` |
| `async def` | `test_an_answer_of_the_first_address_is_final` |
| `async def` | `test_the_encoding_named_in_the_document_is_used` |

#### `test_url_fetcher_deadline.py`

Deadline and cancellation of a fetch, and the limited number of DNS threads.

| Kind | Name |
|------|------|
| `async def` | `_until` |
| `def` | `lane` |
| `class` | `_Body` |
| `def` | `_transport` |
| `async def` | `test_deadline_and_external_cancel_at_each_phase` |
| `async def` | `test_plain_success_closes_body` |
| `async def` | `test_public_deadline_stops_finite_drip` |
| `async def` | `test_abandoned_dns_holds_capacity_but_not_default_executor` |
| `async def` | `test_worker_exception_and_start_failure_restore_slots` |
| `async def` | `test_cancelled_future_ignores_queued_publication` |
| `def` | `test_closed_origin_loop_releases_slot` |
| `async def` | `test_completed_child_external_cancel_race_keeps_cancel` |
| `def` | `test_permanently_blocked_dns_child_exits_without_executor_join` |

#### `test_url_fetcher_ip_pinning.py`

``fetch_url`` connects to the IP address that it has validated.

| Kind | Name |
|------|------|
| `def` | `_fake_getaddrinfo_for` |
| `class` | `TestPinRequest` |
| `class` | `TestFetchUrlPinsConnection` |

#### `test_url_fetcher_nonblocking.py`

``fetch_url`` resolves DNS names outside the event loop.

| Kind | Name |
|------|------|
| `async def` | `test_dns_resolution_does_not_block_event_loop` |

#### `test_url_fetcher_size_cap.py`

Size limit and https requirement of ``fetch_url``.

| Kind | Name |
|------|------|
| `def` | `_make_transport` |
| `class` | `TestSizeCap` |
| `class` | `TestScheme` |

#### `test_url_fetcher_ssrf_hardening.py`

Protection of the URL fetcher against SSRF: special addresses, DNS changes and internal names.

| Kind | Name |
|------|------|
| `def` | `_make_transport` |
| `def` | `_fake_getaddrinfo_for` |
| `class` | `TestIPv4MappedIPv6Normalisation` |
| `class` | `TestDNSRebindingDetection` |
| `class` | `TestBlockedHostnamePreCheck` |
| `class` | `TestInternalTLDBlock` |

#### `test_ux_improvements.py`

Recommended fidelity levels, suggestions in error messages and estimates of the compression.

| Kind | Name |
|------|------|
| `class` | `TestFidelityAdvisor` |
| `class` | `TestSmartError` |
| `class` | `TestCompressionAdvisor` |
| `class` | `TestUXIntegration` |

#### `test_validation_hooks_file_id.py`

Identifiers such as ``src/auth.py`` and ``doc-auth-layer`` are valid document identifiers.

| Kind | Name |
|------|------|
| `class` | `TestIngestFileIdCharacterClass` |

#### `test_version_manager.py`

Versions, comparisons with the current file, damaged files and statistics of VersionManager.

| Kind | Name |
|------|------|
| `class` | `TestVersionManager` |
| `def` | `test_versions_are_found_by_number_after_old_ones_are_removed` |
| `def` | `test_start_message_names_the_default_directory` |
| `def` | `test_prune_waits_for_other_changes` |

#### `test_visualization.py`

Output of graphs as text, JSON, GraphML and HTML, and explanations of compression decisions.

| Kind | Name |
|------|------|
| `def` | `compressor` |
| `def` | `sample_document` |
| `async def` | `ingested_document` |
| `def` | `visualizer` |
| `class` | `TestASCIIRendering` |
| `class` | `TestJSONExport` |
| `class` | `TestGraphMLExport` |
| `class` | `TestHTMLVisualization` |
| `class` | `TestCompressionDecisionExplanation` |
| `class` | `TestMCPToolIntegration` |
| `def` | `test_unknown_document_is_reported_with_a_suggestion` |
| `def` | `test_invalid_graph_options_are_not_reported_as_a_missing_document` |
| `def` | `test_omitted_edges_are_those_of_the_listed_nodes` |
| `def` | `test_exports_of_a_document_with_control_characters_and_markup` |

#### `test_web_connector.py`

The web connector converts pages to documents.

| Kind | Name |
|------|------|
| `def` | `test_collects_pages_into_documents` |

#### `test_wiring_integration.py`

Optional modules in the compression pipeline and in the tools, and the texts of ``tool_help``.

| Kind | Name |
|------|------|
| `def` | `compressor` |
| `def` | `sample_text` |
| `def` | `handler_context` |
| `class` | `TestCompressorInitialization` |
| `class` | `TestIngestWiring` |
| `class` | `TestSkeletonWiring` |
| `class` | `TestSearchWiring` |
| `class` | `TestToolsReturnResults` |
| `class` | `TestSemanticChunking` |
| `class` | `TestIntraDocRepetition` |
| `class` | `TestQueryAdaptive` |
| `class` | `TestWorkflowGuidance` |

#### `test_word_split.py`

Words of texts in different scripts, and the functions that compare them.

| Kind | Name |
|------|------|
| `def` | `test_words_of_every_script` |
| `def` | `test_the_keyword_search_finds_words_of_every_script` |
| `def` | `test_frequent_topics_contain_words_of_every_script` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
