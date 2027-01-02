# Folder guide: `src/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

Compression engine and MCP server of the gotcontext-server distribution.

_No top-level classes or functions._

#### `__main__.py`

Run the MCP server with ``python -m src``.

_No top-level classes or functions._

#### `account_registry.py`

Separate in-memory registries for each account and scope.

| Kind | Name |
|------|------|
| `def` | `full_scope` |
| `def` | `group_scope` |
| `def` | `owner_scope` |
| `def` | `has_own_store` |
| `def` | `without_scope` |
| `def` | `shared_store` |
| `def` | `account_digest` |
| `def` | `account_directory` |
| `def` | `scope_directory` |
| `def` | `account_scope` |
| `def` | `_log_removed_account` |
| `class` | `AccountObjects` |
| `class` | `_ScopedKey` |
| `class` | `AccountMapping` |

#### `ace_framework.py`

Playbooks of short guidelines that change with reported results.

| Kind | Name |
|------|------|
| `class` | `BulletType` |
| `class` | `ACEBullet` |
| `class` | `ACEContext` |
| `class` | `ACEGenerator` |
| `class` | `ACEReflector` |
| `def` | `_is_same_guideline` |
| `def` | `add_or_merge_bullet` |
| `class` | `ACECurator` |
| `class` | `ACEFramework` |

#### `acon_rule_optimizer.py`

Proposes compression rules from recorded failures and tests them.

| Kind | Name |
|------|------|
| `class` | `CandidateRuleDiff` |
| `class` | `HeldOutFixture` |
| `class` | `OptimizationResult` |
| `def` | `_hint_keywords` |
| `def` | `_apply_rules_to_fixture` |
| `def` | `default_fixture_evaluator` |
| `class` | `AconRuleOptimizer` |

#### `adaptive_rate_allocator.py`

Choose how much of a document the skeleton shows, based on the free context window.

| Kind | Name |
|------|------|
| `def` | `_load_torch` |
| `class` | `_NumpyRateAllocator` |
| `def` | `_build_adaptive_rate_allocator_cls` |
| `class` | `ContextWindowAdapter` |
| `class` | `MultiLevelSemanticEncoder` |
| `def` | `__getattr__` |

#### `afm.py`

Adaptive focus memory (AFM) for dialogues.

| Kind | Name |
|------|------|
| `def` | `__getattr__` |
| `class` | `FidelityLevel` |
| `class` | `ImportanceLevel` |
| `class` | `Message` |
| `class` | `AFMConfig` |
| `class` | `PackingStats` |
| `class` | `TokenCounter` |
| `class` | `Compressor` |
| `class` | `HeuristicCompressor` |
| `class` | `LLMCompressor` |
| `class` | `Embedder` |
| `class` | `SentenceTransformerEmbedder` |
| `class` | `HashingEmbedder` |
| `def` | `_keyword_pattern` |
| `class` | `ImportanceClassifier` |
| `class` | `FocusManager` |

#### `atomic_io.py`

Replace files without leaving partial content after a failure.

| Kind | Name |
|------|------|
| `def` | `replacing` |
| `def` | `read_json` |
| `def` | `write_json` |

#### `attention_pruning.py`

Select the nodes that are most similar to a query.

| Kind | Name |
|------|------|
| `def` | `score_nodes_by_relevance` |
| `def` | `prune_by_relevance` |

#### `batch_manager.py`

Ingest several documents at the same time.

| Kind | Name |
|------|------|
| `class` | `BatchDocument` |
| `class` | `BatchResult` |
| `class` | `BatchProgress` |
| `class` | `BatchProgressTracker` |
| `class` | `BatchCompressionManager` |
| `async def` | `batch_ingest_from_dict` |
| `async def` | `batch_ingest_from_files` |

#### `bearer_auth.py`

Check of the shared bearer token in HTTP requests.

| Kind | Name |
|------|------|
| `def` | `is_valid_bearer` |

#### `benchmark_guard.py`

Compare benchmark reports with the stored limits.

| Kind | Name |
|------|------|
| `class` | `GuardViolation` |
| `def` | `load_json` |
| `def` | `evaluate_report_against_thresholds` |

#### `benchmark_harness.py`

Measure the compression of fixed test documents and write a JSON report.

| Kind | Name |
|------|------|
| `class` | `BenchmarkCase` |
| `class` | `BenchmarkResult` |
| `class` | `BenchmarkSummary` |
| `class` | `BenchmarkExecutionDetail` |
| `def` | `_project_root` |
| `def` | `default_corpus_path` |
| `def` | `load_benchmark_cases` |
| `def` | `_savings_pct` |
| `def` | `_f1` |
| `def` | `_quality_overlap_metrics` |
| `def` | `run_benchmark_cases_detailed` |
| `def` | `_mean` |
| `def` | `run_benchmark_cases` |
| `def` | `summarize_details` |
| `def` | `filter_cases` |
| `def` | `summary_to_dict` |
| `def` | `write_summary` |
| `def` | `run_method_comparison` |

#### `blind_spot_detector.py`

Find relevant passages that an AI response did not take into account.

| Kind | Name |
|------|------|
| `class` | `BlindSpot` |
| `class` | `BlindSpotReport` |
| `class` | `BlindSpotDetector` |
| `class` | `HaloEffectDetector` |

#### `bm25_utils.py`

BM25 keyword scores, and the test for queries that benefit from them.

| Kind | Name |
|------|------|
| `def` | `bm25_idf` |
| `def` | `bm25_term_freq_with_stemming` |
| `def` | `_query_has_quoted_phrase` |
| `def` | `query_has_lexical_shape` |
| `def` | `bm25_top1_is_discriminative` |
| `def` | `bm25_scores` |

#### `bounded_registry.py`

Dictionary with a maximum number of entries.

| Kind | Name |
|------|------|
| `class` | `BoundedDict` |

#### `budget_monitor.py`

Compare the token usage with limits for the session, the day and the month.

| Kind | Name |
|------|------|
| `class` | `BudgetLimit` |
| `class` | `BudgetCheckResult` |
| `class` | `TokenBudgetMonitor` |
| `def` | `create_budget_monitor` |

#### `bundle_distiller.py`

Create handoff bundles, which pass the compressed state of a document to another agent.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `def` | `_search_results` |
| `def` | `_context_block` |
| `def` | `_replay_text` |
| `def` | `distill_handoff_bundle` |

#### `cache_compatibility.py`

Advice on prompt caching for a combination of model and client.

| Kind | Name |
|------|------|
| `def` | `_normalize_harness` |
| `def` | `assess_cache_compatibility` |

#### `cache_diagnostics.py`

Find the cause of a prompt cache miss by comparing the expected prefix with the sent prefix.

| Kind | Name |
|------|------|
| `def` | `_hash_text` |
| `def` | `_normalize_line_endings` |
| `def` | `_find_numeric_field` |
| `def` | `_diff_preview` |
| `def` | `extract_section_order` |
| `def` | `_extract_sections` |
| `def` | `_normalize_blank_lines` |
| `def` | `_normalize_json_content` |
| `def` | `_normalize_text_content` |
| `def` | `detect_semantic_equivalence_drift` |
| `def` | `detect_section_interleaving` |
| `def` | `_cache_shortfall` |
| `def` | `diagnose_cache_miss` |

#### `cache_economics.py`

Calculate the cost of prompts with the prices that providers charge for prompt caching.

| Kind | Name |
|------|------|
| `class` | `ProviderCacheProfile` |
| `def` | `_profile_for_model` |
| `def` | `get_provider_cache_profile` |
| `class` | `ExplainAnalyzeTrace` |
| `def` | `_get_encoder` |
| `def` | `_segment_cache_key` |
| `def` | `_count_segment_tokens` |
| `def` | `_count_tokens` |
| `def` | `compute_crossover_hit_rate` |
| `def` | `compute_tier_preserving_max_ratio` |
| `def` | `bill_prefix_turn` |

#### `cache_strategy_advisor.py`

Advice on prompt caching for the provider of a model.

| Kind | Name |
|------|------|
| `class` | `CacheStrategy` |
| `def` | `_gemini_caches_automatically` |
| `def` | `advise_cache_strategy` |
| `def` | `_provider_strategy` |

#### `cli_generic_cleanup.py`

Remove repetition from command output whose type is unknown.

| Kind | Name |
|------|------|
| `def` | `_char_savings_pct` |
| `def` | `_looks_like_json_value_shape` |
| `def` | `_is_structured_line` |
| `def` | `_is_collapsible_content_line` |
| `def` | `_strip_progress_noise_lines` |
| `def` | `_flush_dup_run` |
| `def` | `_collapse_exact_dup_runs` |
| `def` | `_mask_line` |
| `def` | `_has_distinct_identifier` |
| `def` | `_flush_masked_run` |
| `def` | `_collapse_masked_near_dup_runs` |
| `def` | `_classify_line_kind` |
| `def` | `_group_frame_units` |
| `def` | `_elide_stack_frame_blocks` |
| `def` | `_collapse_blank_runs` |
| `def` | `_drop_timestamp_only_lines` |

#### `cli_output_filters.py`

Filters for the output of test runners, package managers, linters, Git, Docker and ``tree``.

| Kind | Name |
|------|------|
| `def` | `filter_test_output` |
| `def` | `_take_entry` |
| `def` | `filter_install_output` |
| `def` | `filter_lint_output` |
| `def` | `_list_places` |
| `def` | `_json_lint_issues` |
| `def` | `filter_git_diff` |
| `def` | `_describe_file` |
| `def` | `_diff_name` |
| `def` | `filter_git_status` |
| `def` | `filter_docker_tables` |
| `def` | `is_path_list` |
| `def` | `filter_tree` |
| `def` | `filter_progress` |

#### `cli_output_optimizer.py`

Filter the output of command-line programs before it enters the context window.

| Kind | Name |
|------|------|
| `class` | `FilterResult` |
| `def` | `_cached_which_rtk` |
| `class` | `CLIOutputOptimizer` |

#### `cli_problem_lines.py`

Find the lines of command output that report a problem.

| Kind | Name |
|------|------|
| `def` | `is_problem` |
| `def` | `find_problems` |
| `def` | `missing_problems` |
| `def` | `shorten` |

#### `client_config.py`

Compression settings that depend on the context window of a model.

| Kind | Name |
|------|------|
| `def` | `_detect_provider` |
| `def` | `get_recommended_ratio` |
| `def` | `_context_window` |
| `class` | `ClientConfig` |
| `class` | `SessionConfigStore` |

#### `code_budget_knapsack.py`

Select the parts of a source file that are worth the most within a token budget.

| Kind | Name |
|------|------|
| `def` | `_get_estimator` |
| `def` | `estimate_code_tokens` |
| `class` | `CodeBlockItem` |
| `class` | `KnapsackTooLargeError` |
| `class` | `KnapsackResult` |
| `def` | `solve_knapsack_exact` |
| `def` | `_select_by_density` |
| `def` | `_classify_stmt` |
| `def` | `_tokenize_terms` |
| `def` | `_score_block` |
| `def` | `_slice_lines` |
| `def` | `_collect_block` |
| `def` | `_finalize_blocks` |
| `def` | `_first_line` |
| `def` | `_collect_signature` |
| `def` | `_shares_line_with_signature` |
| `def` | `_partition_body` |
| `def` | `_is_docstring` |
| `def` | `_partition_function` |
| `def` | `partition_ast_blocks` |
| `def` | `compress_code_with_knapsack` |

#### `code_compression_adapter.py`

Common interface of the text compressor and the code compressor.

| Kind | Name |
|------|------|
| `def` | `_excerpt` |
| `class` | `AdapterNode` |
| `class` | `CodeCompressionAdapter` |

#### `code_compressor.py`

Semantic compression of source code.

| Kind | Name |
|------|------|
| `def` | `_jsdoc_before` |
| `def` | `_source_lines` |
| `def` | `_lines_text` |
| `def` | `_definition_lines` |
| `def` | `_signature` |
| `def` | `_remaining_blocks` |
| `def` | `_with_unique_ids` |
| `def` | `_ast_qualname` |
| `class` | `CodeLanguage` |
| `class` | `CodeChunk` |
| `class` | `CodeSemanticCompressor` |

#### `code_flow_graph.py`

Summarize the control flow and data flow of Python functions, and compare two versions of code.

| Kind | Name |
|------|------|
| `class` | `FunctionFlowSummary` |
| `class` | `FlowDeltaReport` |
| `def` | `_call_name` |
| `def` | `_iter_enclosing_nodes` |
| `def` | `_collect_expr_names` |
| `def` | `_suppresses_exceptions` |
| `def` | `_matches_every_value` |
| `def` | `_find_unreachable_in_stmts` |
| `def` | `_case_conditions` |
| `def` | `_summarize_function` |
| `def` | `_property_method` |
| `def` | `_nested_statements` |
| `def` | `_walk_functions` |
| `def` | `extract_code_flow` |
| `def` | `_validate_non_negative_int` |
| `def` | `_validate_str_collection` |
| `def` | `_validate_expected_changes` |
| `def` | `_lost_elements` |
| `def` | `_unmet_expectations` |
| `def` | `_unmet_constraints` |
| `def` | `_new_unreachable_lines` |
| `def` | `verify_code_flow_delta` |

#### `compression_advisor.py`

Estimate the size of a skeleton before a document is ingested.

| Kind | Name |
|------|------|
| `def` | `estimate_skeleton_tokens` |
| `def` | `estimate_skeleton` |
| `class` | `CompressionEstimate` |
| `class` | `CompressionAdvisor` |
| `def` | `estimate_compression_size` |

#### `compression_pipeline.py`

Stages that produce the skeleton for the read_skeleton tool.

| Kind | Name |
|------|------|
| `def` | `_resolve_auto_mode` |
| `def` | `_extract_h1_query` |
| `def` | `_generate_skeleton` |
| `def` | `_stage_payload` |
| `def` | `run_read_skeleton_pipeline` |

#### `compression_presets.py`

Named compression settings for common tasks.

| Kind | Name |
|------|------|
| `class` | `CompressionPreset` |
| `def` | `get_preset` |
| `def` | `list_presets` |

#### `compression_profiles.py`

Named compression profiles.

| Kind | Name |
|------|------|
| `class` | `CompressionProfile` |
| `def` | `_build_profile` |
| `def` | `get_profile` |
| `def` | `get_default_profile` |
| `def` | `list_profiles` |
| `class` | `ProfileManager` |
| `def` | `apply_urgency` |
| `def` | `apply_profile` |
| `def` | `auto_select_profile` |

#### `compression_replay.py`

Record the settings and results of compressions and recommend settings by content type.

| Kind | Name |
|------|------|
| `class` | `CompressionReplayLog` |

#### `compression_rewards.py`

Quality score of a compression, calculated from five components.

| Kind | Name |
|------|------|
| `class` | `RewardComponent` |
| `class` | `SchemaValidationResult` |
| `class` | `SemanticPreservationResult` |
| `class` | `FidelityAdherenceResult` |
| `class` | `CompositionIntegrityResult` |
| `class` | `MemoryDisciplineResult` |
| `class` | `CompressionReward` |
| `class` | `CompressionRewardCalculator` |
| `class` | `ProgressiveRewardShaper` |

#### `compression_verifier.py`

Check the input and output of a compression against a contract.

| Kind | Name |
|------|------|
| `class` | `ContractType` |
| `class` | `ContractViolation` |
| `class` | `VerificationResult` |
| `class` | `CompressionContract` |
| `class` | `CompressionVerifier` |
| `class` | `BatchVerifier` |

#### `connector_registry.py`

Registry of connector types and of the feeds that use them.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `class` | `ConnectorFeedRecord` |
| `class` | `ConnectorRegistry` |

#### `constants.py`

Default values and limits. Many can be changed with environment variables.

| Kind | Name |
|------|------|
| `def` | `get_model_revision` |
| `def` | `get_semantic_chunk_boundary_threshold` |
| `def` | `get_evidence_similarity_threshold` |
| `def` | `search_ranking_from_env` |

#### `context_advisor.py`

Recommend models, documents to remove and a strategy from the token counts of all documents.

| Kind | Name |
|------|------|
| `def` | `advise_context` |

#### `context_blocks.py`

Combine the facts, the history and the skeleton of a document in one block.

| Kind | Name |
|------|------|
| `def` | `build_context_block` |

#### `context_decay.py`

Track when documents were last used, and score them by age and frequency of use.

| Kind | Name |
|------|------|
| `class` | `AccessTracker` |
| `def` | `compute_decay_score` |

#### `context_visibility.py`

Hide tool outputs behind short placeholders and restore them on request.

| Kind | Name |
|------|------|
| `class` | `ContextHandle` |
| `class` | `ManageContextRequest` |
| `def` | `format_hidden_handle` |
| `class` | `ContextVisibilityManager` |

#### `cross_encoder_scorer.py`

Cross-encoder that scores the relevance of documents to a query, for reranking.

| Kind | Name |
|------|------|
| `class` | `_LoadedState` |
| `class` | `CrossEncoderScorer` |

#### `data_dir.py`

Location of the data directory that all stores use.

| Kind | Name |
|------|------|
| `def` | `data_path` |
| `def` | `data_disk_path` |

#### `dataset_registry.py`

Registry of the named datasets for experiment runs.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `def` | `_case_from_mapping` |
| `class` | `DatasetRecord` |
| `class` | `DatasetRegistry` |

#### `dead_code_detector.py`

Find Python files that no other file in a directory imports.

| Kind | Name |
|------|------|
| `class` | `DeadCodeReport` |
| `def` | `_token_estimator` |
| `def` | `_extract_imports` |
| `def` | `_extract_imports_from_text` |
| `def` | `_module_name_to_possible_files` |
| `def` | `_find_module` |
| `def` | `_is_package` |
| `def` | `_above_package` |
| `def` | `_import_roots` |
| `def` | `_is_entry_point` |
| `def` | `_is_never_dead` |
| `def` | `detect_dead_files` |

#### `diff_reread.py`

Return only the changes when a session reads a file again.

| Kind | Name |
|------|------|
| `def` | `reconstruct_from_diff` |
| `def` | `_format_unified_diff` |
| `class` | `SessionDiffTracker` |

#### `document_codec.py`

Convert the nodes of a document to and from data that can be saved as JSON.

| Kind | Name |
|------|------|
| `def` | `serialize_chunks` |
| `def` | `deserialize_chunks` |

#### `embedding_cache.py`

In-memory cache for embeddings that can be saved to disk.

| Kind | Name |
|------|------|
| `def` | `_persist_cache_at_exit` |
| `class` | `LRUEmbeddingCache` |
| `def` | `get_embedding_cache` |

#### `embeddings.py`

Shared access to the embedding models.

| Kind | Name |
|------|------|
| `def` | `_sentence_transformer_cls` |
| `def` | `__getattr__` |
| `class` | `_EmbeddingManagerAdapter` |
| `class` | `EmbeddingTier` |
| `def` | `_tier_from_env` |
| `class` | `EmbeddingManager` |
| `def` | `get_embedding_manager` |
| `def` | `embedding_dimension` |

#### `embeddings_onnx.py`

Text embeddings with ONNX Runtime on the CPU.

| Kind | Name |
|------|------|
| `def` | `_uses_cls_pooling` |
| `class` | `ONNXEmbeddingManager` |
| `def` | `get_onnx_embedding_manager` |

#### `embeddings_tfidf.py`

TF-IDF vectors from scikit-learn as an alternative to neural embeddings.

| Kind | Name |
|------|------|
| `class` | `TFIDFEmbeddingManager` |
| `def` | `get_tfidf_embedding_manager` |

#### `env_settings.py`

Numbers that the server reads from environment variables.

| Kind | Name |
|------|------|
| `def` | `env_int` |
| `def` | `env_float` |

#### `error_helpers.py`

Error messages that suggest similar values.

| Kind | Name |
|------|------|
| `class` | `SmartError` |
| `def` | `suggest_file_id` |
| `def` | `suggest_node_id` |
| `def` | `suggest_enum` |

#### `error_types.py`

Exceptions for timeouts, circuit breakers, retries and rate limits.

| Kind | Name |
|------|------|
| `class` | `ReliabilityError` |
| `class` | `OperationTimeoutError` |
| `class` | `CircuitBreakerOpenError` |
| `class` | `RetryExhaustedError` |
| `class` | `RateLimitExceededError` |
| `class` | `GracefulDegradationError` |

#### `evidence_bundle.py`

Records of compression operations.

| Kind | Name |
|------|------|
| `class` | `EvidenceBundle` |
| `class` | `EvidenceStore` |
| `def` | `get_evidence_store` |
| `def` | `reset_evidence_store` |

#### `evidence_types.py`

Contract checks and quality metrics of evidence bundles.

| Kind | Name |
|------|------|
| `class` | `ContractStatus` |
| `class` | `ContractCheck` |
| `class` | `ContractResult` |
| `class` | `QualityMetrics` |

#### `experience_synthesis.py`

Generate documents, dialogues and playbooks that test unusual input.

| Kind | Name |
|------|------|
| `class` | `TestCategory` |
| `class` | `SyntheticDocument` |
| `class` | `StressTestResult` |
| `class` | `BoundaryTestSuite` |
| `class` | `ExperienceSynthesizer` |

#### `experiment_tracker.py`

Runs of benchmark datasets with their verification and reward scores.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `class` | `ExperimentRunRecord` |
| `class` | `ExperimentTracker` |

#### `export_paths.py`

Destinations for the files that MCP tools write on behalf of a caller.

| Kind | Name |
|------|------|
| `def` | `export_dir` |
| `def` | `reserved_export_path` |

#### `extractive_baseline.py`

Compression that keeps whole sentences of a text.

| Kind | Name |
|------|------|
| `class` | `ExtractiveCompressor` |

#### `extractive_lora_adapter.py`

Optional client for a local model that extracts relevant lines.

| Kind | Name |
|------|------|
| `class` | `_NoRedirectHandler` |
| `def` | `_verify_resolved_loopback` |
| `def` | `validate_loopback_url` |
| `class` | `ExtractivePrunerConfig` |
| `def` | `_intent_budget` |
| `def` | `check_extractiveness` |
| `class` | `ExtractivePruneResult` |
| `class` | `ExtractiveLoRAAdapter` |

#### `fidelity_advisor.py`

Recommend a fidelity level for reading nodes of a compressed document.

| Kind | Name |
|------|------|
| `class` | `UseCase` |
| `class` | `FidelityRecommendation` |
| `class` | `FidelityAdvisor` |
| `def` | `recommend_fidelity` |

#### `fidelity_scoring.py`

Score a compression from 0 to 1 by the similarity of the embeddings before and after it.

| Kind | Name |
|------|------|
| `def` | `compute_fidelity_score` |

#### `file_sync_manager.py`

Detect when a cached document differs from its source file on disk.

| Kind | Name |
|------|------|
| `class` | `FileMetadata` |
| `class` | `FileSyncManager` |

#### `filter_rules.py`

Rules from TOML files that filter the output of commands.

| Kind | Name |
|------|------|
| `class` | `FilterRule` |
| `class` | `InlineTest` |
| `class` | `FilterRuleSet` |
| `class` | `FilterRuleEngine` |

#### `generative_rewrite.py`

Create prompts with which a client can ask its language model to rewrite a text.

| Kind | Name |
|------|------|
| `def` | `_estimate_tokens` |
| `def` | `generate_rewrite_prompt` |

#### `graph_visualizer.py`

Render the semantic graph of a document as text, JSON, HTML or GraphML.

| Kind | Name |
|------|------|
| `class` | `VisualizationConfig` |
| `class` | `GraphVisualizer` |

#### `health.py`

Health checks for the HTTP server.

| Kind | Name |
|------|------|
| `def` | `_format_time` |
| `class` | `HealthStatus` |
| `class` | `ComponentHealth` |
| `class` | `HealthChecker` |
| `def` | `get_health` |

#### `history_compaction.py`

Shorten the old turns of a conversation to fit a token budget.

| Kind | Name |
|------|------|
| `def` | `_count_tokens` |
| `def` | `_render_messages` |
| `def` | `compact_conversation_history` |

#### `html_markdown.py`

Convert the HTML of a documentation page to Markdown with the standard library.

| Kind | Name |
|------|------|
| `class` | `_MarkdownBuilder` |
| `def` | `html_to_markdown` |

#### `http_server.py`

Optional HTTP server for health checks and Prometheus metrics.

| Kind | Name |
|------|------|
| `async def` | `handle_liveness` |
| `async def` | `handle_readiness` |
| `async def` | `handle_diagnostics` |
| `async def` | `handle_metrics` |
| `async def` | `handle_root` |
| `async def` | `create_app` |
| `async def` | `start_http_server` |
| `def` | `is_http_enabled` |
| `def` | `get_http_config` |

#### `identifier_preservation.py`

Keep identifiers in compressed tool output.

| Kind | Name |
|------|------|
| `def` | `extract_critical_identifiers` |
| `def` | `apply_identifier_guard` |

#### `identity_scope.py`

Document identifiers that contain the scope of a tenant.

| Kind | Name |
|------|------|
| `def` | `_encode` |
| `def` | `_decode` |
| `def` | `_scope_values` |
| `def` | `compose_scoped_file_id` |
| `def` | `parse_scoped_file_id` |
| `def` | `display_file_id` |
| `def` | `has_scope` |
| `def` | `scope_matches` |
| `def` | `_decode_strict` |
| `def` | `_validate_decoded_file_id` |
| `def` | `parse_scoped_file_id_strict` |
| `def` | `storage_key_for_canonical_id` |

#### `intra_doc_dedup.py`

Detection of passages in a document that say nearly the same.

| Kind | Name |
|------|------|
| `def` | `pick_diverse` |
| `def` | `find_intra_duplicates` |
| `def` | `collapse_redundant_nodes` |

#### `knowledge_compiler.py`

Compile stored memories into Markdown articles and an index.

| Kind | Name |
|------|------|
| `def` | `_normalize` |
| `def` | `_file_name` |
| `def` | `_utc_now_iso` |
| `class` | `ConceptArticle` |
| `class` | `CompilationResult` |
| `class` | `KnowledgeCompiler` |

#### `knowledge_lint.py`

Checks of stored memories and ACE bullets for quality problems.

| Kind | Name |
|------|------|
| `def` | `_similarity` |
| `def` | `_letter_groups` |
| `def` | `_negation_sides` |
| `def` | `_parse_iso` |
| `class` | `LintFinding` |
| `class` | `LintReport` |
| `class` | `KnowledgeLinter` |

#### `mcp_http.py`

MCP over Streamable HTTP, for clients that cannot start the server themselves.

| Kind | Name |
|------|------|
| `class` | `McpHttpSettings` |
| `class` | `_RequireToken` |
| `class` | `_McpEndpoint` |
| `def` | `_ignore` |
| `async def` | `serve_mcp_http` |

#### `mcp_install.py`

Add the MCP server to the configuration of a client, remove it or print the configuration.

| Kind | Name |
|------|------|
| `def` | `repo_root` |
| `def` | `detect_claude_config_path` |
| `def` | `detect_project_mcp_config_path` |
| `def` | `_earlier_project_config_path` |
| `def` | `detect_server_command` |
| `def` | `resolve_project_root_for_cli` |
| `def` | `recommend_setup_target` |
| `def` | `build_status_report` |
| `def` | `build_server_config` |
| `def` | `render_mcp_config` |
| `def` | `merge_mcp_server` |
| `def` | `remove_mcp_server` |
| `def` | `load_existing_config` |
| `def` | `_write_text` |
| `def` | `_write_config` |
| `def` | `inspect_mcp_installation` |
| `def` | `write_merged_mcp_config` |
| `def` | `remove_mcp_server_from_file` |
| `def` | `install_mcp` |
| `def` | `uninstall_mcp` |
| `def` | `install_project_mcp` |
| `def` | `uninstall_project_mcp` |
| `def` | `install_portable_project_mcp` |
| `def` | `detect_agent_config_path` |
| `def` | `_build_agents_md_section` |
| `def` | `_find_agents_md_section` |
| `def` | `_read_agents_md` |
| `def` | `_install_agents_md` |
| `def` | `_uninstall_agents_md` |
| `def` | `codex_registration` |
| `def` | `_vscode_server_config` |
| `def` | `install_agent_config` |
| `def` | `uninstall_agent_config` |
| `def` | `inspect_all_agents` |
| `def` | `build_arg_parser` |
| `def` | `_format_all_agents_report` |
| `def` | `main` |
| `def` | `_print_config` |
| `def` | `_run` |

#### `media_metadata.py`

Media types by file extension, and the sizes of files and payloads.

| Kind | Name |
|------|------|
| `def` | `detect_media_kind` |
| `def` | `inspect_media_path` |
| `def` | `summarize_payload_bytes` |

#### `memory_api.py`

Memories that a client stores, searches and deletes explicitly.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `def` | `_scope_request` |
| `def` | `_scope_matches` |
| `class` | `MemoryEntry` |
| `class` | `MemoryAPI` |

#### `memory_classifier.py`

Assign a category to an insight by keywords.

| Kind | Name |
|------|------|
| `class` | `ClassificationResult` |
| `def` | `classify_insight` |
| `def` | `classify_insights` |

#### `meta_tokens.py`

Reversible shortening of repetitive text, inspired by arXiv 2506.00307.

| Kind | Name |
|------|------|
| `class` | `MetaTokenEntry` |
| `class` | `MetaTokenResult` |
| `def` | `_saved_words` |
| `class` | `MetaTokenCompressor` |

#### `metrics.py`

Prometheus metrics of the server.

| Kind | Name |
|------|------|
| `class` | `TokenSavingsTelemetry` |
| `def` | `compute_cost_savings` |
| `class` | `MetricsCollector` |
| `class` | `NoOpMetricsCollector` |
| `def` | `get_metrics` |

#### `model_optimizer.py`

Recommendations for a model: fidelity level, output format, prompt caching and input cost.

| Kind | Name |
|------|------|
| `def` | `_find_numeric_field` |
| `def` | `_require_numeric_field` |
| `def` | `_find_provider_cache_read_tokens` |
| `def` | `summarize_provider_cache_usage` |
| `def` | `advise_cache_threshold` |
| `def` | `build_prompt_cache_key` |
| `def` | `optimize_for_model` |

#### `multi_level_skeleton.py`

Three versions of a document in one result: headline, summary and full text.

| Kind | Name |
|------|------|
| `def` | `generate_multi_level_skeleton` |

#### `multimodal_compressor.py`

Experimental graph of text, code and image items with similarity search.

| Kind | Name |
|------|------|
| `class` | `ModalityType` |
| `class` | `MultiModalNode` |
| `def` | `_as_text` |
| `def` | `_as_bytes` |
| `class` | `MultiModalCompressor` |

#### `multimodal_ingestion.py`

Ingest and search documents with text, code, images and transcripts.

| Kind | Name |
|------|------|
| `class` | `MultimodalProjectRecord` |
| `class` | `MultimodalIngestionService` |
| `def` | `build_multimodal_request` |
| `def` | `estimate_multimodal_payload_bytes` |

#### `node_identity.py`

Relations between node IDs and the documents that contain the nodes.

| Kind | Name |
|------|------|
| `def` | `extract_file_id_from_node` |
| `def` | `collect_file_ids` |
| `def` | `drop_document_chunks` |

#### `observability.py`

Tracing with OpenTelemetry.

| Kind | Name |
|------|------|
| `class` | `NoOpSpan` |
| `class` | `ObservabilityManager` |
| `def` | `get_observability` |
| `def` | `configure_observability` |

#### `outbound_address_policy.py`

Check that outbound requests go only to public unicast addresses.

| Kind | Name |
|------|------|
| `def` | `normalize_address` |
| `def` | `rejection_reason` |

#### `pagerank_numpy.py`

PageRank with NumPy for installations without SciPy.

| Kind | Name |
|------|------|
| `def` | `pagerank_numpy` |
| `def` | `compute_pagerank` |

#### `path_patterns.py`

Glob patterns for files in a directory tree.

| Kind | Name |
|------|------|
| `def` | `matches` |
| `def` | `_skip_wildcards` |
| `def` | `find_files` |
| `def` | `find_source_files` |

#### `path_validator.py`

Checks that a path from a client is inside an allowed directory (CWE-22).

| Kind | Name |
|------|------|
| `def` | `_is_within` |
| `def` | `local_access_rules` |
| `def` | `default_path_validator` |
| `class` | `PathValidator` |

#### `persistence.py`

Storage of documents, AFM conversations and file sync metadata.

| Kind | Name |
|------|------|
| `class` | `NameInUseError` |
| `class` | `PersistenceManager` |

#### `persistence_afm.py`

Store AFM conversations as JSON files.

| Kind | Name |
|------|------|
| `class` | `AFMHistoryFiles` |

#### `persistence_chroma.py`

Store documents in ChromaDB.

| Kind | Name |
|------|------|
| `def` | `_node_metadata` |
| `class` | `ChromaDocuments` |

#### `persistence_files.py`

Write files only inside the storage directory, and store graphs as JSON and NumPy files.

| Kind | Name |
|------|------|
| `class` | `ConfinedFiles` |

#### `persistence_messages.py`

Serialization of the message records used by AFM history.

| Kind | Name |
|------|------|
| `def` | `serialize_message` |
| `def` | `deserialize_message` |

#### `personalization.py`

User profiles that are calculated from stored memories.

| Kind | Name |
|------|------|
| `def` | `_extract_preferences` |
| `def` | `_extract_topics` |
| `def` | `build_user_profile` |
| `def` | `summarize_user_memories` |

#### `prompt_cache_audit.py`

Checks whether the sections of a prompt allow providers to cache its beginning.

| Kind | Name |
|------|------|
| `def` | `_normalize_sections` |
| `def` | `_render_sections` |
| `def` | `audit_prompt_cacheability` |

#### `prompt_cache_middleware.py`

Comparison of rendered prompts with the cache use that a provider reports.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `def` | `_hash_text` |
| `def` | `_first_difference_index` |
| `def` | `_extract_cached_tokens` |
| `class` | `PromptCacheExpectation` |
| `def` | `_is_same_template` |
| `class` | `PromptCacheMiddleware` |

#### `prompt_cache_stability_guard.py`

Arrangement and checks of prompt sections that keep the stable prefix cacheable.

| Kind | Name |
|------|------|
| `def` | `_resolve_volatility` |
| `def` | `cache_align_sections` |
| `def` | `evaluate_prompt_stability` |

#### `prompt_registry.py`

Registry of prompt templates with versions and deployment labels.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `def` | `_normalize_variables` |
| `def` | `_has_wide_format` |
| `def` | `_fill_placeholders` |
| `def` | `_stable_prefix_text` |
| `def` | `_stable_prefix_hash` |
| `def` | `_initial_stable_prefix_analysis` |
| `class` | `PromptVersion` |
| `class` | `PromptTemplateRecord` |
| `class` | `PromptRegistry` |

#### `provider_profiles.py`

Prices, context sizes and prompt cache rules of the supported models.

| Kind | Name |
|------|------|
| `class` | `ProviderProfile` |
| `def` | `get_provider_profile` |
| `def` | `list_provider_profiles` |

#### `provider_telemetry_normalizer.py`

Conversion of the cache telemetry of different providers to the same fields.

| Kind | Name |
|------|------|
| `def` | `_nested` |
| `def` | `normalize_cache_telemetry` |

#### `proxy_cli.py`

Command ``token-saver-proxy``, which runs the MCP proxy.

| Kind | Name |
|------|------|
| `def` | `_dict_to_tool` |
| `async def` | `_dispatch_tool_call` |
| `def` | `_build_parser` |
| `def` | `_upstream_environment` |
| `def` | `_split_trailing_options` |
| `def` | `parse_command_line` |
| `def` | `main` |

#### `quality_gate.py`

Graders that check whether a compressed text keeps the information of its source.

| Kind | Name |
|------|------|
| `class` | `GradeResult` |
| `def` | `grade_answerability` |
| `def` | `grade_byte_identity` |
| `def` | `grade_source_order` |
| `def` | `grade_modulate_region_roundtrip` |
| `class` | `UtilityFixtureLike` |
| `class` | `CorpusFixtureReport` |
| `class` | `CorpusReport` |
| `def` | `evaluate_compressor` |
| `def` | `identity_compressor` |
| `def` | `empty_compressor` |
| `def` | `first_paragraph_compressor` |

#### `quality_predictor.py`

Estimate the quality of a compression (0.0 to 1.0) without running it.

| Kind | Name |
|------|------|
| `class` | `QualityPredictor` |

#### `query_adaptive.py`

Compression ratios of document sections that depend on a query.

| Kind | Name |
|------|------|
| `def` | `compute_section_ratios` |

#### `rate_limiter.py`

Limit the rate of tool calls with token buckets.

| Kind | Name |
|------|------|
| `class` | `RateLimiter` |
| `def` | `build_rate_limiters` |
| `def` | `get_rate_limiter` |
| `def` | `configure_rate_limiter` |

#### `redaction.py`

Remove credentials from text and from structured fields before they are stored or logged.

| Kind | Name |
|------|------|
| `def` | `redact_secrets` |
| `def` | `is_private_field` |
| `def` | `redact_fields` |

#### `reliability.py`

Timeouts, circuit breakers and retries for asynchronous operations.

| Kind | Name |
|------|------|
| `class` | `TimeoutManager` |
| `class` | `CircuitBreaker` |
| `class` | `RetryPolicy` |

#### `reranker_gate.py`

Reranking of search results with a cross-encoder.

| Kind | Name |
|------|------|
| `class` | `RerankScorer` |
| `class` | `RerankConfig` |
| `def` | `rerank_candidates` |

#### `resource_manager.py`

Limits for stored documents and batches, and the monitoring of memory use.

| Kind | Name |
|------|------|
| `class` | `ReservationToken` |
| `class` | `ResourceLimits` |
| `class` | `ResourceManager` |

#### `response_formatter.py`

Limits the size of tool results and adds token estimates to them.

| Kind | Name |
|------|------|
| `def` | `cache_stable_format` |
| `def` | `_get_estimator` |
| `def` | `__getattr__` |
| `def` | `_serialized_size` |
| `def` | `_make_continuation_token` |
| `class` | `ResponseFormatter` |

#### `safe_identifier.py`

Checks of identifiers that callers supply.

| Kind | Name |
|------|------|
| `def` | `validate_scope_value` |
| `def` | `reserved_prefix_error` |
| `def` | `new_document_id_error` |
| `def` | `validate_safe_storage_id` |
| `def` | `file_id_for_path` |

#### `savings_dashboard.py`

Report of the tokens that compression saved in all sessions.

| Kind | Name |
|------|------|
| `class` | `AggregatedReport` |
| `class` | `SavingsDashboard` |
| `def` | `format_summary` |
| `def` | `format_daily` |
| `def` | `format_by_tool` |
| `def` | `format_cost` |
| `def` | `report_to_dict` |
| `def` | `report_to_csv` |
| `def` | `build_arg_parser` |
| `def` | `main` |

#### `savings_discover.py`

Estimate how many tokens compression would save for files or texts.

| Kind | Name |
|------|------|
| `class` | `SavingsOpportunity` |
| `class` | `DiscoveryReport` |
| `class` | `ContextAnalyzer` |
| `def` | `format_report` |

#### `savings_tracker.py`

Record of the tokens that compression saves, with estimates of their cost.

| Kind | Name |
|------|------|
| `class` | `SavingsEvent` |
| `class` | `SavingsReport` |
| `def` | `project_month` |
| `class` | `SavingsTracker` |

#### `scar_compressor.py`

Compress embeddings and rank search results with small neural networks.

| Kind | Name |
|------|------|
| `class` | `CompressionStats` |
| `class` | `LearnableSemanticCompressor` |
| `class` | `SemanticAlignmentModule` |
| `class` | `SCAREnhancedCompressor` |

#### `search_compress_pipeline.py`

Search for the files that match a query, then compress only those files.

| Kind | Name |
|------|------|
| `class` | `SearchCompressResult` |
| `def` | `_source_files` |
| `def` | `_glob_search` |
| `def` | `_count_tokens` |
| `def` | `search_then_compress` |

#### `segment_compression_cache.py`

Cache for the results of compressing text segments.

| Kind | Name |
|------|------|
| `def` | `_hash_value` |
| `class` | `SegmentCompressionCache` |

#### `semantic_chunking.py`

Splits text into chunks where the topic changes.

| Kind | Name |
|------|------|
| `def` | `_word_token_count` |
| `def` | `detect_semantic_boundaries` |
| `def` | `chunk_by_semantics` |

#### `semantic_compressor.py`

Semantic compressor for text: setup, chunking, summaries and the PageRank cache.

| Kind | Name |
|------|------|
| `def` | `_without_outer_space` |
| `class` | `SemanticCompressor` |

#### `semantic_compressor_ingest.py`

Document ingestion and skeleton generation for SemanticCompressor.

| Kind | Name |
|------|------|
| `class` | `SemanticCompressorIngestMixin` |

#### `semantic_compressor_retrieval.py`

Search, evidence retrieval and statistics for SemanticCompressor.

| Kind | Name |
|------|------|
| `def` | `_search_ranking` |
| `class` | `SemanticCompressorRetrievalMixin` |

#### `semantic_compressor_types.py`

Types, constants and helpers shared by the parts of the semantic compressor.

| Kind | Name |
|------|------|
| `def` | `_node_belongs_to_file` |
| `def` | `_query_needs_keywords` |
| `def` | `_strip_admonition_markers` |
| `class` | `FidelityLevel` |
| `class` | `SemanticNode` |
| `class` | `_TextEncoder` |
| `class` | `CompressorState` |
| `class` | `SkeletonResponse` |
| `class` | `EvidenceResult` |
| `class` | `DiffReingestionResult` |
| `def` | `compute_adaptive_ratio` |

#### `server.py`

MCP server that compresses documents and returns them at a requested level of detail.

| Kind | Name |
|------|------|
| `class` | `SemanticModulatorServer` |
| `async def` | `async_main` |
| `def` | `main` |

#### `session_journal.py`

Event journal of a session, from which its state is restored after a conversation was compacted.

| Kind | Name |
|------|------|
| `def` | `default_journal_dir` |
| `class` | `JournalEvent` |
| `class` | `SessionSummary` |
| `def` | `_journal_file_name` |
| `class` | `SessionJournal` |

#### `setup_cli.py`

Command that configures MCP clients for Token Saver.

| Kind | Name |
|------|------|
| `def` | `build_arg_parser` |
| `def` | `_selected_target` |
| `def` | `_apply_target` |
| `def` | `_remove_target` |
| `def` | `main` |
| `def` | `_run` |

#### `similarity.py`

Cosine similarity between the rows of matrices.

| Kind | Name |
|------|------|
| `def` | `_unit_normalize_rows` |
| `def` | `cosine_similarity` |
| `def` | `build_similarity_edges` |

#### `structural_summary.py`

Outline of a source file with its imports, classes and function signatures.

| Kind | Name |
|------|------|
| `class` | `StructuralSummary` |
| `def` | `generate_structural_summary` |
| `def` | `_count_lines` |
| `def` | `_detect_language` |
| `def` | `_summarize_python` |
| `def` | `_summarize_class` |
| `def` | `_function_signature` |
| `def` | `_parameter_str` |
| `def` | `_annotation_str` |
| `def` | `_name_str` |
| `def` | `_summarize_generic` |

#### `structured_bundles.py`

In-memory registry of handoff bundles.

| Kind | Name |
|------|------|
| `def` | `_utc_now` |
| `class` | `HandoffBundleRecord` |
| `class` | `HandoffBundleRegistry` |

#### `structured_content.py`

Detects JSON, JSON Lines and CSV and splits them into records.

| Kind | Name |
|------|------|
| `def` | `detect_structured_content` |
| `def` | `split_json_records` |
| `def` | `split_jsonl_records` |
| `def` | `split_csv_records` |
| `def` | `last_line_break` |
| `def` | `cut_before_records` |
| `def` | `group_parts_by_size` |

#### `structured_logging.py`

Structured logs as JSON or as text for people.

| Kind | Name |
|------|------|
| `def` | `_redact_context` |
| `class` | `JSONFormatter` |
| `class` | `HumanFormatter` |
| `class` | `StructuredLogger` |
| `def` | `configure_process_logs` |
| `def` | `configure_structlog` |
| `def` | `get_logger` |

#### `team_export.py`

Export of the savings of several team members as JSON, CSV or Prometheus metrics.

| Kind | Name |
|------|------|
| `class` | `TeamMemberStats` |
| `class` | `TeamReport` |
| `class` | `TeamExporter` |

#### `tee_recovery.py`

Store of original output, so that text removed by compression can be recovered.

| Kind | Name |
|------|------|
| `def` | `_get_token_estimator` |
| `def` | `_validate_entry_id` |
| `def` | `_is_sensitive_key` |
| `def` | `_redact_value` |
| `class` | `TeeEntry` |
| `class` | `TeeStore` |
| `def` | `get_default_tee_dir` |
| `def` | `create_tee_store` |

#### `temporal_graph.py`

History of the facts in documents, with the time at which each version became valid or invalid.

| Kind | Name |
|------|------|
| `def` | `coerce_timestamp` |
| `def` | `_parse_time` |
| `def` | `format_timestamp` |
| `class` | `TemporalFactVersion` |
| `class` | `TemporalEvent` |
| `class` | `TemporalGraph` |

#### `tensor_grep_integration.py`

Optional use of the tensor-grep command line tool (``tg``) for code search.

| Kind | Name |
|------|------|
| `class` | `TgInputError` |
| `def` | `sanitize_tg_positional` |
| `class` | `RepoMapResult` |
| `class` | `CodeSearchResult` |
| `class` | `ASTSearchResult` |
| `class` | `ContextRenderResult` |
| `class` | `ScanFinding` |
| `class` | `ScanResult` |
| `def` | `is_available` |
| `def` | `get_repo_map` |
| `def` | `_read_search_matches` |
| `def` | `code_search` |
| `def` | `ast_search` |
| `def` | `get_context_render` |
| `def` | `scan_ruleset` |

#### `text_chunking.py`

Split a text at its headings, paragraphs and sentences.

| Kind | Name |
|------|------|
| `def` | `split_after` |
| `def` | `split_paragraphs` |
| `def` | `split_at_headings` |

#### `text_files.py`

Read text files in the Unicode encodings that editors and shells write.

| Kind | Name |
|------|------|
| `def` | `read_text_file` |
| `def` | `without_byte_order_mark` |

#### `token_estimation.py`

Number of tokens in a text, counted with tiktoken or estimated from the number of characters.

| Kind | Name |
|------|------|
| `def` | `_load_tiktoken_encoder` |
| `def` | `_get_shared_tiktoken_encoder` |
| `def` | `encode_document_text` |
| `def` | `_text_cache_key` |
| `def` | `_count_tokens_with_encoder` |
| `class` | `TokenEstimator` |

#### `token_refiner.py`

Removal of words with little information from text.

| Kind | Name |
|------|------|
| `class` | `RefinedResult` |
| `class` | `MIGConfig` |
| `class` | `MIGScorer` |
| `class` | `TokenRefiner` |

#### `token_threshold.py`

Recommendations for compression that depend on how full the context window is.

| Kind | Name |
|------|------|
| `class` | `ContextBudgetResult` |
| `def` | `check_context_budget` |

#### `toon_serializer.py`

Compact text formats for rows of data and handoff bundles.

| Kind | Name |
|------|------|
| `class` | `OutputFormat` |
| `class` | `TOONSerializer` |
| `def` | `format_response` |
| `def` | `_decimal_ctx` |
| `def` | `_is_numeric_value` |
| `def` | `_to_decimal` |
| `def` | `_export_bound` |
| `def` | `quantize_numeric_columns` |
| `def` | `dequantize_numeric_columns` |
| `def` | `estimate_token_savings` |

#### `training_utils.py`

Training loop for the SCAR modules.

| Kind | Name |
|------|------|
| `class` | `TrainingConfig` |
| `class` | `SemanticCompressionDataset` |
| `class` | `AlignmentDataset` |
| `class` | `SCARTrainer` |
| `def` | `create_synthetic_training_data` |

#### `transcript_extractor.py`

Extract decisions, lessons and preferences from a conversation and store them as memories.

| Kind | Name |
|------|------|
| `class` | `ExtractionResult` |
| `def` | `_split_sentences` |
| `def` | `_has_signal` |
| `def` | `_strip_role_prefix` |
| `def` | `extract_insights` |
| `def` | `ingest_transcript` |

#### `types.py`

Types of the dictionaries that are passed to the handlers of the tools.

| Kind | Name |
|------|------|
| `class` | `HandlerContext` |
| `class` | `ToolArguments` |

#### `url_fetcher.py`

Downloads the document that the file_url argument of ingest_context names.

| Kind | Name |
|------|------|
| `class` | `URLFetchError` |
| `def` | `_normalize_ip_address` |
| `def` | `_is_private_ip` |
| `def` | `_is_blocked_hostname` |
| `def` | `_resolve_host` |
| `def` | `_check_resolved_ips` |
| `def` | `_resolve_and_check_host` |
| `def` | `_check_dns_rebinding` |
| `def` | `_connection_order` |
| `def` | `_pin_request` |
| `async def` | `_run_dns` |
| `async def` | `_stream_response_body` |
| `def` | `_declared_encoding` |
| `async def` | `_download` |
| `async def` | `fetch_url` |
| `async def` | `_fetch_url` |

#### `validation_hooks.py`

Checks of tool arguments that run before the handlers.

| Kind | Name |
|------|------|
| `def` | `_register` |
| `def` | `clean_arguments` |
| `def` | `_clean_value` |
| `def` | `_valid_text` |
| `def` | `validate_tool_input` |
| `def` | `_validate_search` |
| `def` | `_validate_ingest` |
| `def` | `_validate_modulate` |
| `def` | `_validate_multimodal` |
| `def` | `_validate_delete` |
| `def` | `_validate_batch_ingest` |

#### `version_manager.py`

Version history of ingested documents.

| Kind | Name |
|------|------|
| `class` | `DocumentVersion` |
| `class` | `VersionManager` |

#### `word_split.py`

Division of text into words, for every script.

| Kind | Name |
|------|------|
| `def` | `split_words` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
