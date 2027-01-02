# MCP tools guide

This guide describes every tool of the `full` profile. Use it to look up what a tool does, which parameters it accepts and what it returns. For installation and client configuration, read [Getting started](../getting-started/GETTING_STARTED.md).

The server has two profiles. `full` registers 130 tools. `core_stable` registers the seven tools in [Documents and retrieval](#documents-and-retrieval) and is the better choice when tool definitions take up too much of the context window. Set `MCP_TOOL_PROFILE` to choose one. To print the number of tools in each profile from a source checkout, run `python -m scripts.count_mcp_tools`.

In a client, call [`tool_help`](#tool_help) to read the same information without leaving the conversation.

## Basic workflow

The usual order is ingest, read, search, expand. The sample output below comes from [`benchmarks/corpus/medium.txt`](../../benchmarks/corpus/medium.txt), a specification of 4,062 tokens.

1. Store the document:

   ```json
   {"name": "ingest_context", "arguments": {"file_id": "queue", "text": "..."}}
   ```

   The result contains the token counts and a note when the document is too small to benefit:

   ```json
   {
     "status": "success",
     "file_id": "queue",
     "total_nodes": 37,
     "total_tokens": 4062,
     "skeleton_tokens": 1826,
     "compression_ratio": 2.2245345016429354,
     "token_savings_percent": 55.0
   }
   ```

2. Read the skeleton:

   ```json
   {"name": "read_skeleton", "arguments": {"file_id": "queue"}}
   ```

   The field `skeleton_text` contains the identifiers needed for the next steps:

   ```text
   === SEMANTIC SKELETON: queue ===
   Skeleton-Version: 2
   Total nodes: 18 | Skeleton nodes: 18
   Compression: 80% of content shown
   Hidden regions expand via modulate_region(node_id).

   [queue_n7] [rag:queue_n7] [ANCHOR] (importance: 0.651)
     Summary: 2.1 Workers Workers are stateless processes that poll the message broker for tasks, execute them, and store results.
     Key entities: Workers, Worker, Lifecycle
   ```

   This document has the structure of a report, so the mode `auto` selected `evidence_aware` and the skeleton shows 18 of the 37 nodes. The other nodes remain available through `search_semantic`. See [Selection modes](#selection-modes).

3. Search for the relevant section:

   ```json
   {"name": "search_semantic", "arguments": {"file_id": "queue", "query": "How often does the scheduler persist state?", "top_k": 3}}
   ```

   The first result is node `queue_n8` with a similarity of 0.786.

4. Read the exact text before you quote or edit it:

   ```json
   {"name": "modulate_region", "arguments": {"node_id": "queue_n8", "fidelity_level": "RAW"}}
   ```

## Common behavior

### Scope fields

`workspace_id`, `user_id`, `agent_id` and `session_id` are optional text fields that divide stored data into groups: documents, memories, playbooks, prompt templates, datasets, experiment runs, saved outputs, settings and savings. A document stored with a scope can only be read with the same scope. `list_documents`, `search_semantic` and `search_timeline` accept a part of the scope and return everything that matches it. Without scope fields, a tool uses only data that was stored without a scope.

Settings from `configure_for_client` and `set_compression_profile` that a session has without a workspace, user or agent also apply to its calls with these fields, until the scope has its own settings.

Scope fields organize data. They are not access control, because the client chooses the values. Read [Multi-tenant deployment](../deployment/SAAS_MULTI_TENANT.md) before you use them for several customers.

Names of documents and connector feeds cannot start with `scope__`. The identifiers of a scoped document contain the scope, for example `scope__w=acme__u=alice__f=spec_n4`. Use them exactly as returned. Short scope values keep skeletons small.

Pass the same scope fields to every tool that reads the document or one of its nodes. To keep the tables short, this guide does not repeat the fields for each tool:

- These tools do not use scope fields: `calculate_reward`, `check_context_budget`, `check_resource_health`, `create_connector_feed`, `generate_synthetic_tests`, `get_compression_presets`, `get_connector_feed`, `get_evidence_stats`, `list_connector_feeds`, `list_connector_types`, `recommend_fidelity`, `scar_get_stats`, `should_compress`, `tool_help`, `toon_decode`, `toon_encode`, `verify_compression`.
- The dialogue memory tools accept the fields in their tables. The dialogue memory is shared by all scopes.
- All other tools accept the four fields.

### Results and errors

- A JSON object is returned with additional fields that start with an underscore: `_header`, `_truncated`, `_continuation_token` and `_token_estimates`.
- A result of more than 49,000 characters is replaced by a 2,000-character `_preview`, and `_truncated` is true. No tool accepts the continuation token. Request fewer results or fewer nodes instead.
- An error has the MCP flag `isError` and contains the error type, a message and the tool name.
- Arguments are checked against the tool schema before the tool runs.
- Each tool definition contains [MCP annotations](https://modelcontextprotocol.io/specification/2025-06-18/schema#toolannotations) that state whether the tool only reads data, deletes data or contacts other servers.

### Limits

Document size, text length, storage and request rates are limited. See [Limits](../deployment/DEPLOYMENT.md#limits). A tool that reads a file accepts only paths inside the [readable directories](../deployment/SECURITY.md#readable-directories).

### Data that is kept in memory

Documents, version histories, exported dialogue histories and session journals are stored in the data directory and are available after a restart. Memories, playbooks, prompt templates, connector feeds, datasets, experiment runs, handoff bundles, facts and timeline events are kept in memory and are lost when the server stops.

## Reference values

### Fidelity levels

| Level | Content for each node |
| --- | --- |
| `ABSTRACT` | Short summary |
| `OUTLINE` | Summary, position and key terms |
| `STRUCTURE` | Summary, entities, token count and importance |
| `DETAILED` | Summary, entities and an excerpt of up to 300 characters |
| `RAW` | The complete stored text. This is the default of `modulate_region` |

Use `RAW` for code, numbers, quotations, contracts and instructions that must be exact.

### Selection modes

| Mode | Behavior |
| --- | --- |
| `baseline` | Chooses anchors by importance and lists the other nodes as hidden entries |
| `query_guided` | Chooses anchors by importance and relevance to `query`. About half of the nodes, the less relevant ones, are left out |
| `evidence_aware` | Searches for evidence first, keeps the evidence nodes as anchors and reports whether the evidence reaches `min_similarity` |
| `auto` | Default. Uses `query_guided` when a query is given. Uses `evidence_aware`, with the first heading as the query, for a report with at least three second-level headings, three numbered findings and a verdict keyword. Otherwise uses `baseline` |

The field `selection_mode_resolved` shows which mode was used. Request `baseline` to list every node.

### Use cases

`recommend_fidelity` and `optimize_for_model` accept `quick_summary`, `topic_overview`, `entity_extraction`, `question_answering`, `detailed_analysis`, `exact_quotes`, `code_review` and `fact_verification`.

## Tools by category

| Category | Tools |
| --- | --- |
| [Documents and retrieval](#documents-and-retrieval) | `ingest_context`, `read_skeleton`, `search_semantic`, `modulate_region`, `list_documents`, `get_stats`, `delete_document` |
| [Ingesting several files](#ingesting-several-files) | `should_compress`, `ingest_directory`, `batch_ingest_documents`, `diff_reingest` |
| [Shaping the output](#shaping-the-output) | `recommend_fidelity`, `get_multi_level_skeleton`, `adapt_to_context_window`, `multilevel_encode`, `prune_by_relevance`, `generate_rewrite_prompt`, `get_compression_presets`, `get_compression_insights`, `explain_compression_decision` |
| [Managing the stored set](#managing-the-stored-set) | `advise_context`, `check_context_budget`, `evict_stale`, `find_duplicates`, `check_resource_health`, `check_environment` |
| [Source code](#source-code) | `compress_codebase`, `generate_structural_summary`, `search_code`, `detect_dead_code`, `verify_code_flow_delta` |
| [File synchronization and versions](#file-synchronization-and-versions) | `check_file_sync`, `diff_cached_file`, `refresh_document`, `get_version_history` |
| [Answer checks](#answer-checks) | `check_blind_spots`, `detect_hallucination` |
| [Graph exports](#graph-exports) | `visualize_graph_html`, `export_graph_json`, `export_graph_graphml` |
| [Dialogue memory](#dialogue-memory) | `afm_add_message`, `afm_build_context`, `afm_get_stats`, `afm_export_history`, `afm_import_history`, `afm_clear_history` |
| [Playbooks](#playbooks) | `ace_grow_context`, `ace_get_playbook`, `ace_generate`, `ace_reflect`, `ace_curate`, `ace_refine_context`, `ace_execute_cycle` |
| [Explicit memories](#explicit-memories) | `add_memory`, `search_memory`, `list_memories`, `delete_memory`, `get_user_profile`, `summarize_user_memory`, `ingest_transcript`, `compile_knowledge`, `get_knowledge_index`, `search_memory_index`, `lint_knowledge` |
| [Session, token and cost reports](#session-token-and-cost-reports) | `estimate_tokens`, `get_savings_inline`, `get_savings_report`, `calculate_roi`, `check_budget`, `discover_savings`, `export_team_data`, `recover_session` |
| [Compression profiles](#compression-profiles) | `configure_for_client`, `set_compression_profile`, `get_compression_profile`, `recommend_compression` |
| [Tool and command output](#tool-and-command-output) | `filter_cli_output`, `compress_meta_tokens`, `manage_context`, `get_original_output`, `list_tee_entries`, `tee_store_stats` |
| [Prompt templates](#prompt-templates) | `create_prompt_template`, `update_prompt_template`, `get_prompt_template`, `list_prompt_templates`, `compare_prompt_versions`, `deploy_prompt_version`, `render_prompt_template`, `audit_prompt_cacheability`, `list_prefix_collisions` |
| [Models and provider caches](#models-and-provider-caches) | `get_provider_profile`, `optimize_for_model`, `estimate_model_cost`, `advise_cache_strategy`, `assess_cache_compatibility`, `capture_cache_telemetry`, `diagnose_cache_miss` |
| [Connector feeds](#connector-feeds) | `list_connector_types`, `create_connector_feed`, `list_connector_feeds`, `get_connector_feed`, `sync_connector_feed` |
| [Handoff bundles](#handoff-bundles) | `create_handoff_bundle`, `list_handoff_bundles`, `get_handoff_bundle`, `replay_handoff_bundle` |
| [Timeline and facts](#timeline-and-facts) | `get_context_block`, `search_timeline`, `list_fact_history`, `invalidate_fact` |
| [Datasets and experiments](#datasets-and-experiments) | `create_dataset`, `list_datasets`, `run_experiment`, `get_experiment_run`, `compare_experiment_runs` |
| [Multimodal projects](#multimodal-projects) | `ingest_multimodal`, `search_multimodal` |
| [Help and product documentation](#help-and-product-documentation) | `tool_help`, `gc_search_docs`, `gc_read_doc` |
| [Experimental tools](#experimental-tools) | `toon_encode`, `toon_decode`, `scar_compress`, `scar_get_stats`, `calculate_reward`, `verify_compression`, `generate_synthetic_tests`, `get_evidence_stats`, `multimodal_ingest` |

## Documents and retrieval

The seven core tools cover the complete path from a document to an exact passage. They are the only tools in the `core_stable` profile.

### `ingest_context`

Splits a document into nodes, calculates their embeddings and importance, stores the result and returns the token counts. Supply either `text` or `file_url`. Ingesting an existing `file_id` again replaces the document.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `text` | string | No |  | Document text |
| `file_url` | string | No |  | HTTPS address to fetch instead of `text`: public hosts only, no redirects, up to 10 MB, text, JSON, XML or YAML |
| `file_path` | string | No |  | Path of the source file. Enables synchronization and version history. The file is not read: `text` is still required |
| `metadata` | object | No |  | Object with optional `author`, `date`, `source` and `tags` |
| `skeleton_ratio` | number or string | No |  | Share of the nodes shown as anchors, from 0.0 (exclusive) to 1.0, or `"auto"` |
| `chunking_strategy` | string | No | `auto` | `auto`, `fixed` (headings, paragraphs and sentences) or `semantic` (changes of topic) |
| `query` | string | No |  | Also returns a `query_skeleton` for this query. Ignored for documents with fewer than three nodes |

A `file_id` can contain folders, such as `docs/guide.md`. It cannot contain `.` or an empty name between slashes, as in `./guide.md` or `docs//guide.md`.

The text must have at least 20 characters. When `skeleton_ratio` is omitted, the ratio depends on the length of the document: 0.8 below 8,000 words, 0.5 below 32,000, 0.2 below 100,000 and 0.1 above that.

### `read_skeleton`

Returns the skeleton: a summary and the key entities for each anchor node, and a one-line entry for each hidden node. With a query, the less relevant half of the nodes is left out of the result.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `selection_mode` | string | No | `auto` | `auto`, `baseline`, `query_guided` or `evidence_aware`. See [Selection modes](#selection-modes) |
| `query` | string | No |  | Query for `query_guided` and `evidence_aware` |
| `top_k` | integer | No | `5` | Number of evidence nodes for `evidence_aware` |
| `min_similarity` | number | No | Depends on the model | Evidence threshold for `evidence_aware`. See [Similarity checks](#similarity-checks) |
| `anchored_keywords` | array of strings | No |  | Nodes that contain these keywords are always shown |
| `as_of` | string | No |  | Reference time, ISO 8601 or Unix |
| `include_invalidated` | boolean | No | `false` | Includes invalidated facts |
| `cache_stable_prefix` | boolean | No | `false` | Also returns a skeleton that does not depend on the query. See [Prompt caching](PROMPT_CACHING.md#use-tool-results-in-a-cached-prefix) |
| `node_map` | boolean | No | `false` | Also returns an object with a short description for each node identifier |

### `search_semantic`

Ranks nodes by similarity to the query and returns their identifiers, scores and short summaries.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `query` | string | Yes |  | Search text of at least 3 characters |
| `file_id` | string | No |  | Searches one document only |
| `top_k` | integer | No | `5` | Number of results, 1 to 100 |
| `evidence_aware` | boolean | No | `false` | Reports whether the best result reaches `min_similarity` and widens the search if it does not |
| `min_similarity` | number | No | Depends on the model | Evidence threshold for `evidence_aware`. See [Similarity checks](#similarity-checks) |
| `as_of` | string | No |  | Reference time, ISO 8601 or Unix |
| `include_invalidated` | boolean | No | `false` | Includes invalidated facts |

### `modulate_region`

Returns the content of one or more nodes at the requested fidelity level. `RAW` returns the stored text unchanged.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `node_ids` | array of strings | No |  | Node identifiers from a skeleton or a search |
| `node_id` | string | No |  | One node identifier, instead of `node_ids` |
| `fidelity_level` | string | No | `RAW` | `ABSTRACT`, `OUTLINE`, `STRUCTURE`, `DETAILED` or `RAW`. See [Fidelity levels](#fidelity-levels). A [compression profile](#compression-profiles) changes the default |

### `list_documents`

Lists the stored documents with their scope, node count and token counts.

No parameters other than the scope fields.

### `get_stats`

Returns node, edge, token and compression statistics for one document or for all documents.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | No |  | One document. Omit it for the total |

### `delete_document`

Deletes a document from memory and disk, together with its version history, file metadata and handoff bundles. Without `confirm: true` it changes nothing and returns a notice.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `confirm` | boolean | Yes | `false` | Must be `true` to delete the document |

## Ingesting several files

### `should_compress`

Estimates the token count of a file from its size and type and recommends whether to ingest it. It recognizes binary files that need conversion first. It does not ingest the file.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_path` | string | Yes |  | Path of the file |
| `content_type` | string | No | `auto` | `auto`, `prose` or `code` |

### `ingest_directory`

Ingests the files in a directory that match the patterns. Each file becomes a document whose identifier is its relative path.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `directory` | string | Yes |  | Directory to scan. It must be inside the [readable directories](../deployment/SECURITY.md#readable-directories) |
| `patterns` | array of strings | No | `*.py` `*.js` `*.ts` | Glob patterns to include |
| `exclude_patterns` | array of strings | No | `**/node_modules/**` `**/__pycache__/**` `**/venv/**` | Glob patterns to exclude |
| `max_files` | integer | No | `50` | Maximum number of files, 1 to 100 |
| `max_concurrent` | integer | No | `4` | Files processed at the same time, 1 to 8 |

### `batch_ingest_documents`

Ingests up to 100 documents in one call. A failure in one document does not stop the others.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `documents` | array of objects | Yes |  | Objects with `file_id`, `text` and optional `metadata` |
| `max_concurrent` | integer | No | `4` | Documents processed at the same time, 1 to 8 |

### `diff_reingest`

Updates a stored document with new text and reuses the embeddings of unchanged nodes. Returns the numbers of unchanged, updated, added and removed nodes.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `text` | string | Yes |  | Complete new text of the document |

## Shaping the output

Use these tools when the default skeleton is not the right size or shape for the client.

### `recommend_fidelity`

Recommends a fidelity level for a use case, a number of nodes and an optional token budget. The token figures are estimates per node.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `use_case` | string | Yes |  | See [Use cases](#use-cases) |
| `num_nodes` | integer | Yes |  | Number of nodes to retrieve |
| `token_budget` | integer | No |  | Maximum number of tokens |
| `query_complexity` | string | No | `medium` | `simple`, `medium` or `complex` |

### `get_multi_level_skeleton`

Returns the nodes of a document in three depths: `headline` (the top 10% by importance), `summary` (the top 30%) and `full`.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | Yes |  | Identifier of the document |

### `adapt_to_context_window`

Returns a skeleton in which 10% to 30% of the nodes are anchors. The share grows with the free part of the context window, the query priority and the density of the document graph. It is lowered until the skeleton fits into `available_tokens`. The result shows the share and the size. The setting applies to this call only.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `available_tokens` | integer | Yes |  | Tokens still available in the context window |
| `max_tokens` | integer | No | `100000` | Size of the context window |
| `query_priority` | number | No | `0.5` | Importance of the query, 0 to 1 |

### `multilevel_encode`

Returns summaries of the nodes by importance. The top 15% of the nodes are always included. The others are added until `available_tokens` is reached.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `available_tokens` | integer | Yes |  | Tokens available for the result |

### `prune_by_relevance`

Returns the nodes that are most relevant to a query and drops the rest. The stored document does not change.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | Yes |  | Identifier of the document |
| `query` | string | Yes |  | Query |
| `keep_ratio` | number | No | `0.5` | Share of the nodes to keep, 0 to 1 |

### `generate_rewrite_prompt`

Returns a system instruction and a user prompt that ask a language model to shorten a text. The server does not call a model. Supply either `doc_id` or `text`.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | No |  | Identifier of a stored document |
| `text` | string | No |  | Text to shorten |
| `target_ratio` | number | No | `0.5` | Target length as a share of the original, 0 to 1 |
| `preserve_keywords` | array of strings | No |  | Keywords to keep |

### `get_compression_presets`

Lists the presets `code-review`, `chat`, `research`, `aggressive` and `balanced` with their skeleton ratio and fidelity level.

No parameters.

### `get_compression_insights`

Summarizes the compression results recorded by the running server for each content type.

No parameters other than the scope fields.

### `explain_compression_decision`

Explains the importance, rank and connections of one node, and whether the skeleton shows it as an anchor.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `node_id` | string | Yes |  | Node identifier |

## Managing the stored set

### `advise_context`

Reviews the stored documents and returns their token counts, the five cheapest models that can hold them without compression, and candidates for removal.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `explain` | boolean | No | `false` | Adds a cost calculation that includes provider caching |
| `model` | string | No |  | Target model for the cost calculation |
| `expected_hit_rate` | number | No | `0.5` | Expected cache hit rate, 0 to 1 |

### `check_context_budget`

Returns the share of the context window in use and a recommendation.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `current_tokens` | integer | Yes |  | Tokens in use |
| `context_limit` | integer | No | `200000` | Size of the context window |

### `evict_stale`

Lists documents that were not accessed in the given period. It does not delete them. Use `delete_document` to remove a document.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `max_age_hours` | number | No | `1.0` | Hours since the last access |

### `find_duplicates`

Lists pairs of nodes in different documents whose similarity is at or above the threshold.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `threshold` | number | No | `0.9` | Minimum similarity, 0 to 1 |

### `check_resource_health`

Reports storage, document count and memory against the limits, with warnings.

No parameters.

### `check_environment`

Reports models, memory, cache hit ratio, stale documents and disk space.

No parameters other than the scope fields.

## Source code

These tools read Python, JavaScript and other source files directly. For ingested code, use `ingest_directory`. See [Code and images](CODE_AND_IMAGES.md).

### `compress_codebase`

Lists the Python, JavaScript and TypeScript files in a directory. With `budget_tokens`, it also returns their code, reduced to the most important parts that fit the budget. Docstrings and the comments between statements of Python code are left out.

A [result of more than 49,000 characters](#results-and-errors) is replaced by a short preview. This is about 11,000 tokens of code, so use a smaller budget, or select fewer files with `query` and `max_files`.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `directory` | string | Yes |  | Directory to scan. It must be inside the readable directories |
| `query` | string | No |  | Selects the files that contain words of the query, if there are any, and prefers code blocks with these words |
| `max_files` | integer | No | `50` | Maximum number of files, 1 to 100 |
| `budget_tokens` | integer | No |  | Token budget, 1 to 200,000 |

### `generate_structural_summary`

Returns the imports, classes and function signatures of a source file and replaces the function bodies with `...`. For languages other than Python, the result contains only the names of the classes and functions. Methods are found if they start with a keyword such as `func` or a modifier such as `public`.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `text` | string | Yes |  | Source code |
| `file_path` | string | No |  | File name, used to detect the language and to label the result. The file is not read |

### `search_code`

Searches source files for a pattern and returns paths and matching lines. It needs the optional `code` extra (`tensor-grep`). Without it, the tool returns `"status": "fallback"` and no matches. If the search fails or takes longer than 30 seconds, the tool returns `"status": "error"` with the reason. The result contains at most 50 matches. `total_matches` counts all that were found, and `overflow` is true if the search stopped early because there were too many.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `pattern` | string | Yes |  | Regular expression or literal text |
| `directory` | string | No |  | Directory to search |

### `detect_dead_code`

Lists Python files that no other file in the directory imports. Entry points such as `main.py`, `__init__.py` and test files count as used. Dynamic imports are not detected, so review each result.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `directory` | string | Yes |  | Directory to scan, including subdirectories |

### `verify_code_flow_delta`

Compares two versions of Python code and reports changed functions, missing branches, removed returns and dropped calls. The code is parsed and is not executed.

Functions have qualified names such as `Account.close`. The name of a property setter ends with `.setter`. If a name is defined several times, the last definition keeps the name, and the earlier ones are `name#1`, `name#2` and so on.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `before_code` | string | Yes |  | Python code before the change |
| `after_code` | string | Yes |  | Python code after the change |
| `expected_changes` | array or object | No |  | List of functions that should change, or an object with conditions for each function. The value `false` means that the function must not change |

## File synchronization and versions

These tools work on documents that were ingested with `file_path`. See [File synchronization](FILE_SYNC.md).

### `check_file_sync`

Compares a stored document with its source file. With `diff_on_reread`, it also returns the file content, or only a diff when the session has read the file before.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `diff_on_reread` | boolean | No | `false` | Returns the content, and only a diff for later reads in the same session |
| `force_full` | boolean | No | `false` | Returns the full content even when a diff is possible |

### `diff_cached_file`

Returns a unified diff between the stored version and the file on disk.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `context_lines` | integer | No | `3` | Lines of context around changes |

### `refresh_document`

Ingests the source file again and adds a version to the history. The last 10 versions are kept.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |

### `get_version_history`

Lists the stored versions of a document with time, checksum, path and token counts.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | Yes |  | Identifier of the document |

## Answer checks

Both tools compare embeddings. They do not verify facts. Read [the limits of the similarity checks](#similarity-checks) before you act on a result.

### `check_blind_spots`

Compares a response with all nodes of a document and lists similar nodes that were not retrieved.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `ai_response` | string | Yes |  | Response to check |
| `file_id` | string | Yes |  | Identifier of the document |
| `retrieved_nodes` | array of strings | Yes |  | Node identifiers that were used for the response |

### `detect_hallucination`

Returns the highest similarity between a response and the nodes of a document, and flags responses below 0.3.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `ai_response` | string | Yes |  | Response to check |
| `file_id` | string | Yes |  | Identifier of the document |

## Graph exports

Files are written to the export directory (`GOTCONTEXT_EXPORT_DIR`, by default `exports/` in the data directory). An existing file is never overwritten.

### `visualize_graph_html`

Writes an interactive HTML view of the document graph. It needs the optional `vis` extra (`pyvis`). The page is a single file of about 700 KB and works without a network connection.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `output_path` | string | Yes |  | Name of a new `.html` file |
| `max_nodes` | integer | No | `50` | Maximum number of nodes |

### `export_graph_json`

Returns the nodes, edges and statistics of the graph as JSON. It does not write a file.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `max_nodes` | integer | No | `50` | Maximum number of nodes |
| `min_importance` | number | No | `0.0` | Leaves out nodes below this importance |

### `export_graph_graphml`

Writes the graph in GraphML format.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `output_path` | string | Yes |  | Name of a new `.graphml` file |

## Dialogue memory

Adaptive Focus Memory (AFM) keeps a conversation history and packs the most useful messages into a token budget. The history is kept in memory. Use `afm_export_history` to store it.

### `afm_add_message`

Adds a message to the history and classifies its importance as critical, relevant or trivial.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `role` | string | Yes |  | `user`, `assistant` or `system` |
| `content` | string | Yes |  | Text of the message |
| `tool_key` | string | No |  | Key that connects the message to a tool output hidden by `manage_context` |
| `workspace_id` | string | No |  | Workspace |
| `session_id` | string | No |  | Identifier of the session |

### `afm_build_context`

Selects messages for the current query and returns them in full, compressed or as placeholders within the token budget. The latest message and critical messages take priority.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `current_query` | string | Yes |  | Current query of the user |
| `budget_tokens` | integer | Yes |  | Maximum number of tokens in the result |
| `system_preamble` | string | No |  | System message placed first |

### `afm_get_stats`

Returns the number of messages, the turn counter and the count for each importance level.

No parameters.

### `afm_export_history`

Stores the history in the data directory under a session identifier.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `session_id` | string | No | `default` | Identifier of the session |

### `afm_import_history`

Replaces the current history with a stored one.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `session_id` | string | No | `default` | Identifier of the session |

### `afm_clear_history`

Removes all messages and resets the turn counter. Stored exports are kept.

No parameters.

## Playbooks

Agentic Context Engineering (ACE) keeps a list of short guidelines, called bullets, with a confidence value that changes with feedback. The tools do not call a language model: the client supplies the outcome of each task. Playbooks are kept in memory and are lost when the server stops.

### `ace_grow_context`

Adds bullets to the playbook. A bullet that says the same as an existing one (similarity above 0.85) replaces it and keeps the higher confidence. `bullets_merged` is the number of these bullets. Bullets that differ in a word such as `never` or `disable`, in a number or in the order of their words are not merged, because they can contradict each other.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `bullets` | array of objects | Yes |  | Objects with `text`, `bullet_type` (`principle`, `strategy`, `tactic`, `constraint`, `preference` or `learned`) and optional `confidence` |
| `context_id` | string | No | `default` | Name of the playbook |

### `ace_get_playbook`

Returns the bullets with their confidence, use counts and change history.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `context_id` | string | No | `default` | Name of the playbook |
| `include_embeddings` | boolean | No | `false` | Includes the embeddings |
| `min_confidence` | number | No |  | Leaves out bullets below this confidence |
| `bullet_type` | string | No |  | Returns only one type |

### `ace_generate`

Selects the bullets that match a task and arranges them as steps. An empty playbook gives an empty trajectory.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `task` | string | Yes |  | Task or query |
| `context_id` | string | No | `default` | Name of the playbook |
| `max_steps` | integer | No | `5` | Maximum number of steps |
| `top_k_bullets` | integer | No | `5` | Bullets considered for each step |

### `ace_reflect`

Derives insights from a trajectory and its outcome.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `trajectory` | array of objects | Yes |  | Trajectory returned by `ace_generate` |
| `outcome` | string | Yes |  | Description of the result |
| `success` | boolean | Yes |  | The task succeeded |
| `context_id` | string | No | `default` | Name of the playbook |

### `ace_curate`

Applies insights to the playbook and removes the weakest bullets above the limit.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `insights` | array of objects | Yes |  | Insights returned by `ace_reflect` |
| `context_id` | string | No | `default` | Name of the playbook |
| `max_bullets` | integer | No |  | Maximum number of bullets after the update. The server limit is 100 |

### `ace_refine_context`

Raises or lowers the confidence of bullets after a success or a failure.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `bullet_ids` | array of strings | Yes |  | Bullet identifiers |
| `success` | boolean | Yes |  | The bullets were helpful |
| `confidence_boost` | number | No | `0.05` | Size of the change |
| `context_id` | string | No | `default` | Name of the playbook |

### `ace_execute_cycle`

Runs `ace_generate`, `ace_reflect` and `ace_curate` in one call.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `task` | string | Yes |  | Task or query |
| `outcome` | string | Yes |  | Description of the result |
| `success` | boolean | Yes |  | The task succeeded |
| `context_id` | string | No | `default` | Name of the playbook |
| `max_trajectory_steps` | integer | No | `5` | Maximum number of steps |

## Explicit memories

Memories are short texts stored on request and separate from documents. They are kept in memory and are lost when the server stops. `compile_knowledge` can write them to Markdown files.

### `add_memory`

Stores a memory and returns its identifier.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `text` | string | Yes |  | Text of the memory |
| `category` | string | No |  | Category. It is derived from the text when omitted |
| `source` | string | No |  | Source label, such as `manual` or `import` |
| `file_id` | string | No |  | Related file or document |
| `metadata` | object | No |  | Additional data |

### `search_memory`

Ranks memories by word overlap and text similarity with the query.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `query` | string | Yes |  | Search query |
| `top_k` | integer | No | `5` | Maximum number of results |
| `category` | string | No |  | Category filter |

### `list_memories`

Lists the memories in a scope.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `category` | string | No |  | Category filter |
| `limit` | integer | No |  | Maximum number of memories |

### `delete_memory`

Deletes one memory.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `memory_id` | string | Yes |  | Memory identifier |

### `get_user_profile`

Builds a profile from the stored memories of one user. Requires `user_id`.

No parameters other than the scope fields.

### `summarize_user_memory`

Summarizes the preferences, topics and categories in the memories of one user. Requires `user_id`.

No parameters other than the scope fields.

### `ingest_transcript`

Extracts decisions, lessons and patterns from a transcript with text rules and stores them as memories.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `text` | string | Yes |  | Transcript |
| `mode` | string | No | `all` | `all`, `decisions` or `patterns` |
| `source` | string | No | `transcript` | Source label |

### `compile_knowledge`

Groups the memories into one article per category, with links and an index. Memories that differ only in case, spacing or final punctuation are listed once. Files are written only when `write_files` is true.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `write_files` | boolean | No | `false` | Writes the articles as Markdown files |
| `output_dir` | string | No |  | Target directory. The default is `compiled/` in the data directory, with a subdirectory for each scope |

### `get_knowledge_index`

Returns the index of the compiled articles as Markdown.

No parameters other than the scope fields.

### `search_memory_index`

Returns the index and the articles whose title or index entry matches the query. It does not search the text of the memories. Use `search_memory` for that.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `query` | string | Yes |  | Search query |

### `lint_knowledge`

Reports old, similar, contradictory and unlinked memories.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `stale_days` | integer | No | `30` | Age in days after which a memory counts as old |

## Session, token and cost reports

Reports are estimates based on the price table in the source code. They are not billing data. See [Token economy](../reference/TOKEN_ECONOMY.md).

### `estimate_tokens`

Counts the tokens of a text with `tiktoken` and returns faster estimates for comparison.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `text` | string | Yes |  | Text to count |

### `get_savings_inline`

Returns a one-line summary of the savings in the session.

No parameters other than the scope fields.

### `get_savings_report`

Returns tokens, compression ratios and estimated cost for the session, for each tool. It includes a monthly projection when the recorded operations cover at least 24 hours.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model` | string | No |  | Model for the cost calculation. The default is the model of the session |

### `calculate_roi`

Estimates monthly cost with and without compression for 22 working days, from the values you supply. The result includes the price of the hosted product and is not based on measured usage. `payback_working_days` is null when the savings are lower than this price. `price_is_known` is false for a model without a known price. The estimate then uses $3 per million input tokens.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model` | string | No |  | Model identifier |
| `tokens_per_day` | integer | No | `500000` | Input tokens per user and day |
| `team_size` | integer | No | `1` | Number of users |
| `compression_ratio` | number | No | `0.7` | Assumed share of tokens saved, 0 to 1 |

### `check_budget`

Records token usage and compares it with session, daily and monthly limits. It reports an alert level. It does not block requests.

The projected usage assumes 8 working hours per day and 22 working days per month while the server has run for less than a day. After that, it is the average per day, and 30 days per month. It is never lower than the usage of the current day or month.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `session_limit` | integer | No |  | Session limit in tokens. 0 means no limit |
| `daily_limit` | integer | No |  | Daily limit in tokens (UTC). 0 means no limit |
| `monthly_limit` | integer | No |  | Monthly limit in tokens (UTC). 0 means no limit |
| `record_tokens` | integer | No |  | Tokens to add before the check |
| `tool_name` | string | No |  | Tool that used the tokens |

### `discover_savings`

Estimates which files or texts would benefit most from compression. Supply either `directory` or `items`. The estimate splits each text into nodes, because the size of a skeleton depends on their number. It does not depend on `file_ext`.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `directory` | string | No |  | Directory to scan |
| `items` | array of strings or objects | No |  | Texts, or objects with `text` and optional `label` and `file_ext` |
| `max_files` | integer | No | `500` | Maximum number of files to scan |

### `export_team_data`

Formats usage figures as JSON, CSV or Prometheus text.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `members` | array of objects | No |  | Objects with `user_id`, `sessions`, `original_tokens`, `compressed_tokens` and `operations` |
| `format` | string | No |  | `json`, `csv` or `prometheus` |

### `recover_session`

Returns a summary of the ingestions, settings and tool calls in the session journal.

No parameters other than the scope fields.

## Compression profiles

### `configure_for_client`

Records the context window of the client and returns a recommended skeleton ratio. Supply a model or an explicit size.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model_id` | string | No |  | Model identifier |
| `context_window_tokens` | integer | No |  | Size of the context window. It takes priority over the model |

### `set_compression_profile`

Sets the profile of the session. A profile applies to calls with the same `session_id`, or to calls without one when it was set without one. It sets the ratio of documents that are ingested afterwards and the default fidelity of `modulate_region`. Parameters of a call take priority.

| Profile | `skeleton_ratio` | Default fidelity |
| --- | --- | --- |
| `minimal` | 0.05 | `ABSTRACT` |
| `summary` | 0.15 | `OUTLINE` |
| `balanced` | 0.20 | `STRUCTURE` |
| `detailed` | 0.50 | `DETAILED` |
| `full` | 0.80 | `RAW` |

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `profile_name` | string | Yes |  | Name of the profile |

### `get_compression_profile`

Returns the profile of the session and its values, or `null` when no profile is set.

No parameters other than the scope fields.

### `recommend_compression`

Simulates each profile on a text and returns the most compact one that reaches the quality floor.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `text` | string | Yes |  | Text to evaluate |
| `quality_floor` | number | No | `0.7` | Minimum quality, 0 to 1 |
| `query` | string | No |  | Query used for the quality score |

## Tool and command output

See [Filter rules](FILTER_RULES_DSL.md) for custom filters.

### `filter_cli_output`

Shortens the output of a command. It removes ANSI codes and progress bars, and keeps errors and summaries. Set `command_hint` when you know the command, because the automatic detection can select a less suitable filter. The result contains a `tool_key` for `manage_context`. When at least 80% of the text was removed, it also contains an `entry_id` for `get_original_output`.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `text` | string | Yes |  | Command output |
| `command_hint` | string | No |  | `git_diff`, `git_status`, `test_output`, `install_output`, `lint_output`, `json_output`, `ansi_output`, `progress_output`, `tree_output` or `log_output` |

### `compress_meta_tokens`

Replaces repeated phrases with short symbols and returns the dictionary. The original text can be restored from both. A text that would not need fewer tokens is returned unchanged, with an empty dictionary. Token counts use the encoding `cl100k_base`. The `savings` of a dictionary entry is a number of words.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `text` | string | Yes |  | Text to compress |
| `min_length` | integer | No | `2` | Minimum phrase length in words |
| `min_frequency` | integer | No | `2` | Minimum number of occurrences |
| `max_entries` | integer | No | `50` | Maximum number of dictionary entries |

### `manage_context`

Hides tool outputs behind short handles or restores the exact originals.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `enable` | array of strings | No |  | Keys to restore, up to 100 |
| `disable` | array of strings | No |  | Keys to hide, up to 100 |
| `offset` | integer | No | `0` | Character to start from, if `enable` has one key |

An original that does not fit into the result is returned in parts. `next_offsets` contains its key and the `offset` of the next part.

### `get_original_output`

Returns the text of a command output that `filter_cli_output` shortened. A long text is returned in parts: call the tool again with the value of `next_offset` until it is null. The server saves an original when at least 80% of the text was removed (`TEE_COMPRESSION_THRESHOLD`). Set `TEE_MODE` to `always` to save every original, or to `never` to save none. Saved originals are files in the data directory. Known credential formats are removed from the files, so a text that is read after a restart can differ from the original.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `entry_id` | string | Yes |  | Entry identifier from `filter_cli_output` or `list_tee_entries` |
| `offset` | integer | No | `0` | Character to start from |

### `list_tee_entries`

Lists the saved originals, with the most recent first.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `limit` | integer | No | `20` | Maximum number of entries |
| `source` | string | No |  | `cli_optimizer`, `proxy` or `compression` |

### `tee_store_stats`

Returns the number, the size, the mode and the limits of the saved originals.

No parameters other than the scope fields.

## Prompt templates

Templates are versioned and can be deployed under a label. They are kept in memory. See [Prompt caching](PROMPT_CACHING.md).

### `create_prompt_template`

Creates a template with version 1.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Unique name |
| `description` | string | Yes |  | Description |
| `system_prompt` | string | Yes |  | System prompt |
| `user_prompt_template` | string | Yes |  | User prompt with `{variable}` placeholders. Other braces, such as those of a JSON example, stay as they are. Write `{{name}}` for the literal text `{name}` |
| `variables` | array of strings | No |  | Names of the variables in the user prompt |
| `metadata` | object | No |  | Additional data |
| `deployment_label` | string | No |  | Label for version 1, such as `production` |

### `update_prompt_template`

Creates a new version of a template. Fields that are left out keep their value.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the template |
| `description` | string | No |  | New description |
| `system_prompt` | string | No |  | New system prompt |
| `user_prompt_template` | string | No |  | New user prompt |
| `variables` | array of strings | No |  | New list of variables |
| `metadata` | object | No |  | Data to add to the metadata of the latest version |
| `change_note` | string | No |  | Reason for the change |

### `get_prompt_template`

Returns a template and the content of one version or label. The latest version is the default.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the template |
| `version` | integer | No |  | Version to use |
| `deployment_label` | string | No |  | Label of the version to use. It cannot be combined with `version` |

### `list_prompt_templates`

Lists the templates, including those created from the compression presets.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `include_versions` | boolean | No | `false` | Includes all versions of each template |

### `compare_prompt_versions`

Returns the changed fields, a diff and the effect on the cacheable prefix.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the template |
| `version_a` | integer | Yes |  | Base version |
| `version_b` | integer | Yes |  | Comparison version |

### `deploy_prompt_version`

Moves a label to a version. If the cacheable prefix would change, the call fails unless `allow_stable_prefix_change` is true.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the template |
| `version` | integer | Yes |  | Version to deploy |
| `deployment_label` | string | Yes |  | Label to move, such as `staging` |
| `allow_stable_prefix_change` | boolean | No | `false` | Accepts a changed cacheable prefix |

### `render_prompt_template`

Fills in a template and returns its sections in a cache-friendly order, with a `prompt_id` for telemetry.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the template |
| `variables` | object | No |  | Values of the template variables |
| `version` | integer | No |  | Version to use |
| `deployment_label` | string | No |  | Label of the version to use |
| `tool_definitions` | string | No |  | Tool definitions for the stable prefix |
| `rag_context` | string | No |  | Retrieved context that stays the same between requests |
| `few_shot_examples` | array of strings | No |  | Few-shot examples |
| `chat_history` | array of strings | No |  | Earlier messages |
| `metadata` | object | No |  | Changing data, placed near the end |
| `enforce_stability` | boolean | No | `false` | Rejects a prompt whose stable prefix contains changing values |
| `max_stable_prefix_chars` | integer | No | `5000` | Number of characters of the stable prefix to check |

### `audit_prompt_cacheability`

Checks the order of prompt sections and finds changing values, such as timestamps, in the sections that should be stable.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `sections` | array of objects | Yes |  | Objects with `content` and `name`: `tool_definitions`, `system_instructions`, `rag_context`, `few_shot_examples`, `chat_history`, `metadata` or `user_query` |
| `max_stable_prefix_chars` | integer | No | `5000` | Number of characters of the stable prefix to check |

### `list_prefix_collisions`

Lists templates that were rendered with the same cacheable prefix.

No parameters other than the scope fields.

## Models and provider caches

The model tools use the profiles in [`src/provider_profiles.py`](../../src/provider_profiles.py). `get_provider_profile`, `optimize_for_model`, `assess_cache_compatibility`, `capture_cache_telemetry` and `diagnose_cache_miss` return an error for a model that has no profile. See [Provider cache compatibility](PROVIDER_CACHE_COMPATIBILITY.md).

### `get_provider_profile`

Returns the prices, context window and cache rules recorded for a model.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model` | string | Yes |  | Model identifier |

### `optimize_for_model`

Returns a compression estimate, a fidelity level and prompt guidance for a model.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model` | string | Yes |  | Model identifier |
| `text` | string | Yes |  | Representative source text |
| `use_case` | string | Yes |  | See [Use cases](#use-cases) |
| `num_nodes` | integer | Yes |  | Expected number of nodes |
| `token_budget` | integer | No |  | Token budget |
| `query_complexity` | string | No | `medium` | `simple`, `medium` or `complex` |

### `estimate_model_cost`

Calculates the input cost before and after compression. A model without a profile is calculated at 3.00 USD per million input tokens.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model` | string | Yes |  | Model identifier |
| `original_tokens` | integer | Yes |  | Original token count |
| `compressed_tokens` | integer | Yes |  | Compressed token count |

### `advise_cache_strategy`

Returns the caching method of the provider and general advice.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model_id` | string | Yes |  | Model identifier |

### `assess_cache_compatibility`

Reports whether a client shows enough usage data to check cache hits.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model` | string | Yes |  | Model identifier |
| `harness` | string | Yes |  | `anthropic_api`, `claude_code`, `openai_api`, `codex_cli`, `gemini_api` or `gemini_cli` |
| `raw_usage_available` | boolean | No | `false` | The client shows the usage data of the provider |
| `cli_stats_available` | boolean | No | `false` | The client exports cache statistics |

### `capture_cache_telemetry`

Reads the cache fields of a provider response, calculates the hit ratio and warns about an unexpected miss.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `model` | string | Yes |  | Model identifier |
| `api_response` | object | Yes |  | Provider response with its `usage` data |
| `file_id` | string | No |  | Identifier of the document |
| `prompt_id` | string | No |  | Identifier from `render_prompt_template` |
| `actual_rendered_prefix` | string | No |  | Prefix that was sent to the provider |
| `expected_cache_hit` | boolean | No | `false` | The request was expected to reuse a cached prefix |

### `diagnose_cache_miss`

Compares the prefix recorded by `render_prompt_template` with the one that was sent and explains the difference.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `prompt_id` | string | Yes |  | Identifier from `render_prompt_template` |
| `model` | string | Yes |  | Model identifier |
| `actual_rendered_prefix` | string | Yes |  | Prefix that was sent to the provider |
| `api_response` | object | Yes |  | Provider response with its `usage` data |

## Connector feeds

A feed turns exported content into documents. The server does not log in to the source system or download from it: the content is part of the feed configuration. Feed definitions are kept in memory. The documents they create are stored like any other document.

### `list_connector_types`

Lists the types `web`, `github`, `s3` and `slack_export`.

No parameters.

### `create_connector_feed`

Stores a feed definition. The `config` object contains the exported content.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the feed |
| `connector_type` | string | Yes |  | `web`, `github`, `s3` or `slack_export` |
| `config` | object | Yes |  | See [Feed configuration](#feed-configuration) |
| `metadata` | object | No |  | Additional data |

#### Feed configuration

| Type | Required content of `config` | Optional |
| --- | --- | --- |
| `web` | `pages`: objects with `url` and `content` | `title` for each page |
| `github` | `repo` as `owner/repo`, and `files`: objects with `path` and `content` | `ref` |
| `s3` | `bucket`, and `objects`: objects with `key` and `content` | `prefix` |
| `slack_export` | `channels`: objects with `name` | `workspace`, and `messages` with `user`, `text` and `ts` for each channel |

The feed is refused when an item has no text in `content`.

### `list_connector_feeds`

Lists the feeds and the time of the last synchronization.

No parameters.

### `get_connector_feed`

Returns one feed definition.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the feed |

### `sync_connector_feed`

Converts the content of a feed to documents and ingests them. If some of them fail, the status is `partial` and the results contain the errors.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Name of the feed |

## Handoff bundles

A bundle packages a skeleton and selected evidence from one document for another agent. Bundles are kept in memory. `delete_document` also deletes the bundles of the document.

### `create_handoff_bundle`

Creates a bundle from a document. Returns its identifier, an audit record with a hash, and the token counts.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `query` | string | No |  | Query that selects the evidence |
| `top_k` | integer | No | `5` | Number of evidence nodes |
| `metadata` | object | No |  | Additional data for the receiver |
| `bundle_id` | string | No |  | Identifier. It is generated when omitted. An existing identifier replaces the bundle of the same document and is refused for another document |
| `created_at` | string | No |  | Creation time. The default is the current time |

### `list_handoff_bundles`

Lists the bundles in a scope.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | No |  | Identifier of the document |

### `get_handoff_bundle`

Returns the structured data of a bundle: the skeleton, the search results, the facts and the audit record.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `bundle_id` | string | Yes |  | Identifier of the bundle |
| `format` | string | No | `json` | `json`, or `toon` for a shorter text format |

### `replay_handoff_bundle`

Returns a bundle as text for the receiving agent.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `bundle_id` | string | Yes |  | Identifier of the bundle |

## Timeline and facts

Every ingested node is recorded as a fact with the time it was observed. Searches and skeletons leave out invalidated facts unless `include_invalidated` is true. The timeline is kept in memory.

Use `as_of` to ask for an earlier time. A document stores only its current text, so searches and skeletons leave out nodes whose text was not valid at that time. `get_context_block` and `list_fact_history` return the earlier text from the recorded history.

### `get_context_block`

Returns active facts, recent events and a skeleton prefix for a document.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | Yes |  | Identifier of the document |
| `query` | string | No |  | Prefers facts related to this query |
| `as_of` | string | No |  | Reference time, ISO 8601 or Unix |
| `max_facts` | integer | No | `5` | Maximum number of facts |
| `limit` | integer | No | `10` | Maximum number of events |
| `include_invalidated` | boolean | No | `false` | Includes invalidated facts |

### `search_timeline`

Searches the events: ingestion, reads, searches and invalidations.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `query` | string | No |  | Text filter |
| `file_id` | string | No |  | Identifier of the document |
| `fact_id` | string | No |  | Fact identifier |
| `event_types` | array of strings | No |  | Returns only these event types |
| `since` | string | No |  | Start of the period |
| `until` | string | No |  | End of the period |
| `limit` | integer | No | `25` | Maximum number of events |
| `include_invalidated` | boolean | No | `true` | Includes invalidated facts |

### `list_fact_history`

Lists the versions of the facts of a document, or of one fact.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `file_id` | string | No |  | Identifier of the document |
| `fact_id` | string | No |  | Fact identifier |
| `as_of` | string | No |  | Returns the versions that were visible at this time |
| `include_invalidated` | boolean | No | `true` | Includes invalidated facts |

### `invalidate_fact`

Marks a fact as no longer valid. The node text stays stored.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `fact_id` | string | Yes |  | Fact identifier |
| `reason` | string | Yes |  | Reason |
| `timestamp` | string | No |  | Time of the invalidation, ISO 8601 or Unix |

## Datasets and experiments

These tools run the compression benchmark on named cases. They need the benchmark corpus in `tests/fixtures/`, so they work in a source checkout and not in an installation from PyPI. See [Benchmark harness](BENCHMARK_HARNESS.md).

### `create_dataset`

Creates a dataset from inline cases or from a JSON file.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `name` | string | Yes |  | Dataset name |
| `description` | string | Yes |  | Dataset description |
| `cases` | array of objects | No |  | Objects with `case_id`, `name`, `text`, `min_compression_ratio`, `min_token_savings_pct` and optional `query` |
| `source_path` | string | No |  | Path of a JSON file with cases |
| `metadata` | object | No |  | Additional data |

### `list_datasets`

Lists the datasets.

No parameters other than the scope fields.

### `run_experiment`

Runs the benchmark on a dataset and stores the results in memory.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `dataset_name` | string | Yes |  | Dataset name |
| `mode` | string | No | `baseline` | `baseline`, `query_guided` or `evidence_aware` |
| `case_ids` | array of strings | No |  | Runs only these cases |
| `similarity_threshold` | number | No | `0.75` | Similarity needed to connect two nodes |
| `skeleton_ratio` | number | No | `0.2` | Share of the nodes shown as anchors |
| `baseline_run_id` | string | No |  | Earlier run to compare with |
| `metadata` | object | No |  | Additional data |

### `get_experiment_run`

Returns one run with its results for each case.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `run_id` | string | Yes |  | Run identifier |

### `compare_experiment_runs`

Compares two runs.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `run_id_a` | string | Yes |  | First run |
| `run_id_b` | string | Yes |  | Second run |

## Multimodal projects

See [Code and images](CODE_AND_IMAGES.md).

### `ingest_multimodal`

Creates a project from text, code, audio transcripts and the captions or recognized text of images. The pixels of an image are not indexed: an image without a caption or recognized text cannot be found.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | Yes |  | Identifier of the document |
| `text_content` | string | No |  | Text |
| `code_content` | string | No |  | Source code |
| `code_language` | string | No |  | Programming language |
| `image_paths` | array of strings | No |  | Local image files in the readable directories. Add a caption or recognized text for each file |
| `image_captions` | object | No |  | Object that maps an image path to a caption |
| `image_ocr_text` | object | No |  | Object that maps an image path to recognized text |
| `audio_items` | array of objects | No |  | Objects with `transcript` and optional `title` and `path`. Audio is not transcribed |
| `document_items` | array of objects | No |  | Objects with `text`, `title`, `image_paths`, `image_captions` and `image_ocr_text` |
| `video_items` | array of objects | No |  | Not supported. A request with this parameter is rejected |

### `search_multimodal`

Searches a project with a text or code query. An image query returns no results, because images are not indexed.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | Yes |  | Identifier of the document |
| `query` | string | No |  | Text or code query |
| `query_type` | string | No | `text` | `text` or `code`. `image` is accepted and returns no results |
| `image_query_path` | string | No |  | Image file for the type `image` |
| `top_k` | integer | No | `5` | Number of results |
| `filter_modality` | string | No |  | Returns only `text`, `code` or `image` results |

## Help and product documentation

### `tool_help`

Returns parameters, examples and related tools for one tool, or the list of all tools by category.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `tool_name` | string | No |  | Name of the tool. Omit it to list all tools |
| `verbose` | boolean | No | `false` | Includes all examples |

### `gc_search_docs`

Searches the index of the product documentation at `gotcontext.ai`.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `query` | string | Yes |  | Search text |
| `top_k` | integer | No | `5` | Maximum number of results |

### `gc_read_doc`

Downloads one documentation page from `gotcontext.ai` and returns it as Markdown. Other hosts are refused.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `url_or_slug` | string | Yes |  | Address returned by `gc_search_docs`, or the short name of a page |

## Experimental tools

These tools are for evaluation. Their results carry `"experimental": true`. Do not use them in production workflows.

### `toon_encode`

Writes an object or a list of objects as a table in the style of Token-Oriented Object Notation (TOON). The output is not always shorter than compact JSON. Check `savings_percent`. An object whose only field is a list of objects named `results` is written as this list. Any other object is one row.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `data` | object or array | Yes |  | An object or a list of objects |

### `toon_decode`

Returns the objects in the output of `toon_encode` without changes. Output of other TOON tools can use rules that this tool does not support.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `toon_input` | string | Yes |  | The `toon_output` of `toon_encode` |

### `scar_compress`

Projects the embeddings of a document to fewer dimensions with an untrained network. The result is not meaningful without training.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | Yes |  | Identifier of the document |
| `target_dim` | integer | No | `128` | Number of dimensions of the result, at most that of the embeddings |

### `scar_get_stats`

Reports whether PyTorch is available and whether the network is trained.

No parameters.

### `calculate_reward`

Calculates a score from five heuristic components for a compression result.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `input_text` | string | Yes |  | Original text |
| `output_text` | string | Yes |  | Compressed output |
| `input_tokens` | integer | Yes |  | Input token count |
| `output_tokens` | integer | Yes |  | Output token count |
| `fidelity_level` | string | Yes |  | Target fidelity level |
| `ssim_score` | number | No |  | Similarity score calculated elsewhere |

### `verify_compression`

Checks a compression result against a set of conditions and lists violations.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `document` | string | Yes |  | Original document text |
| `skeleton_text` | string | Yes |  | Skeleton |
| `original_tokens` | integer | Yes |  | Original token count |
| `skeleton_tokens` | integer | Yes |  | Skeleton token count |
| `fidelity_level` | string | Yes |  | Fidelity level |
| `node_map` | object | No |  | Object that maps node identifiers to descriptions |

### `generate_synthetic_tests`

Returns descriptions of test cases for boundary conditions and stress tests.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `test_type` | string | No | `boundary` | `boundary`, `dialogue`, `ace` or `all` |
| `seed` | integer | No |  | Random seed |

### `get_evidence_stats`

Returns statistics of the hash-linked evidence records in memory and checks the chain.

No parameters.

### `multimodal_ingest`

Earlier version of `ingest_multimodal` for text and code. Use `ingest_multimodal` for new work.

| Parameter | Type | Required | Default | Description |
| --- | --- | --- | --- | --- |
| `doc_id` | string | Yes |  | Identifier of the document |
| `text_content` | string | No |  | Text |
| `code_content` | string | No |  | Source code |
| `code_language` | string | No | `python` | Programming language |

## Prompts and resources

Besides the tools, the server offers MCP prompts and resources. How they appear depends on the client.

| Prompt | Required argument | Purpose |
| --- | --- | --- |
| `document_compression_workflow` | `goal` | Steps for compressing a document and answering a question about it |
| `prompt_cache_review` | `user_prompt` | Review of a prompt for provider caching |
| `mcp_setup_assistant` | None | Selection and check of an installation mode |

| Resource | Content |
| --- | --- |
| `token-saver://catalog/tools` | Tools of the active profile |
| `token-saver://catalog/prompts` | Prompts and their arguments |
| `token-saver://tool/{name}/help` | Help for one tool |
| `token-saver://instructions/server` | Recommended tool sequences |
| `token-saver://workflow/document-compression` | Workflow for documents |
| `token-saver://workflow/prompt-caching` | Workflow for prompt caching |
| `token-saver://config/install-modes` | Installation modes |
| `token-saver://status/mcp-installation` | State of the client configuration files |
| `token-saver://status/tool-count` | Number of active tools |

## Limitations

### Similarity checks

`search_semantic` with `evidence_aware`, `check_blind_spots` and `detect_hallucination` compare embeddings. They recognize a text on another subject. They do not recognize a wrong number, a negation or a false statement on the same subject, so a positive result does not show that an answer is correct. Read the source with `modulate_region` to verify an answer.

The evidence threshold depends on the embedding model: 0.60 for the default model and 0.35 for `all-MiniLM-L6-v2`. In the test documents of this project, 0.60 accepted all 60 answerable questions in sentences and none of 225 comparisons with questions on other subjects. About half of the questions on a related subject were also accepted. A query that consists only of a number or an identifier has a lower similarity and can be reported as insufficient although the search finds it. Set `min_similarity` to a value that you have tested on your own documents if you need a stricter check.

### Savings

The skeleton of a small document can be larger than the document. Below about 1,000 tokens, send the text directly. The result of `ingest_context` shows the measured token counts. Use these figures and not a general percentage to decide whether compression helps.

## Related pages

- [How it works](HOW_IT_WORKS.md)
- [Workflow orchestration](WORKFLOW_ORCHESTRATION.md)
- [Troubleshooting](TROUBLESHOOTING.md)
- [MCP routing](../reference/MCP_ROUTING.md)
