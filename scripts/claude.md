# Folder guide: `scripts/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../CLAUDE.md).

## Contents

### Python modules

#### `audit_env_example.py`

Check that .env.example documents every environment variable that src/ reads.

| Kind | Name |
|------|------|
| `def` | `collect_src_env_vars` |
| `def` | `collect_documented_env_vars` |
| `def` | `main` |

#### `benchmark.py`

Measure the latency of ingestion, outline generation, search and expansion.

| Kind | Name |
|------|------|
| `def` | `measure` |
| `def` | `positive` |
| `def` | `main` |

#### `benchmark_cuj_fixtures.py`

Deterministic CLI transcripts for the output filtering benchmark.

_No top-level classes or functions._

#### `benchmark_cujs.py`

Run 13 critical user journeys (CUJs) and report the token counts of each step.

| Kind | Name |
|------|------|
| `class` | `StepResult` |
| `class` | `CUJResult` |
| `class` | `CUJBaseline` |
| `def` | `_now_ms` |
| `def` | `_elapsed_ms` |
| `def` | `_savings_pct` |
| `def` | `_count_tokens` |
| `def` | `run_cuj_1_solo_dev_codebase` |
| `def` | `run_cuj_2_long_document` |
| `def` | `run_cuj_3_cli_output_filtering` |
| `def` | `run_cuj_4_query_focused_search` |
| `def` | `run_cuj_5_session_recovery` |
| `def` | `run_cuj_6_savings_report` |
| `def` | `run_cuj_7_schema_compression` |
| `def` | `run_cuj_8_code_compression` |
| `def` | `run_cuj_9_dialogue_memory` |
| `def` | `run_cuj_10_budget_governance` |
| `def` | `run_cuj_11_tee_recovery` |
| `def` | `run_cuj_12_team_dashboard` |
| `def` | `run_cuj_13_knowledge_compilation` |
| `def` | `run_all_cujs` |
| `def` | `_print_table` |
| `def` | `main` |

#### `benchmark_token_savings.py`

Compare the token use of command-line assistants with and without compression.

| Kind | Name |
|------|------|
| `def` | `_print_search_compress_table` |
| `def` | `main` |

#### `check_claude_folder_guides_sync.py`

Check that the ``claude.md`` index of each code directory is up to date.

| Kind | Name |
|------|------|
| `def` | `iter_guide_paths` |
| `def` | `main` |

#### `check_distribution.py`

Check the version, the license and the legal files in the archives for PyPI.

| Kind | Name |
|------|------|
| `def` | `_check_metadata` |
| `def` | `check_distribution` |

#### `check_language.py`

Report wording that does not follow the writing standard of this repository.

| Kind | Name |
|------|------|
| `class` | `Finding` |
| `def` | `_is_message` |
| `def` | `python_prose` |
| `def` | `text_prose` |
| `def` | `check_file` |
| `def` | `tracked_files` |
| `def` | `main` |

#### `check_setup.py`

Verify a source installation.

| Kind | Name |
|------|------|
| `def` | `check_python_version` |
| `def` | `_can_import` |
| `def` | `check_packages` |
| `def` | `check_modules` |
| `def` | `check_embedding_model` |
| `def` | `check_compression` |
| `def` | `main` |

#### `count_mcp_tools.py`

Print the number of tools in each profile.

_No top-level classes or functions._

#### `generate_claude_folder_guides.py`

Regenerate the ``claude.md`` index of each code directory and list the files written.

| Kind | Name |
|------|------|
| `def` | `iter_doc_dirs` |
| `def` | `skip_path` |
| `def` | `module_summary` |
| `def` | `extract_symbols` |
| `def` | `analyze_py` |
| `def` | `list_non_py` |
| `def` | `rel_posix` |
| `def` | `build_folder_markdown` |
| `def` | `main` |

#### `migrate_pickle.py`

Convert pickle files written before version 0.8.0 to the current storage format.

| Kind | Name |
|------|------|
| `class` | `LegacyUnpickler` |
| `def` | `find_pickle_files` |
| `def` | `convert` |
| `def` | `_read` |
| `def` | `main` |

#### `profile_memory.py`

Measure the Python memory that the in-memory stores keep after repeated use.

| Kind | Name |
|------|------|
| `def` | `documents` |
| `def` | `embedder` |
| `def` | `file_sync` |
| `def` | `versions` |
| `def` | `profile` |
| `def` | `main` |

#### `quickstart.py`

Set up a source checkout for development.

| Kind | Name |
|------|------|
| `def` | `main` |

#### `render_release.py`

Insert the image into the manifests that ``kubectl kustomize`` has rendered.

| Kind | Name |
|------|------|
| `def` | `render` |

#### `run_public_benchmark.py`

Measure how much shorter the default outline is than its source.

| Kind | Name |
|------|------|
| `def` | `_measure` |
| `def` | `build_parser` |
| `def` | `main` |

#### `smoke_mcp_server.py`

Test the life cycle of a document on a running MCP server, over standard input or HTTP.

| Kind | Name |
|------|------|
| `class` | `SmokeFailure` |
| `async def` | `_call` |
| `async def` | `stdio_session` |
| `async def` | `_wait_until_guarded` |
| `async def` | `http_session` |
| `async def` | `run_lifecycle` |
| `def` | `main` |

#### `test_simulation.py`

Print the ratio that the adaptive rate allocator selects as a context window fills up.

| Kind | Name |
|------|------|
| `def` | `build_graph` |
| `def` | `main` |

#### `token_saver_proxy.py`

Run the MCP proxy from a source checkout.

_No top-level classes or functions._

### Other files

- `install_mcp.sh`
- `README.md`

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
