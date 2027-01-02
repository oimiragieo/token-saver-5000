# Folder guide: `src/cli_benchmark/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

Measure the token savings of compression with coding agents on the command line.

_No top-level classes or functions._

#### `compressor.py`

Compress benchmark documents with the script of the context compression skill.

| Kind | Name |
|------|------|
| `class` | `CompressResult` |
| `def` | `compress_file` |
| `def` | `compress_text` |

#### `corpus.py`

Load the documents and the prompt of the CLI benchmark.

| Kind | Name |
|------|------|
| `class` | `CorpusEntry` |
| `def` | `load_manifest` |
| `def` | `load_corpus` |
| `def` | `load_all_corpus` |
| `def` | `build_prompt` |

#### `pricing.py`

Prices of models and the cost of token counts.

| Kind | Name |
|------|------|
| `def` | `compute_cost` |
| `def` | `get_model_rates` |
| `def` | `is_known_model` |
| `def` | `list_priced_models` |

#### `project_scaffold.py`

Create temporary project directories for the MCP mode of the CLI benchmark.

| Kind | Name |
|------|------|
| `def` | `_mcp_settings_claude` |
| `def` | `_mcp_settings_gemini` |
| `def` | `create_vanilla` |
| `def` | `create_with_mcp` |
| `def` | `cleanup` |

#### `providers.py`

Run prompts with coding agents on the command line and read their token usage.

| Kind | Name |
|------|------|
| `def` | `_find_cli` |
| `def` | `is_available` |
| `def` | `run_prompt` |
| `def` | `_build_command` |
| `def` | `_parse_json_output` |
| `def` | `_parse_claude_result` |
| `def` | `_parse_gemini_result` |
| `def` | `_parse_opencode_result` |
| `def` | `_parse_codex_result` |

#### `results.py`

Results of the CLI benchmark and their output as JSON or as a table.

| Kind | Name |
|------|------|
| `class` | `CLIResult` |
| `class` | `ComparisonResult` |
| `def` | `_aggregate_repeats` |
| `class` | `BenchmarkReport` |

#### `runner.py`

Run the comparisons of the CLI benchmark.

| Kind | Name |
|------|------|
| `def` | `run_benchmark` |
| `def` | `run_search_compress_benchmark` |
| `def` | `_run_skill_comparison` |
| `def` | `_run_mcp_comparison` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
