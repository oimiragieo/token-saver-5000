# Folder guide: `scripts/benchmarks/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `check_benchmark_guard.py`

Compare benchmark reports with the configured limits. The exit code is 1 if a limit is missed.

| Kind | Name |
|------|------|
| `def` | `build_parser` |
| `def` | `_evaluate_case_set` |
| `def` | `_build_markdown_summary` |
| `def` | `main` |

#### `run_benchmarks.py`

Measure the token savings for a fixed corpus and write a JSON report.

| Kind | Name |
|------|------|
| `def` | `build_parser` |
| `def` | `main` |

#### `run_feature_checks.py`

Check the cache, routing, recovery and code budget features together and report the results.

| Kind | Name |
|------|------|
| `def` | `_sha256_text` |
| `def` | `check_cache_economics` |
| `def` | `_make_80_tool_catalog` |
| `def` | `check_tool_routing` |
| `def` | `check_context_recovery` |
| `def` | `check_code_budget` |
| `def` | `compute_paired_summary` |
| `def` | `_install_wheel_into_venv` |
| `def` | `run_wheel_check` |
| `def` | `run_feature_checks` |
| `def` | `build_parser` |
| `def` | `main` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
