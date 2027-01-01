# Folder guide: `scripts/skills/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `compress_context.py`

Compress context with baseline/query-guided/evidence-aware modes.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

#### `profile_tokens.py`

Profile token counts for raw vs compressed context.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

#### `run_skill_workflow.py`

Run end-to-end token-saver skill workflow in one command.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

#### `validate_evidence.py`

Validate evidence sufficiency for a query against compressed context.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
