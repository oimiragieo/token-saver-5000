# Folder guide: `scripts/skills/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `compress_context.py`

Compress a text with the embedding model of the server, optionally for a question.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

#### `profile_tokens.py`

Measure the token counts of a text and its skeleton.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

#### `run_skill_workflow.py`

Measure and compress a text with the embedding model of the server, and check the evidence.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

#### `validate_evidence.py`

Check with the embedding model of the server whether a text contains evidence for a question.

| Kind | Name |
|------|------|
| `def` | `_read_text` |
| `def` | `build_parser` |
| `def` | `main` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
