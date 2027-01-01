# Folder guide: `tests/fixtures/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

(No module docstring.)

_No top-level classes or functions._

#### `quality_gate_fixtures.py`

Documents with hand-written labels for the compression quality gate.

| Kind | Name |
|------|------|
| `class` | `QualityGateFixture` |

#### `retrieval_fixtures.py`

Documents and labeled queries for comparing the rankers (``GOTCONTEXT_SEARCH_RANKING``).

| Kind | Name |
|------|------|
| `def` | `content_words` |
| `def` | `term_count` |
| `class` | `RetrievalQuery` |
| `class` | `MultiNodeFixture` |

### Other files

- `benchmark_corpus.json`
- `skill_context_sample.txt`

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
