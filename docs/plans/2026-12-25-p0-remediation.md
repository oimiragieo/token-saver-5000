# P0 Remediation Plan (2026-12-25)

**Goal:** make the shipped MCP server work end to end, stop silent data loss, close the
highest-risk security gaps, and restore a CI signal that can catch regressions.

**Method:** each fix starts with a test that fails on `0244fe3`. Changes are minimal and
grouped into one commit per root cause.

| # | ID | Change | Main files | Regression test |
|---|----|--------|------------|-----------------|
| 1 | REL-002 | Repair the two failing tests; document missing env vars; give doc-sync checks their own job so they cannot skip the test suite; build images only after tests pass | `ci.yml`, `build.yml`, `.env.example` | `tests/test_ci_workflows.py` |
| 2 | BUG-001 | Supply `retrieval_history` in the real handler context; make delete always attempt disk cleanup | `context_service.py`, `server.py`, `types.py`, `compression_handlers_ingest.py` | `tests/test_stdio_server_e2e.py` |
| 3 | SEC-001 | Resolve bundle documents only by exact scoped id | `bundle_distiller.py` | `tests/test_bundle_handlers.py` |
| 4 | SEC-002 | Confine graph exports to an export directory | `visualization_handlers.py`, `export_paths.py` | `tests/test_export_path_confinement.py` |
| 5 | SEC-003 | Validate caller-supplied read paths | `experiment_handlers.py`, `token_optimization_handlers.py` | `tests/test_read_path_confinement.py` |
| 6 | BUG-002 | Near-duplicate passages may be hidden but never dropped | `semantic_compressor.py`, `semantic_compressor_ingest.py`, `intra_doc_dedup.py` | `tests/test_ingest_content_preservation.py` |
| 7 | BUG-003 | Slice section bodies at the heading match end | `semantic_compressor.py` | `tests/test_ingest_content_preservation.py` |
| 8 | BUG-004 | Remove a document's old chunks on re-ingest | `semantic_compressor_ingest.py`, `code_compressor.py`, `code_compression_adapter.py`, `node_identity.py` | `tests/test_ingest_content_preservation.py` |
| 9 | DATA-001 | Persist batch and directory ingests | `handlers/ingest_state.py`, `compression_handlers_extended.py` | `tests/test_batch_ingest_persistence.py` |
| 10 | DATA-002 | Atomic writes for version history and sync metadata | `atomic_io.py`, `version_manager.py`, `persistence.py` | `tests/test_atomic_state_writes.py` |
| 11 | SUP-001 | Pin workflow actions to commit SHAs; verify downloaded tools | `.github/workflows/*` | `tests/test_ci_workflows.py` |
| 12 | REL-001 | Install the built wheel in a clean environment and run a real session | `ci.yml`, `scripts/smoke_mcp_server.py` | CI package-validation job |

**Dependencies:** 2 before 9 and 12 (they need a working ingest). 6 to 8 share one module and
one test file. 1 first, so later work is actually tested.

**Tests likely to need updates:** tests that assert the old duplicate-dropping behaviour, tests
that write exports to arbitrary temporary paths, and the workflow contract tests.

**Out of scope (needs a maintainer):** tagging 0.11.1, yanking 0.11.0 from PyPI, and enabling
branch protection on `main`.
