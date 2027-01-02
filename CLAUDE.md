# Token Saver 5000 repository guide

[Documentation](docs/README.md) · [Contributing](docs/getting-started/CONTRIBUTING.md) · [CI](.github/WORKFLOWS.md)

This repository contains the self-hosted `gotcontext-server` distribution. Read [`pyproject.toml`](pyproject.toml) for its entry points, Python requirements and optional dependencies. Use the [setup guide](docs/getting-started/GETTING_STARTED.md) for client configuration, data directories and transport settings.

## Codebase map

Each directory below has a generated `claude.md` index of its modules and symbols. Use these indexes to locate the implementation, then verify behavior in the source and tests.

| Directory | Guide |
| --- | --- |
| Engine | [Compression, embeddings and persistence](src/claude.md) |
| Tool handlers | [Handlers](src/handlers/claude.md) · [MCP registry and schemas](src/handlers/mcp_core/claude.md) |
| Server | [Package](src/semantic_modulator/claude.md) · [Application services](src/semantic_modulator/app/claude.md) · [API](src/semantic_modulator/api/claude.md) · [MCP adapter](src/semantic_modulator/api/mcp/claude.md) |
| Integrations | [Connectors](src/connectors/claude.md) · [Proxy](src/proxy/claude.md) · [CLI benchmarks](src/cli_benchmark/claude.md) |
| Tests | [Tests](tests/claude.md) · [Fixtures](tests/fixtures/claude.md) · [Parity](tests/fixtures/parity/claude.md) |
| Maintenance | [Scripts](scripts/claude.md) · [Benchmarks](scripts/benchmarks/claude.md) · [Skills](scripts/skills/claude.md) |

## Development

In a Python 3.12 virtual environment, install the project and the requirements used by CI. Run the most relevant tests first.

```bash
python -m pip install -r requirements.txt -e .
python -m pytest -o addopts= -q tests/test_mcp_routing.py tests/test_docs_contracts.py
python -m black --check src tests scripts
python -m ruff check src tests scripts
python -m mypy
python scripts/check_language.py
```

The last command checks documentation, docstrings, comments and messages against the [writing standard](docs/getting-started/CONTRIBUTING.md#writing-standard).

After changing modules or public symbols, run `python scripts/generate_claude_folder_guides.py`. Stage the relevant generated changes before running `python scripts/check_claude_folder_guides_sync.py`. The sync check regenerates the indexes and compares them with Git’s index.

## Interfaces

- [MCP routing](docs/reference/MCP_ROUTING.md) links the schema registry and dispatch path. Use `python -m scripts.count_mcp_tools` to inspect the profiles in the current checkout.
- Preserve the `Skeleton-Version` marker, node identifiers and the ability to expand original content. Use [the sample document](docs/getting-started/GETTING_STARTED.md#retrieve-a-source-passage) to check the client experience.
- Use a temporary directory for persistence tests. Leave `GOTCONTEXT_DATA_DIR` unset when running the [smoke test](scripts/smoke_mcp_server.py) so it uses its own working directory.
- Use the [benchmark harness](docs/guides/BENCHMARK_HARNESS.md) for regression checks. Only the threshold file is tracked under `artifacts/`. Reports are regenerated as needed.

## Public checkout

Keep machine configuration, agent state, planning notes and evaluation output local. Commit examples with placeholder values, reproducible inputs and tests. See [the public repository guidelines](docs/getting-started/CONTRIBUTING.md#public-repository-files).
