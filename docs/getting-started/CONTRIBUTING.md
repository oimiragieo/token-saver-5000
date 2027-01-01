# Contributing

This page is for developers who want to change the server, its documentation or its tests. It describes the development setup, the checks and the requirements for a pull request.

- [Development setup](#development-setup)
- [Checks](#checks)
- [Code and tests](#code-and-tests)
- [Documentation](#documentation)
- [Public repository files](#public-repository-files)
- [Pull requests](#pull-requests)
- [License](#license)

For a large change, open an [issue](https://github.com/oimiragieo/token-saver-5000/issues) first and describe the problem and the proposed solution. Report vulnerabilities [privately](../deployment/SECURITY.md#reporting-a-vulnerability). Be respectful and constructive in all discussions.

## Development setup

You need Git and Python 3.10 to 3.14. CI uses Python 3.12 for most checks.

1. Fork the repository on GitHub and clone your fork:

   ```bash
   git clone https://github.com/YOUR_USERNAME/token-saver-5000.git
   cd token-saver-5000
   git remote add upstream https://github.com/oimiragieo/token-saver-5000.git
   ```

2. Create and activate a virtual environment as described in [Python environment for development](GETTING_STARTED.md#python-environment-for-development).

3. Install the project with the development tools:

   ```bash
   python -m pip install -r requirements.txt -e ".[dev]"
   ```

4. Check the installation. The first run downloads the embedding model:

   ```bash
   python scripts/check_setup.py
   ```

`python scripts/quickstart.py` installs the project, runs this check, the functional tests and an example in one step.

## Checks

Run the tests for the part that you changed first, then the formatter and the linter:

```bash
python -m pytest -o addopts= -q tests/test_mcp_routing.py tests/test_docs_contracts.py
python -m black --check src tests scripts
python -m ruff check src tests scripts
```

The configuration in [`pyproject.toml`](../../pyproject.toml) sets a line length of 100 characters. CI runs the complete test suite and requires a coverage of at least 70%:

```bash
python -m pytest tests -q --cov=src --cov-report=term --cov-fail-under=70
```

After you change modules or public symbols, update the generated folder guides:

```bash
python scripts/generate_claude_folder_guides.py
```

Add the changed `claude.md` files to your commit. CI compares them with the source. [GitHub Actions](../../.github/WORKFLOWS.md) describes all workflows.

## Code and tests

- Use type hints for function signatures, and docstrings for public functions and classes.
- Follow the structure described in [Architecture](../reference/ARCHITECTURE.md). Add tools through the registry described in [MCP routing](../reference/MCP_ROUTING.md).
- Keep the `Skeleton-Version` marker, the node identifiers and the ability to read the original content with `RAW`.
- Add a test that fails without your change. Name the test after the behavior, for example `test_scoped_document_is_available_after_restart`.
- Use a temporary directory for tests that write data.
- Do not add a measured value, such as a compression ratio, to the documentation without a command that reproduces it. Use the [benchmark harness](../guides/BENCHMARK_HARNESS.md).

## Documentation

Update the documentation in the same pull request as the behavior:

| Change | File |
| --- | --- |
| Tool, parameter or result | [MCP tools guide](../guides/MCP_TOOLS_GUIDE.md) |
| Environment variable or limit | [`.env.example`](../../.env.example) and [Deployment and operations](../deployment/DEPLOYMENT.md) |
| Security control | [Security policy](../deployment/SECURITY.md) |
| Component or data flow | [Architecture](../reference/ARCHITECTURE.md) |
| Any change that users notice | [Release notes](../../CHANGELOG.md) |

Write in American English and in complete sentences. State limits plainly, and check every command and example before you commit it.

## Public repository files

Commit source, tests, reproducible fixtures and configuration examples. Keep local client configuration, planning notes, generated reports and evaluation output outside the public tree.

- Keep `.env.example` and the [sample MCP configurations](../../config/) usable without personal paths or account data.
- Benchmark runs generate local reports. Only the [thresholds](../../artifacts/benchmarks/golden_thresholds.json) are versioned. CI uploads reports separately.
- Before you push, review `git diff --cached --name-status` and run `python -m pytest -o addopts= -q tests/test_readme_and_public_guides.py`. To diagnose an ignored path, use `git check-ignore -v --no-index <path>`.

Ignore rules affect only untracked files. Removing a tracked path in a new commit leaves previous revisions unchanged.

## Pull requests

1. Create a branch from `main`, for example `fix/scoped-restart` or `docs/file-sync`.
2. Keep the change small and limited to one subject.
3. Write commit messages in the form `type(scope): subject`. Common types are `feat`, `fix`, `docs`, `refactor`, `test` and `chore`. Explain the reason in the body when it is not obvious.
4. Run the [checks](#checks).
5. Open the pull request. Describe the problem, the solution and how you tested it, and link related issues.

A pull request can be merged when CI passes, the tests cover the change and the documentation is current.

## License

Submit only work that you have the right to contribute. By contributing, you agree to license your contributions under the [Business Source License 1.1](../../LICENSE), including its change to Apache 2.0. You retain your copyright.

Identify third-party code, models or data in your pull request. Include the upstream link, revision, license and required notices. Update [NOTICE](../../NOTICE) when necessary. Maintainers must confirm permission separately before they offer a contribution under different commercial terms.
