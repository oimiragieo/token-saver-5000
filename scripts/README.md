# Scripts

[Repository overview](../README.md) · [Setup guide](../docs/getting-started/GETTING_STARTED.md) · [Contributing](../docs/getting-started/CONTRIBUTING.md)

Run every command from the repository root, in the [development environment](../docs/getting-started/GETTING_STARTED.md#python-environment-for-development). Each Python script describes its options with `--help` or in the comment at the top of the file.

## Installation

| Script | Purpose |
| --- | --- |
| [`quickstart.py`](quickstart.py) | Installs the requirements and the package, then runs the setup check, the functional tests and an example. `--skip-install` uses the packages that are already installed. |
| [`check_setup.py`](check_setup.py) | Checks the Python version, packages, imports, embedding model and one compression round trip. The exit status is 1 if a check fails. |
| [`install_mcp.sh`](install_mcp.sh) | Writes the Claude Desktop configuration. It runs the same installer as the `token-saver-install-mcp` command. |
| [`token_saver_proxy.py`](token_saver_proxy.py) | Runs the [MCP proxy](../docs/reference/PROXY.md) from a source checkout. |
| [`migrate_pickle.py`](migrate_pickle.py) | Converts pickle files written before version 0.8.0 to the current storage format. Stop the server first. |

The installed command configures other clients too:

```bash
token-saver-install-mcp --project-config            # this project, with absolute paths
token-saver-install-mcp --portable-project-config   # this project, without paths, to share it
token-saver-install-mcp --print-config              # print the configuration, write nothing
token-saver-install-mcp --doctor                    # show the current state
```

## Benchmarks

| Script | Measures |
| --- | --- |
| [`run_public_benchmark.py`](run_public_benchmark.py) | Word counts of the samples and their outlines. [BENCHMARK.md](../BENCHMARK.md) describes the method and results. |
| [`benchmarks/run_benchmarks.py`](benchmarks/run_benchmarks.py) | Compression of fixed test documents against minimum values. See [the harness guide](../docs/guides/BENCHMARK_HARNESS.md). |
| [`benchmarks/check_benchmark_guard.py`](benchmarks/check_benchmark_guard.py) | Compares the reports of `run_benchmarks.py` with [`golden_thresholds.json`](../artifacts/benchmarks/golden_thresholds.json). |
| [`benchmarks/run_feature_checks.py`](benchmarks/run_feature_checks.py) | Checks the cache, routing, recovery and code budget features together and writes a JSON report. |
| [`benchmark_cujs.py`](benchmark_cujs.py) | Token counts of 13 user journeys, without API calls. |
| [`benchmark_token_savings.py`](benchmark_token_savings.py) | Token use that installed command-line assistants report. Every call is billed to your account. `--dry-run` makes no calls. |
| [`benchmark.py`](benchmark.py) | Latency of ingestion, outline generation, search and expansion. |
| [`profile_memory.py`](profile_memory.py) | Memory that the in-memory stores keep after repeated use. |
| [`test_simulation.py`](test_simulation.py) | Ratios that the adaptive rate allocator selects as a context window fills up. |

```bash
python scripts/benchmarks/run_benchmarks.py --compare baseline,query_guided,evidence_aware
python scripts/benchmarks/check_benchmark_guard.py
```

The reports are written to `artifacts/benchmarks/`, which Git ignores except for the threshold file.

## Skill workflows

These scripts process one document and print JSON. Pass the document with `--file`, `--text` or standard input.

| Script | Output |
| --- | --- |
| [`skills/profile_tokens.py`](skills/profile_tokens.py) | Token counts of the document and its outline |
| [`skills/compress_context.py`](skills/compress_context.py) | Outline, optionally selected for a question |
| [`skills/validate_evidence.py`](skills/validate_evidence.py) | Whether the document contains evidence for a question. The exit status is 1 if it does not. |
| [`skills/run_skill_workflow.py`](skills/run_skill_workflow.py) | All three results in one document |

```bash
python scripts/skills/compress_context.py --file benchmarks/corpus/medium.txt \
  --mode evidence_aware --query "What happens when the broker is down?"
```

## Maintenance

| Script | Purpose |
| --- | --- |
| [`smoke_mcp_server.py`](smoke_mcp_server.py) | Starts a server and runs a document lifecycle through an MCP client, over standard input and output or HTTP |
| [`count_mcp_tools.py`](count_mcp_tools.py) | Counts the tools in each [profile](../docs/reference/MCP_TOOL_COUNTS.md). Run it with `python -m scripts.count_mcp_tools`. |
| [`audit_env_example.py`](audit_env_example.py) | Checks that `.env.example` lists every environment variable that the code reads |
| [`check_distribution.py`](check_distribution.py) | Checks the version, license and legal files of the archives that are published to PyPI |
| [`render_release.py`](render_release.py) | Inserts the image digest into the rendered Kubernetes manifest |
| [`generate_claude_folder_guides.py`](generate_claude_folder_guides.py) | Regenerates the `claude.md` index of each code directory |
| [`check_claude_folder_guides_sync.py`](check_claude_folder_guides_sync.py) | Regenerates the indexes and fails if they differ from Git's index |
