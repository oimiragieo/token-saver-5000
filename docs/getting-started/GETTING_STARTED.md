# Getting started with Token Saver 5000

[Project overview](../../README.md) · [Documentation](../README.md) · [Troubleshooting](../guides/TROUBLESHOOTING.md)

This guide is for people who install the server on their own computer. It connects an MCP client to a local server, then uses a document in this repository to check an answer against the original source.

You need Git, an MCP client and internet access for installation and the first download of the default embedding model.

## Install from source

Clone the repository once. Keep it open for the sample document and the optional verification commands.

```bash
git clone https://github.com/oimiragieo/token-saver-5000.git
cd token-saver-5000
```

### Isolated command-line installation

With [uv](https://docs.astral.sh/uv/getting-started/installation/), run the following command. It installs the `gotcontext-server` distribution in an isolated Python environment.

```bash
uv tool install --python 3.12 .
```

If the new commands are missing from your shell, run `uv tool update-shell` and open a new terminal. If you already use pipx, `pipx install .` is another option.

### Python environment for development

For running repository scripts, tests and Python examples, use a virtual environment instead. Use Python 3.12, which CI uses for most checks. The [package metadata](../../pyproject.toml) accepts Python 3.10 to 3.14.

| Platform | Create an environment | Activate it |
| --- | --- | --- |
| macOS or Linux | `python3.12 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -3.12 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

```bash
python -m pip install -e ".[dev]"
python -m pip check
```

<details>
<summary>Optional storage, code search, graph and ONNX support</summary>

The server stores documents as JSON files. To store them in ChromaDB, use Python 3.10 to 3.12 and run `python -m pip install -e ".[chromadb]"`. Existing JSON documents stay available and move to ChromaDB when they are saved again. The `code` extra adds `tensor-grep` for the `search_code` tool, and the `vis` extra adds `pyvis` for HTML graphs.

To export ONNX models locally, start in a new virtual environment. Install the requirements and the ONNX extra in one command, so that pip selects compatible versions of Transformers and Hugging Face Hub.

```bash
python -m pip install -r requirements.txt -e ".[onnx]"
python -m pip check
```

The [Docker image](../deployment/DOCKER.md) includes a pre-exported model.

</details>

## Connect a client

First, print a configuration without changing any client files.

```bash
token-saver-install-mcp --print-config
```

1. For clients that accept `mcpServers`, merge the `token-saver` entry into the existing object. Preserve the other servers. For clients with a command field, use the printed executable and arguments.
2. Set `GOTCONTEXT_DATA_DIR` in the entry’s `env` object to a writable, persistent absolute path. Keep the existing environment entries. This keeps your documents independent of the server’s working directory.
3. Restart the client and confirm that `ingest_context` appears in the tool list. The client starts the server and communicates over standard input and output. If you run `gotcontext-mcp` in a terminal, it waits for a client.

The generated `token-saver-mcp` command and `gotcontext-mcp` start the same server. Both work with the [full or core tool profiles](../reference/MCP_TOOL_COUNTS.md). Set `MCP_TOOL_PROFILE` to `core_stable` to expose only the seven document tools.

### Client-specific helpers

| Goal | Command |
| --- | --- |
| Inspect the detected command and configuration | `token-saver-install-mcp --doctor --human` |
| Install the Claude Desktop entry | `gotcontext-setup --desktop` |
| Write an entry with absolute paths to `.mcp.json` in the project | `gotcontext-setup --project` |
| Write an entry to `.mcp.json` that can be shared with a team | `gotcontext-setup --portable-project` |
| Write the configuration of another client | `gotcontext-setup --agent <name>`. `--help` lists the names |
| Remove the desktop and current project entries | `gotcontext-setup --uninstall-all` |

Run project commands from the target workspace. The portable entry contains only the command `token-saver-mcp`, so this command must be available on the `PATH` of every computer that uses the file. See the [Claude Code guide](../guides/CLAUDE_CODE_SETUP.md) for the manual alternative.

## Retrieve a source passage

Open [the sample task queue specification](../../benchmarks/corpus/medium.txt) in your client or attach the file. The specification describes a fictional system. Its scheduling intervals are unrelated to Token Saver’s own configuration.

> Use Token Saver to ingest `benchmarks/corpus/medium.txt` as `queue`. Read its skeleton, then search for “How often does the scheduler persist state?” Expand the matching section at `RAW` fidelity and quote the answer.

The client can make the following calls using either profile.

| Step | MCP tool | Arguments |
| --- | --- | --- |
| Store the document | `ingest_context` | Set `file_id` to `queue` and pass the file’s contents as `text`. |
| Inspect the outline | `read_skeleton` | `{"file_id":"queue"}` |
| Find the scheduler | `search_semantic` | `{"file_id":"queue","query":"How often does the scheduler persist state?"}` |
| Read the original | `modulate_region` | Pass the matching `node_id` in the `node_ids` array and set `fidelity_level` to `RAW`. |

Select the result for **2.2 Scheduler**. Use the identifier returned by your server, since node boundaries can change. If the first search result is unrelated, check the other matches or search for `Scheduler Internals`.

The [source](../../benchmarks/corpus/medium.txt#L135-L137) reads as follows.

> The Scheduler persists its state to the Result Store every 60 seconds, allowing it to resume after a restart without losing scheduled task state.

The one-second tick in the preceding paragraph describes how often the scheduler checks for work. The persistence interval is **60 seconds**. Expanding the passage lets you verify which interval answers the question.

### Verify a development installation

In the activated Python environment, run the [smoke test](../../scripts/smoke_mcp_server.py) from the repository root. Use the default `full` profile with `GOTCONTEXT_DATA_DIR` unset so the test uses temporary storage. It starts its own processes and checks ingestion, retrieval, persistence after restart and deletion.

```bash
python scripts/smoke_mcp_server.py --command gotcontext-mcp
```

For measurements on the bundled corpus, follow the [benchmark guide](../../BENCHMARK.md). For a standalone workflow without a running server, see the [context compression skill](../../skills/token-saver-context-compression/SKILL.md).

## Configure the server

| Setting | Behavior |
| --- | --- |
| `GOTCONTEXT_DATA_DIR` | Defaults to `.semantic_modulator_data` under the process working directory. The container uses `/data`. Run one server for each directory. |
| `GOTCONTEXT_ALLOWED_DIRS` | Directories that tools may read. The default is the working directory and the home directory without its hidden entries. See [Readable directories](../deployment/SECURITY.md#readable-directories). |
| `MCP_TRANSPORT=stdio` | Default. The client starts the process. |
| `MCP_TRANSPORT=http` | Serves MCP at `http://127.0.0.1:8000/mcp` by default outside Docker. Supply `MCP_HTTP_TOKEN` through the environment. Clients send `Authorization: Bearer <token>`. |
| `HTTP_ENABLED=true` | Starts a separate health and metrics server on port `8080` by default. Keep it on a private interface. |

The HTTP token must be at least 32 characters long. Everyone who has it can read, change and delete all documents on that server. Use a TLS reverse proxy for remote traffic and separate servers and data stores for groups that need isolation. Review [MCP over HTTP](../deployment/SECURITY.md#mcp-over-http) and [multi-tenant deployment](../deployment/SAAS_MULTI_TENANT.md) before sharing access.

The health server exposes `/health/liveness`, `/health/readiness`, `/health/diagnostics` and `/metrics`. See [Docker configuration](../deployment/DOCKER.md) for container bind addresses and [upgrades](../deployment/DEPLOYMENT.md#upgrading) for backup and rollback steps.

## Track usage and budgets

With the `full` profile, call `check_budget` to inspect usage. Pass `record_tokens` once for each usage increment. Omit it when reading the counters. For example, the following arguments record 1,200 tokens against a session limit of 50,000.

```json
{
  "session_id": "review",
  "session_limit": 50000,
  "record_tokens": 1200
}
```

- Set defaults with `TOKEN_BUDGET_SESSION`, `TOKEN_BUDGET_DAILY` and `TOKEN_BUDGET_MONTHLY`. A supplied limit overrides the default without clearing recorded usage. Zero disables alerts for that period.
- Sessions have separate session counters. Sessions in the same account, workspace, user and agent scope share daily and monthly counters. Those reset at the next UTC day or month boundary.
- The monitor reports alerts and projections in memory. A restart resets the counters. Use durable metering for billing.

Continue with [workflow examples](../guides/WORKFLOW_ORCHESTRATION.md), [prompt caching](../guides/PROMPT_CACHING.md) or [troubleshooting](../guides/TROUBLESHOOTING.md).
