# Troubleshooting

This page lists common problems with a self-hosted server, their causes and their solutions. Start with the diagnosis, then open the section that matches the message or the symptom.

## Diagnosis

| Command or tool | What it shows |
| --- | --- |
| `token-saver-install-mcp --doctor --human` | Detected server command and client configuration files |
| `python scripts/check_setup.py` | Python version, packages and a compression test. Needs a source checkout |
| `python scripts/smoke_mcp_server.py --command gotcontext-mcp` | Complete protocol test with temporary storage. Needs a source checkout |
| `list_documents` | Stored documents and resource use |
| `check_environment` | Model, memory, changed source files and disk space of the running server |

The server writes its logs to standard error. MCP clients usually store them in their own log files. When you start `gotcontext-mcp` in a terminal, it waits for a client and prints no result. This is the expected behavior.

## Installation

### No matching package version

The server needs Python 3.10 to 3.14. Check the version with `python --version` and use a new virtual environment. The `chromadb` extra supports Python 3.10 to 3.12. The server works without it and then stores documents as JSON.

### The command is not found

With uv, run `uv tool update-shell` and open a new terminal. In a virtual environment, activate the environment first. In the client configuration, use the absolute path that `token-saver-install-mcp --print-config` prints, because desktop applications often do not use the `PATH` of your shell.

### `ModuleNotFoundError`

The client starts a different Python installation from the one that contains the server. Use the printed configuration, or install the package in the environment that the client uses.

## Client connection

### The client does not show the tools

1. Check that the configuration file is valid JSON and contains the entry `token-saver`.
2. Restart the client completely.
3. Read the client's log for an error message of the server.
4. Run the smoke test. When it passes, the problem is in the client configuration.

With `MCP_TOOL_PROFILE=core_stable`, only seven tools are available. This is intended.

### The first call takes a long time

The server loads the embedding model on first use. The first call also downloads about 130 MB from Hugging Face. When the client reports a timeout, run `python scripts/check_setup.py` once to download the model, then restart the client.

### HTTP transport

| Response | Cause |
| --- | --- |
| `MCP_HTTP_TOKEN must have at least 32 characters` | The server did not start because the token is missing or too short |
| `401 Unauthorized` | The header `Authorization: Bearer <token>` is missing or wrong |
| `403 Browser requests are not supported` | The request has an `Origin` header. The server does not accept requests from web pages |
| Connection refused | The server listens on `127.0.0.1` by default. In a container, set `MCP_HTTP_HOST` and publish the port. Read [MCP over HTTP](../deployment/SECURITY.md#mcp-over-http) first |

The health server on port 8080 does not serve MCP. MCP uses port 8000 and the path `/mcp`.

## Embedding model

### The model cannot be downloaded

The server needs access to `huggingface.co` once. Behind a proxy, set `HTTPS_PROXY` in the environment of the server. On a computer without internet access, copy the Hugging Face cache from another computer, or use the [container image](../deployment/DOCKER.md), which contains the model.

The message `Embedding tier standard failed and TF-IDF fallback is not a valid substitute` means that the model could not be loaded. The server stops the operation, because the vectors of the TF-IDF method do not represent meaning. The original error is part of the message.

### Changed model

After a change of `DEFAULT_TEXT_MODEL`, the server calculates the stored vectors again when a document is first used. The first search can take longer. You do not need to ingest documents again.

## Documents

### `Document '…' not found` or `Node ID … not found`

- The document was stored with scope fields. Pass the same `workspace_id`, `user_id`, `agent_id` and `session_id` to every call, including `modulate_region`. See [Scope fields](MCP_TOOLS_GUIDE.md#scope-fields).
- The server uses a different data directory. Without `GOTCONTEXT_DATA_DIR`, the location depends on the working directory in which the client starts the server. Set an absolute path.
- The document was ingested again, and its nodes changed. Read the skeleton again.

### The skeleton is as large as the document

Small documents do not benefit from compression. The default selection also keeps 80% of the nodes of documents below 8,000 words. Set `skeleton_ratio` in `ingest_context` to a lower value, for example 0.2, or use a search instead of the complete skeleton. Long scope values also enlarge a skeleton, because every node identifier contains them.

### Information is missing from the skeleton

A skeleton is a selection and not a summary of everything. Search for the information with `search_semantic` and read the node with `RAW`. To keep nodes with specific words, pass `anchored_keywords` to `read_skeleton`.

### Search results do not match the question

- Use a complete question or several specific words.
- Increase `top_k` and limit the search to one document with `file_id`.
- For exact identifiers or error codes, set `GOTCONTEXT_SEARCH_RANKING=hybrid`. The search then combines vectors and keywords.
- Scores describe the order of the results. They are not a probability that a result is correct.

### `Access denied: file_path must be within allowed directories`

The server reads only the directories described in [Readable directories](../deployment/SECURITY.md#readable-directories). Set `GOTCONTEXT_ALLOWED_DIRS` to the directories that you need. Over HTTP, only files below `MCP_HTTP_FILES_DIR` are available. Alternatively, send the content as `text`.

### Size and storage limits

| Message | Solution |
| --- | --- |
| `Document too large` | Divide the document |
| `Total storage limit exceeded` or `Too many documents` | Delete documents that you no longer need with `delete_document` |
| `_truncated` in a result | The result was longer than the limit for tool results. Request fewer nodes or a smaller `top_k` |

[Limits](../deployment/DEPLOYMENT.md#limits) lists the values.

### Documents are missing after a restart

Check `GOTCONTEXT_DATA_DIR`, and check that the process can write to the directory. The result of `ingest_context` contains a warning when a document could not be saved. Playbooks, dialogue histories and some other data are [kept only in memory](MCP_TOOLS_GUIDE.md#data-that-is-kept-in-memory).

Files in the Pickle format of early releases are not loaded. Convert them with `python scripts/migrate_pickle.py`.

## Performance

- **Memory.** All documents are loaded into memory. Delete unused documents, and keep `PRELOAD_CODE_MODEL` off. The container image uses ONNX and needs less memory than PyTorch.
- **Slow ingestion.** The embedding model uses most of the time. Use a GPU with PyTorch, or divide large collections into several calls of `ingest_directory`.
- **Waiting calls.** When many calls arrive at once, the [rate limits](../deployment/DEPLOYMENT.md#limits) delay them. They are not rejected.

## Dialogue memory

- **A critical message is shortened.** `afm_build_context` gives priority to the latest and to critical messages, but a very small budget can still shorten or remove them. Increase `budget_tokens`. The classification uses English keywords.
- **The history is empty after a restart.** Call `afm_export_history` before the server stops and `afm_import_history` afterward.

## Report a problem

Open an issue in the [repository](https://github.com/oimiragieo/token-saver-5000/issues) with the version of the server, the Python version, the operating system, the client, the exact message and the steps that lead to the problem. Remove document content, tokens and personal paths from logs. Report vulnerabilities as described in [Reporting a vulnerability](../deployment/SECURITY.md#reporting-a-vulnerability).
