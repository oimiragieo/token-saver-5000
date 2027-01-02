# Deployment and operations

This page is for operators who run a self-hosted server. It describes the deployment options, the configuration, the limits, monitoring, backups and upgrades. To install the server on your own computer, start with [Getting started](../getting-started/GETTING_STARTED.md).

- [Select a deployment](#select-a-deployment)
- [Requirements](#requirements)
- [Configuration](#configuration)
- [Limits](#limits)
- [Monitoring](#monitoring)
- [Backup](#backup)
- [Upgrading](#upgrading)

## Select a deployment

| Situation | Deployment |
| --- | --- |
| One person, one computer | [Local installation](../getting-started/GETTING_STARTED.md). The MCP client starts the server |
| Isolation from the host, or no Python installation | [Docker](DOCKER.md) with standard input and output |
| Several clients of one trusted group | [Docker with MCP over HTTP](DOCKER.md#mcp-over-http) |
| A Kubernetes cluster | [Kubernetes manifests](../../deployment/kubernetes/README.md) |
| Several customers or groups that must not see each other's data | One server for each group. See [Multi-tenant deployment](SAAS_MULTI_TENANT.md) |

Read the [security policy](SECURITY.md) before you make a server available over a network.

One server process owns one data directory. The server keeps its documents in memory, so several instances with the same directory overwrite each other's data, and instances with different directories return different results. The server cannot be scaled horizontally.

## Requirements

| Resource | Requirement |
| --- | --- |
| Python | 3.10 to 3.14 for a local installation. The `chromadb` extra supports 3.10 to 3.12 |
| Memory | At least 1 GB. Plan 2 GB or more for many documents. All documents are kept in memory |
| Disk | The embedding model needs about 130 MB. Each document is stored with its embeddings and up to 10 complete versions |
| Network | Access to `huggingface.co` for the first start of a local installation. The container image contains the model |

## Configuration

The server reads environment variables when it starts. Set them in the `env` object of the client configuration, in the container or in the ConfigMap. [`.env.example`](../../.env.example) lists all variables. The server does not read `.env` files itself.

The most important settings are:

| Variable | Default | Description |
| --- | --- | --- |
| `GOTCONTEXT_DATA_DIR` | `.semantic_modulator_data` in the working directory, `/data` in the container | Directory for all stored data. Set an absolute path |
| `MCP_TOOL_PROFILE` | `full` | `full` for all tools, `core_stable` for the seven document tools |
| `MCP_TRANSPORT` | `stdio` | `http` makes the server available over the network |
| `MCP_HTTP_TOKEN` | None | Token for HTTP clients, at least 32 characters |
| `MCP_HTTP_HOST`, `MCP_HTTP_PORT` | `127.0.0.1`, `8000` | Address of the MCP endpoint. The container uses `0.0.0.0` |
| `MCP_HTTP_FILES_DIR` | None | The only directory that tools can read over HTTP |
| `GOTCONTEXT_ALLOWED_DIRS` | See [Readable directories](SECURITY.md#readable-directories) | Directories that tools can read with the `stdio` transport |
| `HTTP_ENABLED` | `false` | Starts the health and metrics server |
| `HTTP_HOST`, `HTTP_PORT` | `127.0.0.1`, `8080` | Address of the health and metrics server. The container uses `0.0.0.0` |
| `HTTP_METRICS_TOKEN` | None | Bearer token for `/metrics` |
| `EMBEDDING_TIER` | `standard` | `standard` uses PyTorch, `onnx` uses ONNX Runtime. The container uses `onnx` |
| `DEFAULT_TEXT_MODEL` | `BAAI/bge-small-en-v1.5` | Embedding model |
| `GOTCONTEXT_SEARCH_RANKING` | `vector` | Search ranking. `vector` uses vectors, `hybrid` combines vectors and keywords, `auto` uses keywords only for distinctive terms and is experimental |

### Embedding model

To use another Sentence Transformers model, set `DEFAULT_TEXT_MODEL`. When a stored document was embedded with a different model, the server calculates its vectors again on first use. Before you change the model in production, test the search quality with your own documents. Most similarity thresholds were chosen for the default model. The container image contains only the default model.

### Storage backend

Documents are stored as JSON files. When the `chromadb` package is installed, the server stores their text and embeddings in ChromaDB. Existing JSON documents stay available and move to ChromaDB when they are saved again. Documents in ChromaDB are not available while the package is not installed. Back up the data directory before you change the backend.

## Limits

| Limit | Value | Setting |
| --- | --- | --- |
| Text in one `ingest_context` call | 1,000,000 bytes | `MAX_TEXT_LENGTH_BYTES` |
| One document | 100 MB | Fixed |
| All documents | 1,024 MB of text, 1,000 documents | Fixed |
| Documents in one batch | 100 | Fixed |
| Files in one `ingest_directory` call | 50, at most 100 | Parameter `max_files` |
| Response for `file_url` | 10 MB. The limit for the text applies as well | Fixed |
| HTTP request | 4 MiB | Fixed |
| Versions of a document | 10 | Fixed |
| Tool result | 49,000 characters. Longer results are replaced by a preview of 2,000 characters | `TOOL_RESULT_HARD_LIMIT`, `TOOL_RESULT_PREVIEW` |
| Saved originals of compressed outputs | 50 entries, 100 MB | `TEE_MAX_ENTRIES`, `TEE_MAX_SIZE_MB` |
| Memories | 1,000 | `MAX_MEMORY_ENTRIES` |
| Playbooks | 100 | `MAX_ACE_CONTEXTS` |
| Prompt templates | 500 | `MAX_PROMPT_TEMPLATES` |
| Connector feeds | 200 | `MAX_CONNECTOR_FEEDS` |
| Handoff bundles | 500 | `MAX_HANDOFF_BUNDLES` |
| Timeline events | 50,000 | `MAX_TIMELINE_EVENTS` |
| Versions of each passage in the history of a document | 20 | `MAX_FACT_VERSIONS` |
| Multimodal documents | 200 | `MAX_MULTIMODAL_DOCUMENTS` |

When saved originals, memories, prompt templates, connector feeds, handoff bundles or multimodal documents reach their limit, the server removes the oldest ones. For playbooks, it removes the one that was not used for the longest time.

The memory use of the process is measured and not limited. `check_resource_health` reports a warning at 2,048 MB. Use the limits of the container or the operating system to enforce a maximum.

### Rate limits

The server delays calls that exceed a rate. It does not reject them. A burst of twice the rate is accepted at once.

| Variable | Default | Tools |
| --- | --- | --- |
| `RATE_LIMIT_INGEST` | 10 per second | `ingest_context` |
| `RATE_LIMIT_BATCH` | 2 per second | `batch_ingest_documents` |
| `RATE_LIMIT_COMPRESSION` | 5 per second | Dialogue memory, playbooks, `check_blind_spots` and `detect_hallucination` |

The limits apply to the whole process and not to individual callers. Limit requests for each caller in the gateway.

## Monitoring

### Health checks

With `HTTP_ENABLED=true`, a separate server provides these endpoints:

| Endpoint | Result |
| --- | --- |
| `/health/liveness` | 200 while the process answers |
| `/health/readiness` | 200 when the components are ready, 503 when one of them has failed. Checks the embedding model, the storage, the cache and free disk space |
| `/health/diagnostics` | Readiness and the use of memory, disk and cache |
| `/metrics` | Metrics in the Prometheus text format |

Keep this port on a private network. Only `/metrics` can be protected with a token. Results are cached for 10 seconds.

### Metrics

| Metric | Type | Description |
| --- | --- | --- |
| `tool_calls_total` | Counter | Tool calls, with the labels `tool` and `status` (`success` or `failure`) |
| `tool_call_duration_seconds` | Histogram | Duration of tool calls, with the label `tool` |
| `documents_processed_total` | Counter | Processed documents and operations, with the labels `operation`, `fidelity_level` and `status` |
| `compression_ratio` | Histogram | Original tokens divided by skeleton tokens, for each ingested document |
| `active_documents` | Gauge | Documents in memory |
| `processing_latency_seconds` | Histogram | Duration of operations on prompt templates and experiments |
| `errors_total` | Counter | Failed operations on prompt templates and experiments |
| `cache_hit_ratio` | Gauge | Share of cached tokens in the last telemetry of a model provider |
| `provider_cache_*` | Counter | Cached tokens and estimated savings from the telemetry of a model provider |

`tool_calls_total` does not count calls with arguments that do not match the schema of the tool, because these never reach the tool.

### Logs

Logs are JSON objects on standard error, including the warnings of libraries and the requests to the MCP endpoint. Known credential formats are removed, but logs can contain document identifiers and file paths. An error that stops the start of the server is written as a Python traceback.

### Traces

The tools for prompt templates, model providers, memories, connectors, handoff bundles and experiments create OpenTelemetry traces. They are exported over OTLP/gRPC when `OTEL_EXPORTER_OTLP_ENDPOINT` is set or `OTEL_ENABLE_OTLP` is `true`. The export needs the `observability` extra. The container image does not contain the exporter.

## Backup

Stop the server and copy the complete data directory, or create a snapshot of the volume. A copy of a running server can contain incomplete changes. The [storage overview](../reference/ARCHITECTURE.md#storage) describes the content of the directory.

The data is not encrypted. Protect backups in the same way as the original documents. Some data is [kept only in memory](../guides/MCP_TOOLS_GUIDE.md#data-that-is-kept-in-memory) and is not part of a backup.

## Upgrading

Read the [release notes](../../CHANGELOG.md) first.

### Upgrade process

1. Stop every server that writes to the data directory. Record the current version or image digest, the storage backend and the value of `GOTCONTEXT_DATA_DIR`.
2. Create a [backup](#backup) of the entire directory. Keep it separate from the live data and check that it can be restored into an empty directory.
3. Update the package or the container image. Use the same storage backend. If an old container stored data under `/app/.semantic_modulator_data`, mount that volume at `/data`.
4. Start the new version with a copy of the backup. Check that `list_documents`, `read_skeleton` and `search_semantic` return a known document in its original scope. Ingest a test document, restart the server, read the document and delete it. Then switch the live server.

### Version compatibility

#### From 0.11.0

The default embedding model changed from `all-MiniLM-L6-v2` to `BAAI/bge-small-en-v1.5`. The server calculates the vectors of a stored document again before the first search that needs them, and saves the result. This search takes longer, especially with many documents. You do not have to ingest documents again.

To keep the previous model in a local installation, set `DEFAULT_TEXT_MODEL=all-MiniLM-L6-v2`. The container image contains only the new model.

#### Storage formats

The JSON backend reads documents that earlier versions stored as separate JSON and NumPy files. It writes format 3, which contains the graph, the text and the vectors in one JSON file. While a document is replaced, the disk needs space for both versions.

The optional ChromaDB backend reads collections of earlier versions. For each change, it writes a new collection and its graph, and then a `.chroma` manifest in `documents/` that makes the new version visible. Keep the manifests, the graph files and the database together. If the process stops during a change, the incomplete version remains on the disk but is not read.

### Rollback

1. Stop the server. Keep the current data directory, so that new documents can be recovered.
2. Restore the backup from before the upgrade into an empty directory or volume.
3. Start the earlier version with this copy. Do not use the directory of the newer version, because earlier versions may not read its format.
4. Check the known document and its search results before you allow traffic.
5. Ingest the documents again that were added after the backup.

## Support

See [Troubleshooting](../guides/TROUBLESHOOTING.md) for common problems. Open an [issue](https://github.com/oimiragieo/token-saver-5000/issues) for defects. Report vulnerabilities [privately](SECURITY.md#reporting-a-vulnerability).
