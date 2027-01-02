# Architecture

This page describes the components of the server, how a request passes through them and where data is stored. It is for developers who change the code and for operators who need to understand its runtime behavior. For the compression method, read [How it works](../guides/HOW_IT_WORKS.md).

## Overview

```text
MCP client
   |  stdio, or Streamable HTTP with a token
   v
Transport            src/server.py, src/mcp_http.py
   v
MCP binding          src/semantic_modulator/app/router_binding.py
   v
Registry, dispatch   src/handlers/mcp_core/
   v
Tool handlers        src/handlers/*_handlers*.py
   v
Engine               src/semantic_compressor*.py, src/afm.py, src/ace_framework.py, ...
   v
Storage              src/persistence.py, src/version_manager.py, data directory
```

The server is one Python process. It has no external database and no background workers. Two optional services can run with it:

- The health server ([`http_server.py`](../../src/http_server.py)) provides health checks and Prometheus metrics on a separate port. It does not serve MCP.
- The [MCP proxy](PROXY.md) is a separate command, `gotcontext-proxy`. It starts another MCP server and shortens its tool schemas and results.

## Transport

`MCP_TRANSPORT` selects the transport.

| Value | Behavior |
| --- | --- |
| `stdio` (default) | The MCP client starts the process and communicates through standard input and output. Logs are written to standard error |
| `http` | The server accepts requests at `/mcp`. Every request needs the token in `MCP_HTTP_TOKEN`. Requests are stateless. See [MCP over HTTP](../deployment/SECURITY.md#mcp-over-http) |

## Startup and shutdown

[`ServerFactoryService`](../../src/semantic_modulator/app/server_factory_service.py) creates the components and passes them to the handlers in a context dictionary. Before the server accepts requests, [`lifecycle_service.py`](../../src/semantic_modulator/app/lifecycle_service.py) loads the stored documents, the file metadata and the version histories. An invalid setting stops the start with an error message.

When the server stops, it writes the file metadata. Documents are written during ingestion, so a stop does not lose completed ingestions. The HTTP transport completes running requests for up to 20 seconds after `SIGTERM` or `SIGINT`.

## Requests

1. The MCP SDK checks the arguments against the input schema of the tool.
2. [`router_binding.py`](../../src/semantic_modulator/app/router_binding.py) passes the call to `route_tool_call`.
3. [`dispatch.py`](../../src/handlers/mcp_core/dispatch.py) checks that the tool belongs to the active profile, runs the input checks of [`validation_hooks.py`](../../src/validation_hooks.py) and calls the handler.
4. The handler checks paths, limits and scope, and calls the engine.
5. [`response_formatter.py`](../../src/response_formatter.py) limits the size of the result and adds token estimates.

An exception becomes an MCP error result. It does not stop the server. [MCP routing](MCP_ROUTING.md) describes the registry and the tool profiles.

## Engine

| Component | Source | Purpose |
| --- | --- | --- |
| Compression adapter | [`code_compression_adapter.py`](../../src/code_compression_adapter.py) | Entry point for the handlers. Forwards documents to the semantic compressor |
| Semantic compressor | [`semantic_compressor.py`](../../src/semantic_compressor.py) and the `_ingest`, `_retrieval` and `_types` modules | Nodes, graph, importance, skeletons and search |
| Embeddings | [`embeddings.py`](../../src/embeddings.py), `embeddings_onnx.py`, `embeddings_tfidf.py` | Loads one model for the whole process |
| Dialogue memory | [`afm.py`](../../src/afm.py) | Message selection within a token budget |
| Playbooks | [`ace_framework.py`](../../src/ace_framework.py) | Guidelines with confidence values |
| Answer checks | [`blind_spot_detector.py`](../../src/blind_spot_detector.py) | Compares responses with document nodes |
| Facts and timeline | [`temporal_graph.py`](../../src/temporal_graph.py) | Observation and invalidation times |
| Explicit memories | [`memory_api.py`](../../src/memory_api.py), `knowledge_compiler.py` | Stored notes and articles |
| Prompt templates and provider caches | [`prompt_registry.py`](../../src/prompt_registry.py), `provider_profiles.py`, `provider_telemetry_normalizer.py` | Versions, labels, cache checks and prices |
| Connector feeds | [`connector_registry.py`](../../src/connector_registry.py), [`src/connectors/`](../../src/connectors/) | Conversion of exported content to documents |
| Token reports | [`savings_tracker.py`](../../src/savings_tracker.py), `budget_monitor.py`, `tee_recovery.py` | Savings, budgets and saved originals |

Engine calls that use the processor for a long time run in worker threads, so the server can answer other requests. A lock for each document prevents two changes to the same document at the same time. The result of an ingestion becomes visible only when it is complete.

## Identity and scope

[`identity_scope.py`](../../src/identity_scope.py) combines `workspace_id`, `user_id`, `agent_id`, `session_id` and the document identifier into one internal identifier. Every node identifier starts with it. Searches compare the scope before they select the best results. The fields organize data and do not protect it. See [Multi-tenant deployment](../deployment/SAAS_MULTI_TENANT.md).

## Storage

All files are below the data directory, `GOTCONTEXT_DATA_DIR`. The default is `.semantic_modulator_data` in the working directory of the server.

| Path | Content |
| --- | --- |
| `documents/` | Text, embeddings and graph of each document |
| `chromadb/` | Text and embeddings when the `chromadb` extra is installed |
| `versions/` | The last 10 versions of each document |
| `afm_history/` | Exported dialogue histories |
| `sessions/` | Session journals in SQLite: ingestions, savings and settings |
| `tee/` | Saved originals of compressed outputs, with credentials removed |
| `exports/` | Graph exports. `GOTCONTEXT_EXPORT_DIR` changes the location |
| `compiled/` | Articles written by `compile_knowledge` |

Data of a scope is in a subdirectory of `sessions/`, `tee/` and `compiled/`: `scopes/` and a hash of the scope. Programs that serve several accounts have such a directory below `accounts/` for each account.

File names of documents and versions are hashes of the identifiers. Files are written to a temporary name and then renamed, so an interrupted write does not damage an existing file. Data is stored in JSON, NumPy and SQLite formats. Pickle files from releases before the JSON format are not loaded. Convert them with [`scripts/migrate_pickle.py`](../../scripts/migrate_pickle.py).

Use one data directory for one server process. The server does not coordinate several processes that write to the same directory.

## Performance

| Operation | Cost |
| --- | --- |
| Ingestion | The model calculates one embedding for each node. This is usually the largest part |
| Graph | Compares all pairs of up to 2,500 nodes in blocks of 256, so memory use stays limited |
| Search | Compares the query with every node in the selected scope |

All loaded documents are kept in memory. [Limits](../deployment/DEPLOYMENT.md#limits) lists the configurable and the fixed limits. The repository contains a [benchmark](../../BENCHMARK.md) with the commands to reproduce it.

## Observability

- Logs are JSON objects on standard error. [`redaction.py`](../../src/redaction.py) removes known credential formats.
- [`metrics.py`](../../src/metrics.py) defines the Prometheus metrics that the health server publishes at `/metrics`.
- [`observability.py`](../../src/observability.py) creates OpenTelemetry traces for the tools for prompts, providers, memories, connectors, handoff bundles and experiments. Calls of the document tools are not traced.

See [Monitoring](../deployment/DEPLOYMENT.md#monitoring).

## Extending the server

- **Add a tool.** Add the schema and the handler to the registry as described in [MCP routing](MCP_ROUTING.md), and add tests.
- **Use another embedding model.** Set `DEFAULT_TEXT_MODEL`. Stored vectors are calculated again on first use. Test the search quality before you change it in production, because most similarity thresholds were chosen for the default model.
- **Add a connector.** Subclass the base class in [`connectors/base.py`](../../src/connectors/base.py) and add it to the connector registry.

The folder guides in [`CLAUDE.md`](../../CLAUDE.md) list the modules and symbols of each directory.

## Research background

The design uses ideas from published work on semantic communication, focus memory and context engineering. [Research synthesis](../research/RESEARCH_SYNTHESIS.md) lists the papers and states what the server implements.
