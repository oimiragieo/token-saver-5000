# MCP request routing

This page describes how the server publishes its tools and how a tool call reaches its handler. It is for contributors who add or change a tool. Users of the tools find them in the [tools reference](../guides/MCP_TOOLS_GUIDE.md).

## Request flow

1. The client connects to [`src/server.py`](../../src/server.py) through standard input and output or through HTTP.
2. [`bind_mcp_handlers()`](../../src/semantic_modulator/app/router_binding.py) receives the requests for tools, prompts and resources.
3. The MCP library validates the arguments of a tool call against the input schema.
4. [`route_tool_call()`](../../src/handlers/mcp_core/dispatch.py) checks that the tool exists and belongs to the active profile, applies additional [input checks](../../src/validation_hooks.py), and calls the handler.
5. The handler in `src/handlers/` returns a JSON text. The [response formatter](../../src/response_formatter.py) adds the common fields and limits the size.

Exceptions and results with the status `error` are returned as MCP tool errors, with `isError` set to true.

## Modules

The registry and the schemas are in `src/handlers/mcp_core/`:

| Module | Content |
| --- | --- |
| [`registry.py`](../../src/handlers/mcp_core/registry.py) | Associates each tool schema with its handler. `registered_tools(profile)` returns the entries of a profile |
| [`setup.py`](../../src/handlers/mcp_core/setup.py) | `setup_mcp_tools(profile)` returns the schemas for the client |
| [`dispatch.py`](../../src/handlers/mcp_core/dispatch.py) | `route_tool_call(name, args, context, tool_profile)` |
| [`_constants.py`](../../src/handlers/mcp_core/_constants.py) | `SCOPE_PROPERTIES` and `CORE_STABLE_TOOL_NAMES` |
| [`_profile.py`](../../src/handlers/mcp_core/_profile.py) | Names of the profiles |
| [`tool_effects.py`](../../src/handlers/mcp_core/tool_effects.py) | Annotations that state whether a tool changes or deletes data |
| `schemas_*.py` | Tool schemas, one module for each group of tools |

The handlers for documents are divided into `compression_handlers_ingest.py` for storing and deleting, `compression_handlers_read.py` for reading and search, and `compression_handlers_extended.py` for batches, directories and code. `compression_handlers.py` exports all of them under one name.

## Profiles

`MCP_TOOL_PROFILE` selects the tools that the client receives: `full`, which is the default, or `core_stable`. A call to a tool outside the active profile returns an error. See [tool profiles](MCP_TOOL_COUNTS.md).

## Handler context

Each handler is an `async` function with the parameters `context` and `args`. [`HandlerContext`](../../src/types.py) lists the components of the context, for example `compressor`, `persistence`, `resource_manager` and `path_validator`.

## Scope fields

Schemas with scope fields include `SCOPE_PROPERTIES`: `workspace_id`, `user_id`, `agent_id` and `session_id`. Handlers add the scope to the identifier of a document. The fields organize data. They are not access control, as described in [multi-tenant deployment](../deployment/SAAS_MULTI_TENANT.md).

## Add a tool

1. Write the handler in the module of its group in `src/handlers/`.
2. Add the schema to the matching `schemas_*.py` module.
3. Add the pair to `registry.py`.
4. If the tool changes or deletes data, add it to `tool_effects.py`.
5. Update the count in [tool profiles](MCP_TOOL_COUNTS.md) and describe the tool in the [tools reference](../guides/MCP_TOOLS_GUIDE.md).
6. Run the contract tests:

   ```bash
   python -m pytest -o addopts= -q tests/test_all_tools_have_handlers.py tests/test_mcp_routing.py tests/test_mcp_scope_properties.py tests/test_docs_contracts.py
   ```

## Related pages

- [Design decision: separate registration and dispatch](../design/2026-08-22-mcp-core-split.md)
- [Architecture](ARCHITECTURE.md)
