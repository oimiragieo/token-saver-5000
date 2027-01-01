# Design decision: separate MCP registration and dispatch

This record explains why the package `src/handlers/mcp_core` has separate modules for schemas, registration and dispatch. It is for contributors. [Request routing](../reference/MCP_ROUTING.md) describes the current structure.

## Context

The original `src/handlers/mcp_core.py` defined tool schemas, profile membership and request dispatch in a single module. Splitting the module had to preserve imports and the client-facing tool catalog. Independent tables for registration and routing could disagree about which handlers were available.

## Decision

Keep [`src.handlers.mcp_core`](../../src/handlers/mcp_core/__init__.py) as the package entry point. Separate the input schemas by tool family and use [one registry](../../src/handlers/mcp_core/registry.py) to associate each tool with its handler.

- [Setup](../../src/handlers/mcp_core/setup.py) returns the selected profile's schemas.
- [Dispatch](../../src/handlers/mcp_core/dispatch.py) validates the request and invokes the registered handler.
- [Shared constants](../../src/handlers/mcp_core/_constants.py) define scope properties and core profile membership.

## Consequences

A tool change can affect schema discovery, routing and both profiles. To verify the contract, compare the advertised names with the registry and exercise a client call. Keep existing package imports working when reorganizing the implementation.

```bash
python -m scripts.count_mcp_tools
python -m pytest -o addopts= -q tests/test_all_tools_have_handlers.py tests/test_mcp_routing.py tests/test_docs_contracts.py
```

The [client walkthrough](../getting-started/GETTING_STARTED.md#retrieve-a-source-passage) covers ingestion, outline retrieval, semantic search and expansion through the MCP interface.
