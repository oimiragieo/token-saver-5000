# MCP Routing

How MCP tool schemas are registered and dispatched to handler modules.

[Documentation](../README.md) · [Tool profiles and counts](MCP_TOOL_COUNTS.md) · [Tool guide](../guides/MCP_TOOLS_GUIDE.md)

## Request flow

```
MCP client → src/server.py (stdio or HTTP)
  → SemanticModulatorServer (src/semantic_modulator/app/)
  → route_tool_call() in src/handlers/mcp_core/dispatch.py
  → handler module (src/handlers/*_handlers.py)
  → JSON-serializable dict / string response
```

Bootstrap wiring: `ServerFactoryService.build_default()` → `bind_mcp_handlers()` in `router_binding.py`.

## Package map (`src/handlers/mcp_core/`)

| Module | Responsibility |
|--------|----------------|
| [registry.py](../../src/handlers/mcp_core/registry.py) | `registered_tools(profile)` selects schema and handler pairs. |
| [setup.py](../../src/handlers/mcp_core/setup.py) | `setup_mcp_tools(profile)` exposes schemas from the selected registry entries. |
| [dispatch.py](../../src/handlers/mcp_core/dispatch.py) | `route_tool_call(name, args, context, tool_profile)` validates the request and invokes the registered handler. |
| `_constants.py` | `SCOPE_PROPERTIES`, `CORE_STABLE_TOOL_NAMES` |
| `_profile.py` | Profile normalization and filtering |
| `schemas_*.py` | Category `Tool(...)` literals (compression split into `schemas_compression_core.py` + `schemas_compression_batch.py`) |

## Profiles

| Profile | Env | Tools exposed |
|---------|-----|----------------|
| `full` | `MCP_TOOL_PROFILE=full` (default) | All registered tools |
| `core_stable` | `MCP_TOOL_PROFILE=core_stable` | 7 essential compression tools |

See [MCP_TOOL_COUNTS.md](./MCP_TOOL_COUNTS.md) for verification commands.

## Handler context

Handlers receive `HandlerContext` (`src/types.py`) — a TypedDict with server components:

- `compressor`, `persistence`, `resource_manager`, validators, detectors, etc.

All handlers are `async def` and return JSON-serializable structures.

## Multi-tenant scoping

Tools that support scoping include fields from `SCOPE_PROPERTIES`.

- `workspace_id`, `user_id`, `agent_id`, `session_id`

Handlers use `identity_scope` helpers for file IDs. See [multi-tenant deployment](../deployment/SAAS_MULTI_TENANT.md) for isolation requirements.

## Compression handler split (2026-08-28)

| Module | Role |
|--------|------|
| `compression_handlers.py` | Re-export facade |
| `compression_handlers_common.py` | Shared helpers and constants |
| `compression_handlers_ingest.py` | ingest, read, search, manage |
| `compression_handlers_extended.py` | batch, directory, codebase ops |

## Tests

| Test | Asserts |
|------|---------|
| `tests/test_all_tools_have_handlers.py` | `setup_mcp_tools('full')` names match `registered_tool_names('full')` |
| `tests/test_mcp_routing.py` | Routing, profiles, critical tools |
| `tests/test_mcp_scope_properties.py` | Scope fields on ACE/prompt/model schemas |

## Related

- [MCP_TOOL_COUNTS.md](./MCP_TOOL_COUNTS.md)
- [MCP Tools Guide](../guides/MCP_TOOLS_GUIDE.md)
- [Design note on the MCP core split](../design/2026-08-22-mcp-core-split.md)
