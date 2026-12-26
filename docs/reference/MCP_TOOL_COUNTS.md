# MCP tool profiles

[Documentation](../README.md) · [MCP tool guide](../guides/MCP_TOOLS_GUIDE.md) · [Request routing](MCP_ROUTING.md)

Set `MCP_TOOL_PROFILE` in the server process environment or the `env` object of the MCP client configuration, then restart the server. The profiles in `gotcontext-server` share one registry.

| Profile | Registered tools | Use when |
| --- | ---: | --- |
| `full` (default) | 130 | You need additional tools such as batch ingestion, handoff bundles or budget reporting. |
| `core_stable` | 7 | You want the document workflow with fewer tool definitions in the client. |

## Core tools

| Tool | Purpose |
| --- | --- |
| `ingest_context` | Store a document under a `file_id`. |
| `read_skeleton` | Read its outline and node identifiers. |
| `search_semantic` | Find relevant nodes using a query. |
| `modulate_region` | Expand selected nodes, including original text at `RAW` fidelity. |
| `get_stats` | Inspect compression statistics. |
| `list_documents` | List stored documents. |
| `delete_document` | Remove a document with explicit confirmation. |

## Check your installation

The MCP client’s `tools/list` response describes its connected server. From a checkout with the Python environment activated, run `python -m scripts.count_mcp_tools` to see the counts. To inspect the individual names, use the following code.

```python
from src.handlers.mcp_core import setup_mcp_tools

for profile in ("full", "core_stable"):
    tools = setup_mcp_tools(profile)
    print(profile, len(tools))
    print(", ".join(tool.name for tool in tools))
```

[The registry](../../src/handlers/mcp_core/registry.py) binds tool schemas to handlers. [Setup](../../src/handlers/mcp_core/setup.py) exposes the selected schemas, [the core list](../../src/handlers/mcp_core/_constants.py) defines profile membership, and [dispatch](../../src/handlers/mcp_core/dispatch.py) routes calls.
