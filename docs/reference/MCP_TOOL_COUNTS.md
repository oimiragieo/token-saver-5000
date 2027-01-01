# MCP tool profiles

A profile selects the tools that the server offers to a client. Each tool definition uses part of the context window of the model, so a smaller profile leaves more room for content.

Set `MCP_TOOL_PROFILE` in the environment of the server or in the `env` object of the client configuration, and restart the server.

| Profile | Registered tools | Use |
| --- | ---: | --- |
| `full` (default) | 130 | All functions, for example batch ingestion, dialogue memory, handoff bundles and budget reports |
| `core_stable` | 7 | The document workflow with few tool definitions |

## Core tools

| Tool | Purpose |
| --- | --- |
| `ingest_context` | Stores a document under a `file_id` |
| `read_skeleton` | Returns the outline and the node identifiers |
| `search_semantic` | Finds nodes that match a query |
| `modulate_region` | Returns selected nodes, with the original text at `RAW` fidelity |
| `get_stats` | Returns compression statistics |
| `list_documents` | Lists the stored documents |
| `delete_document` | Deletes a document after an explicit confirmation |

## Check your installation

The server returns the tools of the active profile in response to `tools/list`. In a source checkout with an activated Python environment, this command prints the count for each profile:

```bash
python -m scripts.count_mcp_tools
```

To print the names, run this code:

```python
from src.handlers.mcp_core import setup_mcp_tools

for profile in ("full", "core_stable"):
    tools = setup_mcp_tools(profile)
    print(profile, len(tools))
    print(", ".join(tool.name for tool in tools))
```

## Related pages

- [Tools reference](../guides/MCP_TOOLS_GUIDE.md)
- [Request routing](MCP_ROUTING.md), for contributors who add a tool
