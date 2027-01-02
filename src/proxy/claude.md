# Folder guide: `src/proxy/`

Modules and top-level symbols. Repository guide: [`CLAUDE.md`](../../CLAUDE.md).

## Contents

### Python modules

#### `__init__.py`

Proxy that compresses the tool list and the tool results of another MCP server.

_No top-level classes or functions._

#### `cache_router.py`

Access to all tools of a server through a tool list that stays the same during a session.

| Kind | Name |
|------|------|
| `def` | `_tokenize` |
| `def` | `_tool_document_tokens` |
| `class` | `CacheRouter` |

#### `proxy_server.py`

Proxy for another MCP server that compresses its tool results.

| Kind | Name |
|------|------|
| `class` | `ProxyConfig` |
| `class` | `ProxySessionMetrics` |
| `class` | `ProxyServer` |

#### `response_interceptor.py`

Shortens the results of MCP tools.

| Kind | Name |
|------|------|
| `def` | `_compact_json` |
| `def` | `_refine_prose` |
| `class` | `InterceptionStats` |
| `class` | `ResponseInterceptor` |

#### `schema_compressor.py`

Shorten the tool schemas of upstream MCP servers and validate tool arguments.

| Kind | Name |
|------|------|
| `def` | `_normalize_ws` |
| `def` | `_is_redundant_title` |
| `def` | `_clean_schema_node` |
| `def` | `tool_to_dict` |
| `def` | `compact_schema_l0` |
| `def` | `summarize_description_l1` |
| `def` | `compact_schema_l1` |
| `def` | `_estimate_tool_tokens` |
| `def` | `_matches_json_type` |
| `def` | `_enum_contains` |
| `class` | `_ValidationState` |
| `def` | `_validate_node` |
| `def` | `_check_length` |
| `def` | `_check_number` |
| `def` | `_validate_array` |
| `def` | `_validate_object` |
| `def` | `validate_tool_arguments` |
| `class` | `ToolEntry` |
| `class` | `ToolIndex` |
| `class` | `SchemaCompressor` |

#### `schema_levels.py`

Schema compression levels and the tool rules of the MCP proxy.

| Kind | Name |
|------|------|
| `class` | `SchemaCompressionLevel` |
| `def` | `parse_schema_level` |
| `def` | `normalize_tool_name` |
| `class` | `RouterPolicy` |

#### `upstream_client.py`

Client for an MCP server that runs as a child process.

| Kind | Name |
|------|------|
| `async def` | `iter_upstream_tools` |
| `class` | `UpstreamClient` |

---

Methods and nested functions are not listed. Regenerate: `python scripts/generate_claude_folder_guides.py`.
