# MCP Proxy

Transparent MCP proxy that compresses upstream tool results before they reach the client.

| Field | Value |
|-------|-------|
| **Package** | [`gotcontext-server`](../../pyproject.toml) |
| **Version** | 0.11.0 |

## Layout

| Module | Role |
|--------|------|
| `src/proxy/proxy_server.py` | `ProxyServer`, `ProxyConfig`, session metrics |
| `src/proxy/upstream_client.py` | Subprocess upstream MCP client |
| `src/proxy/schema_compressor.py` | Optional meta-tool schema compression |
| `src/proxy/response_interceptor.py` | Tool-result refiner / meta-token stage |
| [src/proxy_cli.py](../../src/proxy_cli.py) | `gotcontext-proxy` and `token-saver-proxy` entry points |

## ProxyConfig

| Field | Default | Meaning |
|-------|---------|---------|
| `upstream_command` | — | Executable for upstream MCP server |
| `upstream_args` | `[]` | Arguments for upstream |
| `enable_schema_compression` | `False` | Expose 3 meta-tools instead of full upstream list |
| `refiner_ratio` | `0.7` | Fraction of tokens to keep per tool result |
| `enable_meta_tokens` | `True` | Run meta-token compression stage |
| `preserve_identifiers` | `False` | Keep paths, symbols, URLs in compressed results (default OFF) |
| `provider` | `unknown` | Provider hint for future optimisations |

## Flow

```
MCP client → ProxyServer (stdio) → upstream MCP subprocess
                ↓
         ResponseInterceptor compresses tool results
                ↓
         (optional) SchemaCompressor shrinks tools/list
```

`ProxyServer` is unit-testable without a live subprocess. The async stdio loop lives in `scripts/token_saver_proxy.py`.

## Metrics

`ProxySessionMetrics` tracks per-session:

- `total_calls`, `total_original_chars`, `total_compressed_chars`
- `total_tokens_saved`, `by_tool` breakdown
- `savings_pct` property

## Usage

After [installation](../getting-started/GETTING_STARTED.md), check which command the proxy would start. The dry run prints the configuration and exits.

```bash
gotcontext-proxy --dry-run gotcontext-mcp
```

To run the proxy over stdio, configure the client to launch `gotcontext-proxy` with `["gotcontext-mcp"]` as its argument list. Use `gotcontext-proxy --help` for optional flags.

## Related

- [CLI output optimizer](../../src/cli_output_optimizer.py) — command-output filtering (separate from proxy)
- [Filter Rules DSL](../guides/FILTER_RULES_DSL.md)
