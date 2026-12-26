"""Entry point for token-saver-proxy CLI command."""

from __future__ import annotations

from src import __version__
from src.proxy.schema_compressor import tool_to_dict as _tool_to_dict


def _dict_to_tool(tool_dict: dict, tool_cls):
    """Preserve annotations, output schemas, and protocol extensions."""
    return tool_cls(**tool_dict)


async def _dispatch_tool_call(
    proxy,
    session,
    name: str,
    arguments: dict,
    *,
    tracker=None,
    verbose: bool = False,
):
    """Dispatch a proxied tool call and preserve MCP ``CallToolResult`` semantics."""
    import json
    import sys

    from mcp.types import CallToolResult, TextContent

    via_internal_router = False
    meta_result = proxy.handle_meta_tool_call(name, arguments)
    if meta_result:
        parsed = json.loads(meta_result)
        if parsed.get("_invoke_upstream"):
            name = parsed.get("tool_name", "")
            arguments = parsed.get("arguments") or {}
            via_internal_router = True
        else:
            return CallToolResult(
                content=[TextContent(type="text", text=meta_result)],
                isError=parsed.get("status") == "error",
            )

    gate = proxy.validate_call(name, arguments, via_internal_router=via_internal_router)
    if not gate["allowed"]:
        return CallToolResult(
            content=[TextContent(type="text", text=json.dumps({"status": "error", **gate}))],
            isError=True,
        )

    result = await session.call_tool(name, arguments)
    if not isinstance(result, CallToolResult):
        result = CallToolResult.model_validate(result, from_attributes=True)
    payload, stats = proxy.process_mcp_result(name, result.model_dump(by_alias=True))
    if tracker is not None and stats.tokens_saved_estimate:
        tracker.record(
            tool_name=name,
            original_tokens=stats.original_tokens_estimate,
            compressed_tokens=stats.compressed_tokens_estimate,
        )
    if verbose:
        stages = ",".join(stats.pipeline_stages)
        print(
            f"[proxy] {name}: {stats.tokens_saved_estimate} tokens saved "
            f"({stats.savings_pct:.0f}%) [{stages or 'passthrough'}]",
            file=sys.stderr,
        )
    return CallToolResult.model_validate(payload)


def main() -> int:
    """Run the Token Saver MCP Proxy."""
    # Import here to avoid loading proxy dependencies at package import time
    import argparse
    import sys

    from src.proxy.proxy_server import ProxyConfig, ProxyServer
    from src.proxy.schema_levels import parse_schema_level

    parser = argparse.ArgumentParser(
        description="Token Saver MCP Proxy: compress any MCP server's responses",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("command", help="Upstream MCP server command")
    parser.add_argument("args", nargs="*", help="Upstream server arguments")
    parser.add_argument(
        "--upstream-cwd",
        default=None,
        help="Working directory for the upstream MCP server subprocess",
    )
    parser.add_argument(
        "--provider", default="unknown", help="AI provider hint (anthropic, google, openai)"
    )
    parser.add_argument(
        "--schema-compression", action="store_true", help="Replace N tools with 3 meta-tools"
    )
    parser.add_argument(
        "--schema-level",
        default=None,
        help=(
            "Schema compression level: L0_LOSSLESS, L1_SUMMARY, L2_LAZY, "
            "L3_ADAPTIVE_PINNED, or DUAL_PATH_ROUTER"
        ),
    )
    parser.add_argument(
        "--max-schema-tokens",
        type=int,
        default=4000,
        help="Maximum token budget for pinned/filtered tool schemas (default: 4000)",
    )
    parser.add_argument(
        "--pin-tools",
        default="",
        help="Comma-separated tool names to pin in full schema (in addition to core tools)",
    )
    parser.add_argument(
        "--blacklist",
        default="",
        help="Comma-separated tool names to exclude from routing/discovery",
    )
    parser.add_argument(
        "--whitelist",
        default="",
        help="Comma-separated tool names to allow (when set, non-core tools outside list are excluded)",
    )
    parser.add_argument(
        "--refiner-ratio", type=float, default=0.7, help="Token refiner keep ratio (0.0-1.0)"
    )
    parser.add_argument(
        "--no-meta-tokens", action="store_true", help="Disable lossless meta-token compression"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print config and exit")
    parser.add_argument(
        "--verbose", action="store_true", help="Log per-call compression stats to stderr"
    )

    args = parser.parse_args()

    schema_level = parse_schema_level(args.schema_level) if args.schema_level else None
    pin_tools = [t.strip() for t in args.pin_tools.split(",") if t.strip()]
    blacklist = [t.strip() for t in args.blacklist.split(",") if t.strip()]
    whitelist = [t.strip() for t in args.whitelist.split(",") if t.strip()]

    config = ProxyConfig(
        upstream_command=args.command,
        upstream_args=args.args or [],
        upstream_cwd=args.upstream_cwd,
        provider=args.provider,
        enable_schema_compression=args.schema_compression,
        schema_level=schema_level,
        max_schema_tokens=args.max_schema_tokens,
        pin_tools=pin_tools,
        blacklist=blacklist,
        whitelist=whitelist,
        refiner_ratio=args.refiner_ratio,
        enable_meta_tokens=not args.no_meta_tokens,
    )

    if args.dry_run:
        effective = config.effective_schema_level()
        print("Token Saver MCP Proxy (dry-run)")
        print(f"  Upstream: {config.upstream_command} {' '.join(config.upstream_args)}")
        print(f"  Upstream cwd: {config.upstream_cwd or 'inherit'}")
        print(f"  Provider: {config.provider}")
        print(f"  Schema compression: {config.enable_schema_compression}")
        print(f"  Schema level: {effective.value if effective else 'none'}")
        print(f"  Max schema tokens: {config.max_schema_tokens}")
        print(f"  Pinned tools: {','.join(config.pin_tools) or 'core-only'}")
        print(f"  Blacklist: {','.join(config.blacklist) or 'none'}")
        print(f"  Whitelist: {','.join(config.whitelist) or 'all'}")
        print(f"  Refiner ratio: {config.refiner_ratio}")
        print(f"  Meta-tokens: {config.enable_meta_tokens}")
        return 0

    proxy = ProxyServer(config)
    print(f"Token Saver MCP Proxy ready. Upstream: {config.upstream_command}", file=sys.stderr)

    try:
        import asyncio

        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
        from mcp.types import Tool

        from src.proxy.upstream_client import iter_upstream_tools
        from src.savings_tracker import SavingsTracker

        tracker = SavingsTracker(session_id="proxy", model=args.provider or "default")
        verbose = args.verbose

        async def run_proxy():
            server_params = StdioServerParameters(
                command=config.upstream_command,
                args=config.upstream_args,
                env=config.upstream_env,
                cwd=config.upstream_cwd,
            )
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    upstream_tools = [_tool_to_dict(t) async for t in iter_upstream_tools(session)]
                    proxy.setup_schema_compression(upstream_tools)
                    mcp_server = Server("token-saver-proxy", version=__version__)

                    @mcp_server.list_tools()
                    async def handle_list_tools():
                        processed = proxy.get_tools(upstream_tools)
                        return [_dict_to_tool(t, Tool) for t in processed]

                    @mcp_server.call_tool()
                    async def handle_call_tool(name: str, arguments: dict | None):
                        return await _dispatch_tool_call(
                            proxy,
                            session,
                            name,
                            arguments or {},
                            tracker=tracker,
                            verbose=verbose,
                        )

                    async with stdio_server() as (srv_read, srv_write):
                        await mcp_server.run(
                            srv_read, srv_write, mcp_server.create_initialization_options()
                        )

        asyncio.run(run_proxy())
    except ImportError as e:
        print(f"MCP client not available: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Proxy error: {e}", file=sys.stderr)
        return 1
    finally:
        if "tracker" in dir() and "proxy" in dir() and proxy.metrics.total_calls > 0:
            report = tracker.get_report()
            m = proxy.metrics
            print(
                f"\n--- Proxy Session Summary ---\n"
                f"  Calls:         {m.total_calls}\n"
                f"  Tokens saved:  {m.total_tokens_saved:,}\n"
                f"  Compression:   {m.savings_pct:.0f}% average\n"
                f"  Cost saved:    ${report.total_dollars_saved:.4f}",
                file=sys.stderr,
            )
            if m.by_tool:
                print("  By tool:", file=sys.stderr)
                for tool, info in sorted(
                    m.by_tool.items(), key=lambda x: x[1]["tokens_saved"], reverse=True
                ):
                    print(
                        f"    {tool}: {info['calls']} calls, "
                        f"{info['tokens_saved']:,} tokens saved",
                        file=sys.stderr,
                    )
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
