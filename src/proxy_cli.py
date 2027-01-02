"""Command ``token-saver-proxy``, which runs the MCP proxy."""

from __future__ import annotations

from src import __version__
from src.proxy.schema_compressor import tool_to_dict as _tool_to_dict


def _dict_to_tool(tool_dict: dict, tool_cls):
    """Create a tool object that keeps all fields of the dictionary."""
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
    """Check a tool call, send it to the upstream server and compress the result.

    A refused call returns a result with ``isError`` and is not sent.
    """
    import json
    import sys

    from anyio import BrokenResourceError, ClosedResourceError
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

    try:
        result = await session.call_tool(name, arguments)
    except (BrokenResourceError, ClosedResourceError):
        message = (
            "The upstream server has stopped, so its tools are not available. "
            "Reconnect the proxy in the MCP client to start the server again."
        )
        return CallToolResult(content=[TextContent(type="text", text=message)], isError=True)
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


def _build_parser():
    import argparse

    def ratio(value: str) -> float:
        number = float(value)
        if not 0.0 < number <= 1.0:
            raise argparse.ArgumentTypeError("must be above 0 and at most 1")
        return number

    def seconds(value: str) -> float:
        number = float(value)
        if number < 0:
            raise argparse.ArgumentTypeError("must not be negative")
        return number

    parser = argparse.ArgumentParser(
        description="Token Saver MCP Proxy: shorten the tool results of any MCP server",
        usage="%(prog)s [options] [--] command [arguments ...]",
        epilog=(
            "Arguments after the upstream command are passed on to it, except the options above "
            "other than --env and --timeout. Put -- before the command to pass on everything. "
            "A later -- is passed on, together with everything after it."
        ),
    )
    parser.add_argument("command", help="Command that starts the upstream MCP server")
    parser.add_argument("args", nargs=argparse.REMAINDER, help="Arguments of the upstream command")
    parser.add_argument(
        "--upstream-cwd",
        default=None,
        help="Working directory of the upstream server (default: directory of the proxy)",
    )
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="NAME[=VALUE]",
        help=(
            "Environment variable for the upstream server. NAME alone copies the value from the "
            "proxy's environment, which keeps secrets out of the process list. Repeatable"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=seconds,
        default=300.0,
        help="Seconds to wait for an upstream response (default: 300, 0 waits without a limit)",
    )
    parser.add_argument(
        "--provider",
        default="unknown",
        help="Label for the savings summary. It does not change the results (default: unknown)",
    )
    parser.add_argument(
        "--schema-compression",
        action="store_true",
        help="Replace the tool list with three tools. The same as --schema-level L2_LAZY",
    )
    parser.add_argument(
        "--schema-level",
        default=None,
        help=(
            "Form of the tool list: L0_LOSSLESS, L1_SUMMARY, L2_LAZY, "
            "L3_ADAPTIVE_PINNED or DUAL_PATH_ROUTER. Without it, all schemas stay complete"
        ),
    )
    parser.add_argument(
        "--max-schema-tokens",
        type=int,
        default=4000,
        help=(
            "Token budget for the tool schemas of L3_ADAPTIVE_PINNED. Pinned tools are always "
            "included (default: 4000)"
        ),
    )
    parser.add_argument(
        "--pin-tools",
        default="",
        help="Comma-separated tools whose complete schema stays in the list, as for the core tools",
    )
    parser.add_argument(
        "--blocklist",
        "--blacklist",  # former name, still accepted
        default="",
        help="Comma-separated tools to refuse. Takes precedence over all other options",
    )
    parser.add_argument(
        "--allowlist",
        "--whitelist",  # former name, still accepted
        default="",
        help="Comma-separated tools to allow. Every other tool is refused",
    )
    parser.add_argument(
        "--refiner-ratio",
        type=ratio,
        default=1.0,
        help=(
            "Share of words to keep in prose. Values below 1 remove filler words, "
            "which can change the meaning (default: 1.0)"
        ),
    )
    parser.add_argument(
        "--no-meta-tokens", action="store_true", help="Disable the reversible phrase dictionary"
    )
    parser.add_argument("--dry-run", action="store_true", help="Print the configuration and exit")
    parser.add_argument(
        "--verbose", action="store_true", help="Write the savings of each call to standard error"
    )
    return parser


def _upstream_environment(parser, entries: list[str]) -> dict[str, str] | None:
    import os

    environment: dict[str, str] = {}
    for entry in entries:
        name, assigned, value = entry.partition("=")
        if not name:
            parser.error(f"--env needs a variable name, got {entry!r}")
        if not assigned:
            if name not in os.environ:
                parser.error(
                    f"--env {name}: the variable is not set in the environment of the proxy"
                )
            value = os.environ[name]
        environment[name] = value
    return environment or None


# These options of the proxy are also accepted after the upstream command.
_TRAILING_OPTIONS = frozenset(
    "--upstream-cwd --provider --schema-compression --schema-level --max-schema-tokens "
    "--pin-tools --blocklist --allowlist --refiner-ratio --no-meta-tokens --dry-run "
    "--verbose".split()
) | {"--blacklist", "--whitelist"}


def _split_trailing_options(parser, arguments: list[str]) -> tuple[list[str], list[str]]:
    """Separate proxy options that follow the upstream command from upstream arguments."""
    own: list[str] = []
    upstream: list[str] = []
    remaining = iter(arguments)
    for argument in remaining:
        name, assigned, _ = argument.partition("=")
        if name not in _TRAILING_OPTIONS:
            upstream.append(argument)
            continue
        own.append(argument)
        takes_value = parser._option_string_actions[name].nargs is None
        if takes_value and not assigned:
            own.extend(value for value in [next(remaining, None)] if value is not None)
    return own, upstream


def parse_command_line(arguments: list[str]):
    """Return the proxy configuration and the parsed options."""
    from src.proxy.proxy_server import ProxyConfig
    from src.proxy.schema_levels import parse_schema_level

    parser = _build_parser()
    split = arguments.index("--") if "--" in arguments else len(arguments)
    before, separator, after = arguments[:split], arguments[split:][:1], arguments[split + 1 :]
    args = parser.parse_args(before + after[:1])
    if after and not args.args:
        args.args = after[1:]  # The separator is in front of the command.
    else:
        following = args.args[: len(args.args) - len(after[:1])]
        trailing, upstream = _split_trailing_options(parser, following)
        if trailing:
            own = before[: len(before) - len(following) - 1]
            args = parser.parse_args(own + trailing + [args.command])
        # A separator behind arguments of the upstream command belongs to that command.
        args.args = upstream + (separator if upstream else []) + after

    def names(value: str) -> list[str]:
        return [name.strip() for name in value.split(",") if name.strip()]

    schema_level = None
    try:
        if args.schema_level:
            schema_level = parse_schema_level(args.schema_level)
    except ValueError as error:
        parser.error(str(error))

    config = ProxyConfig(
        upstream_command=args.command,
        upstream_args=args.args,
        upstream_env=_upstream_environment(parser, args.env),
        upstream_cwd=args.upstream_cwd,
        provider=args.provider,
        enable_schema_compression=args.schema_compression,
        schema_level=schema_level,
        max_schema_tokens=args.max_schema_tokens,
        pin_tools=names(args.pin_tools),
        blocklist=names(args.blocklist),
        allowlist=names(args.allowlist),
        refiner_ratio=args.refiner_ratio,
        enable_meta_tokens=not args.no_meta_tokens,
        # Word removal must not drop paths, error codes and symbols.
        preserve_identifiers=args.refiner_ratio < 1.0,
    )
    return config, args


def main() -> int:
    """Run the proxy and return its exit code."""
    import sys

    from src.cli_benchmark.pricing import get_model_rates
    from src.proxy.proxy_server import ProxyServer
    from src.savings_tracker import SavingsTracker

    config, args = parse_command_line(sys.argv[1:])

    if args.dry_run:
        effective = config.effective_schema_level()
        print("Token Saver MCP Proxy (dry-run)")
        print(f"  Upstream: {config.upstream_command} {' '.join(config.upstream_args)}")
        print(f"  Upstream cwd: {config.upstream_cwd or 'inherit'}")
        print(f"  Upstream environment: {', '.join(config.upstream_env or {}) or 'default'}")
        print(f"  Timeout: {args.timeout:g} seconds")
        print(f"  Provider: {config.provider}")
        print(f"  Schema compression: {config.enable_schema_compression}")
        print(f"  Schema level: {effective.value if effective else 'none'}")
        print(f"  Max schema tokens: {config.max_schema_tokens}")
        print(f"  Pinned tools: {','.join(config.pin_tools) or 'core-only'}")
        print(f"  Blocklist: {','.join(config.blocklist) or 'none'}")
        print(f"  Allowlist: {','.join(config.allowlist) or 'all'}")
        print(f"  Refiner ratio: {config.refiner_ratio}")
        print(f"  Meta-tokens: {config.enable_meta_tokens}")
        return 0

    proxy = ProxyServer(config)
    tracker = SavingsTracker(session_id="proxy", model=args.provider or "default")
    print(f"Token Saver MCP Proxy ready. Upstream: {config.upstream_command}", file=sys.stderr)

    try:
        import asyncio
        from datetime import timedelta

        from mcp import ClientSession
        from mcp.client.stdio import StdioServerParameters, stdio_client
        from mcp.server import Server
        from mcp.server.stdio import stdio_server
        from mcp.types import Tool

        from src.proxy.upstream_client import iter_upstream_tools

        verbose = args.verbose
        timeout = timedelta(seconds=args.timeout) if args.timeout else None

        async def run_proxy():
            server_params = StdioServerParameters(
                command=config.upstream_command,
                args=config.upstream_args,
                env=config.upstream_env,
                cwd=config.upstream_cwd,
            )
            async with stdio_client(server_params) as (read, write):
                async with ClientSession(read, write, read_timeout_seconds=timeout) as session:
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
        print(f"The MCP package could not be imported: {e}", file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Proxy error: {e}", file=sys.stderr)
        return 1
    finally:
        if proxy.metrics.total_calls > 0:
            m = proxy.metrics
            # The report of the tracker also contains the earlier sessions of the journal.
            cost = m.total_tokens_saved * get_model_rates(args.provider)["input"] / 1_000_000
            print(
                f"\nSummary of the proxy session\n"
                f"  Calls:         {m.total_calls}\n"
                f"  Tokens saved:  {m.total_tokens_saved:,}\n"
                f"  Compression:   {m.savings_pct:.0f}% average\n"
                f"  Cost saved:    ${cost:.4f}",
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
