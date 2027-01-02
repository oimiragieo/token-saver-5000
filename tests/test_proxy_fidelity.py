"""The proxy returns tool results unchanged in meaning and starts any upstream command."""

import asyncio
import json
import random
import sys

import pytest

from src import proxy_cli
from src.meta_tokens import MetaTokenCompressor
from src.proxy.proxy_server import ProxyConfig, ProxyServer
from src.proxy.response_interceptor import ResponseInterceptor

POLICY = (
    "The operator may rotate the key sooner. It is not allowed that a contractor can read it.\n\n"
    "* The first rule could apply to those who were hired this year.\n"
) * 3
CODE = "".join(
    f"def handler_{i}(request):\n    if request.user is None:\n        return None\n"
    f"    value = a_very_long_function_name(request, {i})\n    return value\n\n\n"
    for i in range(12)
)
RECORDS = [{"id": i, "note": "this  is a    spaced value", "ok": True} for i in range(40)]


def _expand(text):
    return MetaTokenCompressor().decompress(text)


@pytest.mark.parametrize("text", [POLICY, CODE])
def test_default_proxy_result_can_be_restored_exactly(text):
    proxy = ProxyServer(ProxyConfig(upstream_command="x"))
    result, _ = proxy.process_tool_result("query", text)
    assert _expand(result) == text
    assert len(result) < len(text)


def test_json_stays_json_with_every_setting():
    text = json.dumps(RECORDS, indent=2)
    for ratio in (1.0, 0.5):
        result, _ = ResponseInterceptor(refiner_ratio=ratio).intercept_text(text)
        assert json.loads(result) == RECORDS
        assert len(result) < len(text)
    lines = "\n".join(json.dumps(record) for record in RECORDS)
    assert ResponseInterceptor().intercept_text(lines)[0] == lines


def test_word_removal_keeps_code_and_layout():
    result, stats = ResponseInterceptor(refiner_ratio=0.5, enable_meta_tokens=False).intercept_text(
        f"{POLICY}\n```python\n{CODE}```\n\n    indented is the block\n"
    )
    assert "token_refiner" in stats.pipeline_stages
    assert CODE in result and "    indented is the block\n" in result
    assert result.count("\n") == (
        f"{POLICY}\n```python\n{CODE}```\n\n    indented is the block\n"
    ).count("\n")


def test_repeated_phrases_round_trip_for_random_layouts():
    rng = random.Random(3)
    words = ["alpha", "beta", "gamma", "§1", "§", "a=b", "|", "---", "", "\t", "x"]
    compressor = MetaTokenCompressor()
    shortened = 0
    for case in range(300):
        vocabulary = words if case % 2 else ["alpha", "beta", "gamma", "delta", "=", "|", "---"]
        text = "".join(
            rng.choice(vocabulary) + rng.choice([" ", " ", " ", "  ", "\n", "\n---\n"])
            for _ in range(rng.randint(1, 160))
        )
        result = compressor.compress(text)
        shortened += result.compressed_text != text
        assert compressor.decompress(result.compressed_text) == text
    assert shortened > 50


def test_ordinary_text_with_a_rule_is_not_mistaken_for_a_dictionary():
    text = "name=value | other=thing\n---\nThe name is here."
    assert MetaTokenCompressor().decompress(text) == text


def test_tool_list_without_schema_compression_hides_refused_tools():
    tools = [
        {"name": name, "description": "d", "inputSchema": {"type": "object"}}
        for name in ("bash", "query")
    ]
    proxy = ProxyServer(ProxyConfig(upstream_command="x", blocklist=["bash"]))
    proxy.setup_schema_compression(tools)
    assert [tool["name"] for tool in proxy.get_tools(tools)] == ["query"]


class TestCommandLine:
    @pytest.mark.parametrize(
        "arguments, command, upstream",
        [
            (["npx", "-y", "server", "/data"], "npx", ["-y", "server", "/data"]),
            (["--verbose", "npx", "-y", "server"], "npx", ["-y", "server"]),
            (["--verbose", "--", "npx", "-y", "--blocklist"], "npx", ["-y", "--blocklist"]),
            (["python", "--", "-m", "server", "--", "x"], "python", ["-m", "server", "--", "x"]),
            (["gotcontext-mcp"], "gotcontext-mcp", []),
        ],
    )
    def test_upstream_options_are_passed_on(self, arguments, command, upstream):
        config, _ = proxy_cli.parse_command_line(arguments)
        assert (config.upstream_command, config.upstream_args) == (command, upstream)

    def test_proxy_options_still_work_after_the_command(self):
        config, args = proxy_cli.parse_command_line(
            ["npx", "-y", "server", "--blocklist", "bash", "--allowlist=read", "--verbose", "--env"]
        )
        assert config.upstream_args == ["-y", "server", "--env"]
        assert (config.blocklist, config.allowlist, args.verbose) == (["bash"], ["read"], True)

    @pytest.mark.parametrize(
        "arguments",
        [
            ["--blacklist", "bash", "--whitelist=read", "npx", "server"],
            ["npx", "server", "--blacklist", "bash", "--whitelist=read"],
        ],
    )
    def test_previous_names_of_the_lists_still_refuse_tools(self, arguments):
        """If they were passed to the upstream server, the proxy would allow every tool."""
        config, _ = proxy_cli.parse_command_line(arguments)
        assert config.upstream_args == ["server"]
        assert (config.blocklist, config.allowlist) == (["bash"], ["read"])

    def test_environment_is_forwarded_by_name_and_never_printed(self, monkeypatch, capsys):
        monkeypatch.setenv("SERVICE_TOKEN", "value-to-hide")
        monkeypatch.setattr(
            sys, "argv", ["p", "--env", "SERVICE_TOKEN", "--env", "MODE=a=b", "--dry-run", "x"]
        )
        config, _ = proxy_cli.parse_command_line(sys.argv[1:])
        assert config.upstream_env == {"SERVICE_TOKEN": "value-to-hide", "MODE": "a=b"}
        assert proxy_cli.main() == 0
        printed = capsys.readouterr().out
        assert "SERVICE_TOKEN" in printed and "value-to-hide" not in printed

    def test_missing_environment_variable_is_an_error(self, monkeypatch, capsys):
        monkeypatch.delenv("ABSENT_TOKEN", raising=False)
        with pytest.raises(SystemExit):
            proxy_cli.parse_command_line(["--env", "ABSENT_TOKEN", "x"])
        assert "ABSENT_TOKEN" in capsys.readouterr().err

    @pytest.mark.parametrize("ratio", ["0", "1.1", "-1"])
    def test_ratio_is_checked(self, ratio):
        with pytest.raises(SystemExit):
            proxy_cli.parse_command_line(["--refiner-ratio", ratio, "x"])


SERVER = """
import asyncio, os
from mcp.server.fastmcp import FastMCP
server = FastMCP("upstream")

@server.tool()
def token() -> str:
    return os.environ.get("SERVICE_TOKEN", "missing")

@server.tool()
async def slow() -> str:
    await asyncio.sleep(30)
    return "late"

server.run()
"""


def test_proxy_forwards_environment_and_ends_slow_calls(tmp_path, monkeypatch):
    from mcp import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    script = tmp_path / "upstream.py"
    script.write_text(SERVER, encoding="utf-8")

    async def run():
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "src.proxy_cli", "--env", "SERVICE_TOKEN", "--timeout", "2"]
            + [sys.executable, "-u", str(script)],
            env={"SERVICE_TOKEN": "forwarded", "GOTCONTEXT_DATA_DIR": str(tmp_path)},
        )
        async with stdio_client(parameters) as (read, write):
            async with ClientSession(read, write) as session:
                await session.initialize()
                first = await session.call_tool("token", {})
                slow = await asyncio.wait_for(session.call_tool("slow", {}), 15)
                again = await session.call_tool("token", {})
                return first, slow, again

    first, slow, again = asyncio.run(asyncio.wait_for(run(), 60))
    assert first.content[0].text == again.content[0].text == "forwarded"
    assert slow.isError
