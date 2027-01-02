"""MCP over HTTP: access with a token, local files, and concurrent requests."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import socket

import httpx
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.server import Server
from mcp.types import TextContent, Tool

from src.mcp_http import McpHttpSettings, serve_mcp_http

TOKEN = "t" * 40
REFUSALS = ("does not read local files", "not inside an allowed directory")
PATH_ARGUMENTS = {
    "directory",
    "file_path",
    "image_paths",
    "image_query_path",
    "output_dir",
    "output_path",
    "source_path",
}
CALL = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "tools/call",
    "params": {"name": "echo", "arguments": {"text": "hello"}},
}
HEADERS = {"Accept": "application/json, text/event-stream", "Content-Type": "application/json"}
AUTHORIZED = {**HEADERS, "Authorization": f"Bearer {TOKEN}"}


@pytest.fixture
def http_env(monkeypatch):
    for name in ("MCP_HTTP_HOST", "MCP_HTTP_PORT", "MCP_HTTP_FILES_DIR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("MCP_TRANSPORT", "http")
    monkeypatch.setenv("MCP_HTTP_TOKEN", TOKEN)
    return monkeypatch


@contextlib.asynccontextmanager
async def running_endpoint():
    """Serve an MCP server with one tool and yield its URL and the calls that it received."""
    calls: list[str] = []
    server = Server("test")

    @server.list_tools()
    async def list_tools():
        return [Tool(name="echo", inputSchema={"type": "object"})]

    @server.call_tool()
    async def call_tool(name, arguments):
        calls.append(arguments["text"])
        return [TextContent(type="text", text=arguments["text"])]

    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    settings = McpHttpSettings(token=TOKEN, host="127.0.0.1", port=port, files_dir=None)
    task = asyncio.create_task(serve_mcp_http(server, settings))
    try:
        for _ in range(100):
            with contextlib.suppress(OSError):
                _, writer = await asyncio.open_connection("127.0.0.1", port)
                writer.close()
                break
            await asyncio.sleep(0.05)
        yield f"http://127.0.0.1:{port}/mcp", calls
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


@pytest.mark.asyncio
async def test_a_standard_client_with_the_token_can_call_tools():
    async with running_endpoint() as (url, calls):
        async with (
            httpx.AsyncClient(headers={"Authorization": f"Bearer {TOKEN}"}) as http,
            streamable_http_client(url, http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            assert [tool.name for tool in (await session.list_tools()).tools] == ["echo"]
            result = await session.call_tool("echo", {"text": "hello"})

    assert result.content[0].text == "hello"
    assert calls == ["hello"]


@pytest.mark.asyncio
async def test_requests_are_logged_by_the_handlers_of_the_process(caplog, capsys):
    """The handlers of uvicorn would write plain text to standard output."""
    async with running_endpoint() as (url, _), httpx.AsyncClient() as http:
        await http.post(url, json=CALL, headers=AUTHORIZED)

    assert any('"POST /mcp HTTP/1.1" 200' in record.getMessage() for record in caplog.records)
    assert capsys.readouterr().out == ""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "authorization",
    [None, "", "Bearer", "Bearer wrong", f"Bearer {TOKEN}x", f"Basic {TOKEN}", TOKEN],
)
async def test_requests_without_the_token_are_refused(authorization):
    headers = dict(HEADERS)
    if authorization is not None:
        headers["Authorization"] = authorization
    async with running_endpoint() as (url, calls), httpx.AsyncClient() as http:
        response = await http.post(url, json=CALL, headers=headers)

    assert response.status_code == 401
    assert response.headers["WWW-Authenticate"].startswith("Bearer")
    assert TOKEN not in response.text
    assert not calls


@pytest.mark.asyncio
async def test_a_call_needs_no_earlier_session():
    """Each request stands alone, so clients can continue after a restart of the server."""
    async with running_endpoint() as (url, calls), httpx.AsyncClient() as http:
        response = await http.post(url, json=CALL, headers=AUTHORIZED)

    assert response.status_code == 200
    assert calls == ["hello"]


@pytest.mark.asyncio
async def test_browser_oversized_and_misdirected_requests_are_refused():
    async with running_endpoint() as (url, calls), httpx.AsyncClient(headers=AUTHORIZED) as http:
        browser = await http.post(url, json=CALL, headers={"Origin": "https://evil.example"})
        oversized = await http.post(url, content=b" " * (5 * 1024 * 1024))
        stream = await http.get(url)
        elsewhere = await http.post(url.replace("/mcp", "/other"), json=CALL)

    assert browser.status_code == 403
    assert oversized.status_code == 413
    assert stream.status_code == 405, "nothing is ever pushed, so do not hold a stream open"
    assert elsewhere.status_code == 404
    assert not calls


def test_stdio_stays_the_default(monkeypatch):
    monkeypatch.delenv("MCP_TRANSPORT", raising=False)
    assert McpHttpSettings.from_env() is None
    monkeypatch.setenv("MCP_TRANSPORT", "stdio")
    assert McpHttpSettings.from_env() is None


def test_http_defaults_are_local_and_the_token_stays_out_of_logs(http_env):
    http_env.setenv("MCP_HTTP_TOKEN", f"{TOKEN}\n")  # Secrets made from files end in a newline.
    settings = McpHttpSettings.from_env()

    assert settings == McpHttpSettings(token=TOKEN, host="127.0.0.1", port=8000, files_dir=None)
    assert TOKEN not in repr(settings)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("MCP_TRANSPORT", "htpp"),
        ("MCP_HTTP_TOKEN", ""),
        ("MCP_HTTP_TOKEN", "short"),
        ("MCP_HTTP_FILES_DIR", "/no/such/directory"),
    ],
)
def test_unsafe_or_mistyped_settings_stop_the_server(http_env, name, value):
    http_env.setenv(name, value)
    with pytest.raises(ValueError, match=name) as error:
        McpHttpSettings.from_env()
    assert "short" not in str(error.value)


def test_remote_callers_reach_no_local_files_by_default(http_env, tmp_path):
    from src.server import SemanticModulatorServer

    workdir = tmp_path / "app"
    shared = tmp_path / "shared"
    for directory in (workdir, shared):
        directory.mkdir()
        (directory / "notes.txt").write_text("private")
    http_env.chdir(workdir)

    validator = SemanticModulatorServer()._build_context()["path_validator"]
    for path in (workdir / "notes.txt", shared / "notes.txt", "~", "/"):
        with pytest.raises(ValueError, match="does not read local files"):
            validator.validate(str(path))

    http_env.setenv("MCP_HTTP_FILES_DIR", str(shared))
    validator = SemanticModulatorServer()._build_context()["path_validator"]
    assert validator.validate(str(shared / "notes.txt"))
    with pytest.raises(ValueError, match="Access denied"):
        validator.validate(str(workdir / "notes.txt"))


@pytest.mark.asyncio
async def test_every_tool_that_takes_a_path_refuses_it(http_env, tmp_path):
    from src.handlers.mcp_core import route_tool_call, setup_mcp_tools
    from src.server import SemanticModulatorServer

    http_env.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path / "data"))
    http_env.chdir(tmp_path)
    (tmp_path / "notes.py").write_text("def first(value):\n    return value\n" * 40)
    context = SemanticModulatorServer()._build_context()
    others = {
        "text": "Harbour cranes load grain onto ships. " * 5,
        "query": "cranes",
        "query_type": "image",
        "name": "sample",
        "description": "sample",
        "file_id": "sample",
        "doc_id": "sample",
        "write_files": True,
    }
    accepted = {}
    for tool in setup_mcp_tools():
        properties = tool.inputSchema.get("properties", {})
        paths = {}
        for name in PATH_ARGUMENTS & set(properties):
            path = str(tmp_path if name in ("directory", "output_dir") else tmp_path / "notes.py")
            paths[name] = [path] if properties[name]["type"] == "array" else path
        if not paths:
            continue
        arguments = {name: value for name, value in others.items() if name in properties} | paths
        try:
            answer = str(await route_tool_call(tool.name, arguments, context))
        except ValueError as error:  # The server returns this error to the caller.
            answer = str(error)
        if not any(reason in answer for reason in REFUSALS):
            accepted[tool.name] = answer[:300]

    # The first tool uses the path only as a name. The others write below the data directory.
    assert set(accepted) == {
        "generate_structural_summary",
        "export_graph_graphml",
        "visualize_graph_html",
    }, accepted


@pytest.mark.asyncio
async def test_the_server_keeps_answering_while_a_document_is_ingested(monkeypatch):
    """Chunking runs the model in a thread, so the event loop keeps serving other clients."""
    from src.semantic_compressor import SemanticCompressor

    compressor = SemanticCompressor()
    encode = compressor.model.encode
    loop = asyncio.get_running_loop()
    answered = []

    def encode_when_the_loop_answers(texts, **kwargs):
        """Ask the event loop for an answer, which it cannot give if it runs this function itself.

        The test does not measure time, because Python can pause a large test process for longer.
        """
        try:
            asyncio.run_coroutine_threadsafe(asyncio.sleep(0), loop).result(timeout=10)
            answered.append(True)
        except concurrent.futures.TimeoutError:  # Not the built-in class in Python 3.10
            answered.append(False)
        return encode(texts, **kwargs)

    model = type("Model", (), {"encode": staticmethod(encode_when_the_loop_answers)})
    monkeypatch.setattr(compressor, "model", model)
    text = "\n\n".join(f"Paragraph {n} describes harbour number {n}. " * 20 for n in range(12))

    await compressor.ingest_file_async(text, "doc")
    calls = len(answered)
    await compressor.diff_reingest_async("doc", text + "\n\nOne more paragraph about orbits.")

    assert 0 < calls < len(answered)
    assert all(answered), "the model ran in the thread of the event loop"
