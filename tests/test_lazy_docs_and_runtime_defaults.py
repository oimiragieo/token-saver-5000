"""Download of the documentation, working directories, HTTP defaults and cache cleanup.

- The documentation is loaded on first use, with one request at a time, a cache that expires, a
  delay after errors, a size limit and the GOTCONTEXT_LLMS_TXT file.
- UpstreamClient and `--upstream-cwd` set the working directory of the upstream server.
- The HTTP server listens on 127.0.0.1, /metrics can require a token, and the Dockerfile pins
  its base images.
- LRUEmbeddingCache.__del__ only ignores expected errors.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
import sys
import textwrap
import time
import urllib.error
import urllib.request
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from aiohttp.test_utils import TestClient, TestServer, make_mocked_request

from src import __version__
from src.embedding_cache import LRUEmbeddingCache
from src.handlers import docs_handlers as dh
from src.http_server import create_app, handle_metrics
from src.proxy.upstream_client import UpstreamClient
from src.proxy_cli import main as proxy_cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# 1. Docs handlers: zero-I/O cold import + lazy TTL cache + backoff + bounds
# ---------------------------------------------------------------------------


def test_docs_handlers_cold_import_zero_network_and_fast():
    """Importing src.handlers.docs_handlers performs 0 network calls in < 500 ms."""
    probe = textwrap.dedent("""
        import json, socket, time, urllib.request

        urlopen_calls = 0

        def _poison_urlopen(*args, **kwargs):
            global urlopen_calls
            urlopen_calls += 1
            raise AssertionError("network call during docs_handlers import")

        def _poison_connect(*args, **kwargs):
            raise AssertionError("socket connect during docs_handlers import")

        urllib.request.urlopen = _poison_urlopen
        socket.create_connection = _poison_connect
        socket.socket.connect = _poison_connect

        t0 = time.perf_counter()
        from src.handlers import docs_handlers as dh
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        print(json.dumps({
            "elapsed_ms": round(elapsed_ms, 3),
            "urlopen_calls": urlopen_calls,
            "chunk_count": len(dh._DOC_CHUNKS),
            "cache_expires_at": dh._DOCS_CACHE_EXPIRES_AT,
        }))
        """)
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("GOTCONTEXT_LLMS_TXT", "GOTCONTEXT_LLMS_TXT_URL")
    }
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"

    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert proc.returncode == 0, f"cold-import probe failed: {proc.stderr}"
    payload = json.loads(proc.stdout.strip())
    assert payload["urlopen_calls"] == 0
    assert payload["chunk_count"] == 0
    assert payload["cache_expires_at"] is None
    assert payload["elapsed_ms"] < 500.0, f"Cold import too slow: {payload['elapsed_ms']} ms"


class _FakeUrllibResponse:
    def __init__(self, body: bytes):
        self._body = body
        self.read_sizes: list[int | None] = []

    def read(self, amt: int | None = None) -> bytes:
        self.read_sizes.append(amt)
        if amt is None or amt < 0:
            return self._body
        return self._body[:amt]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


@pytest.mark.asyncio
async def test_docs_handlers_lazy_fetch_single_flight_and_ttl_cache(monkeypatch):
    """Concurrent calls coalesce via asyncio.Lock; cache serves hits until TTL expires."""
    dh._reset_docs_cache()
    monkeypatch.setattr(dh, "_docs_root", lambda: None)
    monkeypatch.setattr(dh, "_SESSION_SEEN_URLS", {})
    monkeypatch.setenv("GOTCONTEXT_LLMS_TXT_URL", "https://example.invalid/llms.txt")

    now = [1000.0]
    monkeypatch.setattr(dh.time, "monotonic", lambda: now[0])

    bodies = [
        b"# Docs\n\n## Alpha Feature\n\nAlpha authentication token guide.\n",
        b"# Docs\n\n## Beta Feature\n\nBeta refreshed documentation guide.\n",
    ]
    calls: list[tuple[str, float]] = []

    def fake_urlopen(req, timeout=None):
        time.sleep(0.05)  # force overlap among concurrent tasks
        idx = len(calls)
        calls.append((req.full_url, timeout))
        return _FakeUrllibResponse(bodies[min(idx, len(bodies) - 1)])

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)

    try:
        # 5 concurrent callers trigger only 1 upstream fetch (single-flight lock).
        responses = await asyncio.gather(
            *[dh.handle_gc_search_docs({}, {"query": "alpha"}) for _ in range(5)]
        )
        assert len(calls) == 1
        assert calls[0][1] == dh._DOCS_FETCH_TIMEOUT_S == 5.0
        for raw in responses:
            data = json.loads(raw)
            assert data["results"] and data["results"][0]["title"] == "Alpha Feature"

        # Subsequent call within TTL (3600s) hits cache with zero extra fetches.
        now[0] += dh._DOCS_CACHE_TTL_S - 10.0
        cached = json.loads(await dh.handle_gc_search_docs({}, {"query": "alpha"}))
        assert len(calls) == 1
        assert cached["results"][0]["title"] == "Alpha Feature"

        # After TTL expires, next call refreshes and serves updated docs.
        now[0] += 20.0
        refreshed = json.loads(await dh.handle_gc_search_docs({}, {"query": "beta"}))
        assert len(calls) == 2
        assert refreshed["results"] and refreshed["results"][0]["title"] == "Beta Feature"
    finally:
        dh._reset_docs_cache()


@pytest.mark.asyncio
async def test_docs_handlers_transient_failure_backoff_and_retry(monkeypatch):
    """Failed fetch backs off for _DOCS_RETRY_BACKOFF_S (60s), then retries and recovers."""
    dh._reset_docs_cache()
    monkeypatch.setattr(dh, "_docs_root", lambda: None)
    monkeypatch.setattr(dh, "_SESSION_SEEN_URLS", {})
    monkeypatch.setenv("GOTCONTEXT_LLMS_TXT_URL", "https://example.invalid/llms.txt")

    now = [200.0]
    monkeypatch.setattr(dh.time, "monotonic", lambda: now[0])

    attempt = [0]

    def flaky_urlopen(req, timeout=None):
        attempt[0] += 1
        if attempt[0] == 1:
            raise urllib.error.URLError("transient outage")
        if attempt[0] == 2:
            return _FakeUrllibResponse(b"# Docs\n\n## Recovery\n\nRecovered docs content.\n")
        raise urllib.error.URLError("refresh outage")

    monkeypatch.setattr(urllib.request, "urlopen", flaky_urlopen)

    try:
        # Initial failure degrades gracefully and starts 60s backoff.
        first = json.loads(await dh.handle_gc_search_docs({}, {"query": "recovery"}))
        assert first["results"] == []
        assert attempt[0] == 1

        # Inside backoff window: no retry storm.
        now[0] += dh._DOCS_RETRY_BACKOFF_S - 5.0
        during_backoff = json.loads(await dh.handle_gc_search_docs({}, {"query": "recovery"}))
        assert during_backoff["results"] == []
        assert attempt[0] == 1

        # Past backoff window: retries, succeeds, and indexes docs.
        now[0] += 10.0
        recovered = json.loads(await dh.handle_gc_search_docs({}, {"query": "recovery"}))
        assert attempt[0] == 2
        assert recovered["results"] and recovered["results"][0]["title"] == "Recovery"

        # If the refresh fails after the TTL, the cached documents are still returned.
        now[0] += dh._DOCS_CACHE_TTL_S + 1.0
        stale_ok = json.loads(await dh.handle_gc_search_docs({}, {"query": "recovery"}))
        assert attempt[0] == 3
        assert stale_ok["results"] and stale_ok["results"][0]["title"] == "Recovery"
    finally:
        dh._reset_docs_cache()


@pytest.mark.asyncio
async def test_docs_handlers_local_fast_path_and_bounded_read(monkeypatch, tmp_path):
    """GOTCONTEXT_LLMS_TXT serves locally with 0 network calls; remote reads cap at 2 MiB."""
    dh._reset_docs_cache()
    monkeypatch.setattr(dh, "_SESSION_SEEN_URLS", {})

    local_file = tmp_path / "llms.txt"
    local_file.write_text(
        "# Local Docs\n\n## Local Auth\n\nLoaded directly from GOTCONTEXT_LLMS_TXT.\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("GOTCONTEXT_LLMS_TXT", str(local_file))

    def boom(*args, **kwargs):
        raise AssertionError("network must not be called when GOTCONTEXT_LLMS_TXT exists")

    monkeypatch.setattr(urllib.request, "urlopen", boom)

    try:
        search_data = json.loads(await dh.handle_gc_search_docs({}, {"query": "local auth"}))
        assert search_data["results"]
        assert search_data["results"][0]["title"] == "Local Auth"

        read_data = json.loads(await dh.handle_gc_read_doc({}, {"url_or_slug": "local-auth"}))
        assert "GOTCONTEXT_LLMS_TXT" in read_data["markdown"]

        # Verify bounded read cap (max_bytes = 2 MiB) on oversized remote response.
        dh._reset_docs_cache()
        monkeypatch.delenv("GOTCONTEXT_LLMS_TXT", raising=False)
        monkeypatch.setattr(dh, "_docs_root", lambda: None)
        oversized = b"# Huge\n\n" + (b"x" * (dh._DOCS_MAX_BYTES + 1024))
        fake_resp = _FakeUrllibResponse(oversized)
        monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: fake_resp)

        loaded = dh._read_llms_txt()
        assert fake_resp.read_sizes == [dh._DOCS_MAX_BYTES + 1]
        assert len(loaded.encode("utf-8")) == dh._DOCS_MAX_BYTES
    finally:
        dh._reset_docs_cache()


def test_read_bounded_bytes_rejects_zero_arg_read_without_unbounded_fallback(monkeypatch):
    """_read_bounded_bytes must raise TypeError rather than falling back to unbounded read()."""
    unbounded_called = False

    class _ZeroArgResp:
        def read(self) -> bytes:
            nonlocal unbounded_called
            unbounded_called = True
            return b"unbounded payload"

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    with pytest.raises(TypeError):
        dh._read_bounded_bytes(_ZeroArgResp(), max_bytes=16)
    assert unbounded_called is False

    # Same guarantee through _read_llms_txt live-URL fetch path.
    monkeypatch.setattr(dh, "_docs_root", lambda: None)
    monkeypatch.setenv("GOTCONTEXT_LLMS_TXT_URL", "https://example.invalid/llms.txt")
    monkeypatch.setattr(urllib.request, "urlopen", lambda req, timeout=None: _ZeroArgResp())
    with pytest.raises(TypeError):
        dh._read_llms_txt(max_bytes=16)
    assert unbounded_called is False


# ---------------------------------------------------------------------------
# 2. UpstreamClient.cwd passthrough + proxy_cli + real MCP subprocess smoke
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_upstream_client_passes_cwd_to_stdio_server_parameters(tmp_path):
    """UpstreamClient.connect() forwards cwd into StdioServerParameters."""
    captured_params = []

    @asynccontextmanager
    async def fake_stdio_client(params):
        captured_params.append(params)
        yield (object(), object())

    class _FakeSession:
        def __init__(self, read, write):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def initialize(self):
            return None

    client = UpstreamClient(
        command="python",
        args=["-m", "fake_server"],
        env={"DEMO": "1"},
        cwd=str(tmp_path),
    )

    with (
        patch("src.proxy.upstream_client.stdio_client", side_effect=fake_stdio_client),
        patch("src.proxy.upstream_client.ClientSession", _FakeSession),
    ):
        async with client.connect():
            pass

    assert len(captured_params) == 1
    params = captured_params[0]
    assert params.command == "python"
    assert params.args == ["-m", "fake_server"]
    assert params.env == {"DEMO": "1"}
    assert params.cwd == str(tmp_path)


@pytest.mark.asyncio
async def test_upstream_client_real_subprocess_cwd_smoke(tmp_path):
    """Real MCP stdio subprocess inherits UpstreamClient(cwd=...) working directory."""
    work_dir = tmp_path / "target_workdir"
    work_dir.mkdir()

    server_script = tmp_path / "echo_cwd_mcp_server.py"
    server_script.write_text(
        textwrap.dedent("""
            import asyncio
            import os
            from mcp.server import Server
            from mcp.server.stdio import stdio_server
            from mcp.types import TextContent, Tool

            server = Server("cwd-smoke")

            @server.list_tools()
            async def list_tools():
                return [
                    Tool(
                        name="get_cwd",
                        description="Return subprocess working directory",
                        inputSchema={"type": "object", "properties": {}},
                    )
                ]

            @server.call_tool()
            async def call_tool(name: str, arguments: dict):
                return [TextContent(type="text", text=os.getcwd())]

            async def main():
                async with stdio_server() as (read_stream, write_stream):
                    await server.run(
                        read_stream,
                        write_stream,
                        server.create_initialization_options(),
                    )

            if __name__ == "__main__":
                asyncio.run(main())
            """),
        encoding="utf-8",
    )

    client = UpstreamClient(
        command=sys.executable,
        args=[str(server_script)],
        cwd=str(work_dir),
    )
    async with client.connect() as connected:
        tools = await connected.list_tools()
        assert [t["name"] for t in tools] == ["get_cwd"]
        result = await connected.call_tool("get_cwd", {})
        assert len(result) == 1
        assert Path(result[0]["text"]).resolve() == work_dir.resolve()


def test_proxy_cli_exposes_upstream_cwd(capsys, monkeypatch, tmp_path):
    """proxy_cli accepts --upstream-cwd and forwards it to ProxyConfig / dry-run output."""
    target_cwd = str(tmp_path)
    monkeypatch.setattr(
        "sys.argv",
        ["token-saver-proxy", "echo", "hello", "--upstream-cwd", target_cwd, "--dry-run"],
    )
    rc = proxy_cli_main()
    assert rc == 0
    captured = capsys.readouterr()
    assert f"Upstream cwd: {target_cwd}" in captured.out


def test_proxy_cli_forwards_upstream_cwd_to_stdio_params(monkeypatch, tmp_path):
    """proxy_cli live path constructs StdioServerParameters with cwd=config.upstream_cwd."""
    target_cwd = str(tmp_path)
    captured_params = []

    @asynccontextmanager
    async def fake_stdio_client(params):
        captured_params.append(params)
        yield (object(), object())

    class _FakeSession:
        def __init__(self, read, write, **_options):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def initialize(self):
            return None

        async def list_tools(self):
            res = MagicMock()
            res.tools = []
            return res

    @asynccontextmanager
    async def fake_stdio_server():
        yield (object(), object())

    monkeypatch.setattr(
        "sys.argv",
        ["token-saver-proxy", "echo", "hello", "--upstream-cwd", target_cwd],
    )
    with (
        patch("mcp.client.stdio.stdio_client", side_effect=fake_stdio_client),
        patch("mcp.ClientSession", _FakeSession),
        patch("mcp.server.stdio.stdio_server", side_effect=fake_stdio_server),
        patch("mcp.server.Server.run", new=AsyncMock(return_value=None)) as run,
    ):
        rc = proxy_cli_main()

    assert rc == 0
    assert len(captured_params) == 1
    assert captured_params[0].cwd == target_cwd
    assert run.await_args.args[2].server_version == __version__


# ---------------------------------------------------------------------------
# 3. http_server localhost default + /metrics bearer auth + Dockerfile pins
# ---------------------------------------------------------------------------


def test_http_server_default_host_is_localhost():
    """HTTP_HOST defaults to 127.0.0.1 when HTTP_HOST env var is unset."""
    env = {k: v for k, v in os.environ.items() if k != "HTTP_HOST"}
    env["PYTHONPATH"] = str(REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import json, src.http_server as hs; "
            "print(json.dumps({'host': hs.HTTP_HOST, 'cfg': hs.get_http_config()}))",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    data = json.loads(proc.stdout.strip())
    assert data["host"] == "127.0.0.1"
    assert data["cfg"]["host"] == "127.0.0.1"


@pytest.mark.asyncio
async def test_http_metrics_bearer_auth_matrix(monkeypatch):
    """/metrics is open when HTTP_METRICS_TOKEN is unset; requires constant-time Bearer when set."""
    app = await create_app()
    async with TestClient(TestServer(app)) as client:
        # Unset -> open (200)
        monkeypatch.delenv("HTTP_METRICS_TOKEN", raising=False)
        resp_open = await client.get("/metrics")
        assert resp_open.status == 200

        # Empty string -> open (200)
        monkeypatch.setenv("HTTP_METRICS_TOKEN", "")
        resp_empty = await client.get("/metrics")
        assert resp_empty.status == 200

        # Set -> requires exact Authorization: Bearer <token>
        secret = "metrics-secret-token-42"
        monkeypatch.setenv("HTTP_METRICS_TOKEN", secret)

        resp_missing = await client.get("/metrics")
        assert resp_missing.status == 401
        assert "Bearer" in resp_missing.headers.get("WWW-Authenticate", "")

        resp_wrong_scheme = await client.get(
            "/metrics", headers={"Authorization": f"Basic {secret}"}
        )
        assert resp_wrong_scheme.status == 401

        resp_wrong = await client.get("/metrics", headers={"Authorization": "Bearer wrong-token"})
        assert resp_wrong.status == 401

        # Non-ASCII token (latin-1 representable via HTTP header) -> clean 401, never 500 TypeError.
        resp_non_ascii = await client.get("/metrics", headers={"Authorization": "Bearer café"})
        assert resp_non_ascii.status == 401

        # Exact match -> 200 with Prometheus payload.
        resp_ok = await client.get("/metrics", headers={"Authorization": f"Bearer {secret}"})
        assert resp_ok.status == 200
        body = await resp_ok.text()
        assert len(body) > 0

        # Direct handler check with arbitrary Unicode (including non-latin-1 emoji) -> clean 401.
        req_unicode = make_mocked_request(
            "GET", "/metrics", headers={"Authorization": "Bearer café-🔑"}
        )
        direct_resp = await handle_metrics(req_unicode)
        assert direct_resp.status == 401


def test_dockerfile_pins_external_images_and_sets_http_host():
    """Pin external images by digest and keep the exporter out of the runtime.

    The digests themselves are not listed here, because Dependabot updates them.
    """
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    stages = [line for line in dockerfile_text.splitlines() if line.startswith("FROM ")]
    digest = re.compile(r"@sha256:[0-9a-f]{64} ")
    assert [digest.sub("@<digest> ", line) for line in stages] == [
        "FROM python:3.12-slim@<digest> AS builder",
        "FROM cgr.dev/chainguard/wolfi-base@<digest> AS python-base",
        "FROM python-base AS dependencies",
        "FROM python-base AS runtime",
    ]
    assert "apk add --no-cache python-3.12-base" in dockerfile_text

    runtime_section = dockerfile_text.split("AS runtime", maxsplit=1)[1]
    assert re.search(r"\bHTTP_HOST=0\.0\.0\.0\b", runtime_section) is not None


def test_dependabot_keeps_the_python_version_of_the_image():
    """The builder and the runtime use the same Python, so only its builds are updated."""
    config = yaml.safe_load((REPO_ROOT / ".github/dependabot.yml").read_text(encoding="utf-8"))
    docker = next(u for u in config["updates"] if u["package-ecosystem"] == "docker")
    assert docker["ignore"] == [
        {
            "dependency-name": "python",
            "update-types": ["version-update:semver-major", "version-update:semver-minor"],
        }
    ]


# ---------------------------------------------------------------------------
# 4. embedding_cache.py: narrow except BaseException -> except Exception
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: SystemExit(1),
        lambda: KeyboardInterrupt(),
        lambda: asyncio.CancelledError(),
    ],
)
def test_embedding_cache_del_does_not_swallow_base_exceptions(tmp_path, exc_factory):
    """LRUEmbeddingCache.__del__ must propagate BaseException subclasses."""
    cache = LRUEmbeddingCache(max_entries=10, persist_path=str(tmp_path / "cache.msgpack"))
    exc = exc_factory()
    try:
        with patch.object(cache, "_save_to_disk", side_effect=exc):
            with pytest.raises(type(exc)):
                cache.__del__()
    finally:
        cache.persist_path = None


def test_embedding_cache_del_handles_os_error_cleanly(tmp_path):
    """LRUEmbeddingCache.__del__ cleanly swallows regular Exception (e.g. OSError)."""
    cache = LRUEmbeddingCache(max_entries=10, persist_path=str(tmp_path / "cache.msgpack"))
    try:
        with patch.object(cache, "_save_to_disk", side_effect=OSError("disk full")) as mock_save:
            cache.__del__()
            mock_save.assert_called_once_with(silent=True)
    finally:
        cache.persist_path = None
