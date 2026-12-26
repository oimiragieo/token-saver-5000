"""End-to-end tests against the real server process and its real handler context.

Most handler tests hand-build a context dict, so they cannot notice a key that the server
never supplies. These tests use the context the server actually builds.
"""

import ast
import asyncio
import os
import socket
import sys
from functools import partial
from pathlib import Path

import pytest

from scripts.smoke_mcp_server import http_session, run_lifecycle, stdio_session
from src.semantic_modulator.app.context_service import ServerContextService

ROOT = Path(__file__).resolve().parents[1]
SERVER = [sys.executable, "-m", "src.server"]


def test_handlers_only_subscript_context_keys_the_server_supplies():
    used: dict[str, set[str]] = {}
    for path in (ROOT / "src" / "handlers").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id == "context"
                and isinstance(node.slice, ast.Constant)
            ):
                used.setdefault(node.slice.value, set()).add(path.name)

    missing = {
        key: sorted(files)
        for key, files in used.items()
        if key not in ServerContextService.CONTEXT_MAP_KEYS
    }
    assert used, "found no context lookups; the guard would be vacuous"
    assert not missing, f"handlers require context keys the server never builds: {missing}"


@pytest.mark.integration
def test_document_lifecycle_over_stdio(tmp_path):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    connect = partial(stdio_session, SERVER, tmp_path, env)
    asyncio.run(asyncio.wait_for(run_lifecycle(connect), 300))


@pytest.mark.integration
@pytest.mark.skipif(sys.platform == "win32", reason="Windows cannot ask a process to stop")
def test_document_lifecycle_over_http(tmp_path):
    """Without stdin, as in a container that nobody attached to."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = {
        **os.environ,
        "PYTHONPATH": str(ROOT),
        "MCP_TRANSPORT": "http",
        "MCP_HTTP_TOKEN": "t" * 40,
        "MCP_HTTP_PORT": str(port),
    }
    connect = partial(http_session, SERVER, tmp_path, env, f"http://127.0.0.1:{port}/mcp")
    asyncio.run(asyncio.wait_for(run_lifecycle(connect), 300))
