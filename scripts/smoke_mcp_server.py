#!/usr/bin/env python3
"""Test the life cycle of a document on a running MCP server, over standard input or HTTP.

Starts a server process and connects with the client library of MCP. The test ingests documents,
reads, expands and searches one of them, restarts the server, deletes the document and restarts the
server again. It covers the start and the configuration of the server, which the unit tests of the
handlers do not use.

Usage:
    python scripts/smoke_mcp_server.py
    python scripts/smoke_mcp_server.py --command token-saver-mcp
    MCP_TRANSPORT=http MCP_HTTP_TOKEN=$(openssl rand -hex 32) \\
        python scripts/smoke_mcp_server.py --http-url http://127.0.0.1:8000/mcp
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from functools import partial
from pathlib import Path
from typing import Any
from collections.abc import AsyncIterator, Callable, Sequence

import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client

# Starts a new server process and yields a session with it.
Connect = Callable[[], AbstractAsyncContextManager[ClientSession]]

BATCH_FILE_ID = "smoke_batch"
SMOKE_FILE_ID = "smoke_doc"
SMOKE_TEXT = "\n\n".join(
    f"## {title}\n\n{body}"
    for title, body in [
        ("Orbits", "The survey satellite circles the planet every ninety minutes. " * 6),
        ("Harbours", "Dock crews unload grain at the northern harbour before sunrise. " * 6),
        ("Pigments", "Ochre and lapis were ground by hand to paint the chapel ceiling. " * 6),
        ("Tariffs", "The council raised the tariff on imported steel to nine percent. " * 6),
    ]
)


class SmokeFailure(AssertionError):
    """A step of the life cycle returned a wrong result."""


async def _call(session: ClientSession, tool: str, arguments: dict[str, Any]) -> str:
    result = await session.call_tool(tool, arguments)
    text = "".join(getattr(item, "text", "") for item in result.content)
    failed = bool(result.isError)
    try:
        payload = json.loads(text)
        failed = failed or (isinstance(payload, dict) and "error" in payload)
    except ValueError:
        pass
    if failed:
        raise SmokeFailure(f"{tool} failed: {text[:500]}")
    return text


@asynccontextmanager
async def stdio_session(
    command: Sequence[str], workdir: Path, env: dict[str, str]
) -> AsyncIterator[ClientSession]:
    """Start a server and connect to it over standard input and output."""
    params = StdioServerParameters(
        command=command[0], args=list(command[1:]), cwd=str(workdir), env=env
    )
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        yield session


async def _wait_until_guarded(url: str, process: asyncio.subprocess.Process) -> None:
    """Wait for the server and check that it refuses a request without the token."""
    async with httpx.AsyncClient() as http:
        while process.returncode is None:
            try:
                status = (await http.post(url, json={})).status_code
            except httpx.TransportError:
                await asyncio.sleep(0.2)
                continue
            if status != 401:
                raise SmokeFailure(
                    f"A request without a token received status {status} instead of 401"
                )
            return
    raise SmokeFailure(
        f"The server stopped with exit code {process.returncode} before it accepted requests"
    )


@asynccontextmanager
async def http_session(
    command: Sequence[str], workdir: Path, env: dict[str, str], url: str
) -> AsyncIterator[ClientSession]:
    """Start a server without standard input, connect over HTTP and stop it with SIGTERM."""
    process = await asyncio.create_subprocess_exec(
        *command, cwd=workdir, env=env, stdin=asyncio.subprocess.DEVNULL
    )
    try:
        await _wait_until_guarded(url, process)
        async with (
            httpx.AsyncClient(
                headers={"Authorization": f"Bearer {env['MCP_HTTP_TOKEN']}"}, timeout=120
            ) as http,
            streamable_http_client(url, http_client=http) as (read, write, _),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            yield session
        process.terminate()
        code = await asyncio.wait_for(process.wait(), 25)
        if code != 0:
            raise SmokeFailure(f"The server stopped with exit code {code} instead of 0")
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


async def run_lifecycle(connect: Connect) -> None:
    """Run the life cycle and raise ``SmokeFailure`` for the first step that fails."""
    async with connect() as session:
        if not (await session.list_tools()).tools:
            raise SmokeFailure("The server offers no tools")

        ingest = json.loads(
            await _call(session, "ingest_context", {"file_id": SMOKE_FILE_ID, "text": SMOKE_TEXT})
        )
        if not ingest.get("persisted"):
            raise SmokeFailure(f"ingest_context did not store the document: {ingest}")

        skeleton = await _call(session, "read_skeleton", {"file_id": SMOKE_FILE_ID})
        node_ids = sorted(set(re.findall(rf"{SMOKE_FILE_ID}_n\d+", skeleton)))
        if not node_ids:
            raise SmokeFailure("read_skeleton returned no node identifiers")
        expanded = await _call(
            session, "modulate_region", {"node_ids": node_ids, "fidelity_level": "RAW"}
        )
        if "nine percent" not in expanded:
            raise SmokeFailure("modulate_region did not return the original text")

        query = {"query": "tariff on imported steel", "file_id": SMOKE_FILE_ID}
        if f"{SMOKE_FILE_ID}_n" not in await _call(session, "search_semantic", query):
            raise SmokeFailure("search_semantic found no node of the document")
        await _call(session, "create_handoff_bundle", query)

        batch = {"documents": [{"file_id": BATCH_FILE_ID, "text": SMOKE_TEXT}]}
        await _call(session, "batch_ingest_documents", batch)

    async with connect() as session:
        listed = await _call(session, "list_documents", {})
        for file_id in (SMOKE_FILE_ID, BATCH_FILE_ID):
            if file_id not in listed:
                raise SmokeFailure(f"The document {file_id} is missing after a restart")
        await _call(session, "delete_document", {"file_id": SMOKE_FILE_ID, "confirm": True})

    async with connect() as session:
        if SMOKE_FILE_ID in await _call(session, "list_documents", {}):
            raise SmokeFailure("The deleted document is present again after a restart")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--timeout", type=float, default=600.0, help="Time limit in seconds (default: 600)"
    )
    parser.add_argument(
        "--http-url", help="Connect to this address instead of standard input and output"
    )
    parser.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        default=[sys.executable, "-m", "src.server"],
        help="Command that starts the server, with its arguments. This must be the last option",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="mcp-smoke-") as tmp:
        env = dict(os.environ)
        if args.command[0] == sys.executable:
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        workdir = Path(tmp)
        if args.http_url:
            connect = partial(http_session, args.command, workdir, env, args.http_url)
        else:
            connect = partial(stdio_session, args.command, workdir, env)
        try:
            asyncio.run(asyncio.wait_for(run_lifecycle(connect), args.timeout))
        except SmokeFailure as exc:
            print(f"The smoke test failed: {exc}", file=sys.stderr)
            return 1
    print("The smoke test passed: ingest, read, expand, search, restart, delete, restart")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
