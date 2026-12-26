#!/usr/bin/env python3
"""Drive a real MCP server over stdio through its core document lifecycle.

Runs ingest -> read -> expand -> delete -> restart against an actual server process, using the
same MCP client library that hosts use. Handler unit tests build their own context, so only a
real session proves that the server supplies everything the handlers need.

Usage:
  python scripts/smoke_mcp_server.py                      # python -m src.server
  python scripts/smoke_mcp_server.py --command token-saver-mcp
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Any, Sequence

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

BATCH_FILE_ID = "smoke_batch"
SMOKE_FILE_ID = "smoke_doc"
SMOKE_TEXT = "\n\n".join(
    f"## {title}\n\n{body}"
    for title, body in [
        ("Orbits", "The survey satellite circles the planet every ninety minutes. " * 6),
        ("Harbours", "Dock crews unload grain at the northern harbour before sunrise. " * 6),
        ("Pigments", "Ochre and lapis were ground by hand to colour the chapel ceiling. " * 6),
        ("Tariffs", "The council raised the tariff on imported steel to nine percent. " * 6),
    ]
)


class SmokeFailure(AssertionError):
    """A lifecycle step did not behave as an MCP host would need it to."""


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


async def run_lifecycle(command: Sequence[str], workdir: Path, env: dict[str, str]) -> None:
    """Run the lifecycle and raise ``SmokeFailure`` on the first broken step."""
    params = StdioServerParameters(
        command=command[0], args=list(command[1:]), cwd=str(workdir), env=env
    )

    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        if not (await session.list_tools()).tools:
            raise SmokeFailure("tools/list returned no tools")

        ingest = json.loads(
            await _call(session, "ingest_context", {"file_id": SMOKE_FILE_ID, "text": SMOKE_TEXT})
        )
        if not ingest.get("persisted"):
            raise SmokeFailure(f"ingest_context did not persist: {ingest}")

        skeleton = await _call(session, "read_skeleton", {"file_id": SMOKE_FILE_ID})
        node_ids = sorted(set(re.findall(rf"{SMOKE_FILE_ID}_n\d+", skeleton)))
        if not node_ids:
            raise SmokeFailure("read_skeleton exposed no node ids to expand")
        expanded = await _call(
            session, "modulate_region", {"node_ids": node_ids, "fidelity_level": "RAW"}
        )
        if "nine percent" not in expanded:
            raise SmokeFailure("modulate_region(RAW) did not return the original text")

        batch = {"documents": [{"file_id": BATCH_FILE_ID, "text": SMOKE_TEXT}]}
        await _call(session, "batch_ingest_documents", batch)

    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        listed = await _call(session, "list_documents", {})
        for file_id in (SMOKE_FILE_ID, BATCH_FILE_ID):
            if file_id not in listed:
                raise SmokeFailure(f"ingested document {file_id} did not survive a restart")
        await _call(session, "delete_document", {"file_id": SMOKE_FILE_ID, "confirm": True})

    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        if SMOKE_FILE_ID in await _call(session, "list_documents", {}):
            raise SmokeFailure("deleted document came back after a restart")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--timeout", type=float, default=600.0)
    parser.add_argument(
        "--command",
        nargs=argparse.REMAINDER,
        default=[sys.executable, "-m", "src.server"],
        help="server command and its arguments; must come last",
    )
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="mcp-smoke-") as tmp:
        env = dict(os.environ)
        if args.command[0] == sys.executable:
            env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1])
        try:
            asyncio.run(asyncio.wait_for(run_lifecycle(args.command, Path(tmp), env), args.timeout))
        except SmokeFailure as exc:
            print(f"MCP smoke test FAILED: {exc}", file=sys.stderr)
            return 1
    print("MCP smoke test passed: ingest, read, expand, restart, delete, restart")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
