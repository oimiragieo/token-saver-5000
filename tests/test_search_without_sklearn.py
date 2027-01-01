"""Searching works in the Docker image, which does not contain scikit-learn.

``src.similarity`` replaces the one function that is needed. An import of scikit-learn inside a
function would only fail on the first search, so the test blocks the import and searches.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

from src.code_compressor import CodeSemanticCompressor
from src.constants import DEFAULT_TEXT_MODEL
from src.handlers.mcp_core import route_tool_call
from src.server import SemanticModulatorServer

SRC = Path(__file__).resolve().parents[1] / "src"
TEXT = "\n\n".join(
    f"## {title}\n\n" + sentence * 6
    for title, sentence in {
        "Orbits": "The survey satellite circles the planet every ninety minutes. ",
        "Harbours": "Dock crews unload grain at the northern harbour before sunrise. ",
        "Tariffs": "The council raised the tariff on imported steel to nine percent. ",
    }.items()
)
CODE = '''
def unload_grain(ship):
    """Unload the grain from a ship in the harbour."""
    return ship.cargo.pop("grain")


def track_satellite(orbit):
    """Follow a satellite along its orbit around the planet."""
    return [point.position for point in orbit]
'''


@pytest.fixture
def call(monkeypatch, tmp_path):
    """Call a tool of a server that has no scikit-learn; fail if the tool reports an error."""
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))
    context = SemanticModulatorServer()._build_context()
    # The test works with every embedding model. The default code model is a download of 400 MB.
    compressor = context["compressor"]
    compressor._code_compressor = CodeSemanticCompressor(DEFAULT_TEXT_MODEL)
    for name in ("sklearn", "sklearn.metrics", "sklearn.metrics.pairwise"):
        monkeypatch.setitem(sys.modules, name, None)

    async def call_tool(name: str, **arguments) -> dict:
        answer = json.loads(await route_tool_call(name, arguments, context))
        assert "error" not in answer, answer
        return answer

    call_tool.compressor = compressor
    return call_tool


@pytest.mark.asyncio
async def test_documents_can_be_searched_and_bundled(call):
    await call("ingest_context", file_id="notes", text=TEXT)
    found = await call("search_semantic", query="grain is unloaded at the harbour", top_k=2)
    assert "harbour" in json.dumps(found).lower()
    await call("create_handoff_bundle", file_id="notes", query="steel tariff")


@pytest.mark.asyncio
async def test_code_can_be_searched(call):
    await call.compressor.ingest_file_async(CODE, "port", file_path="port.py")
    found = call.compressor.search_semantic("follow a satellite", file_id="port", top_k=1)
    assert found == ["port::track_satellite"]


@pytest.mark.asyncio
async def test_mixed_content_can_be_ingested_and_searched(call):
    content = {"text_content": TEXT, "code_content": CODE}
    await call("multimodal_ingest", doc_id="first", **content)
    await call("ingest_multimodal", doc_id="second", **content)
    found = await call("search_multimodal", doc_id="second", query="grain at the harbour")
    assert "second" in json.dumps(found)


def test_only_the_replacement_uses_the_scikit_learn_function():
    pattern = re.compile(r"^\s*(from|import) sklearn\.metrics\.pairwise", re.MULTILINE)
    users = {path.name for path in SRC.rglob("*.py") if pattern.search(path.read_text("utf-8"))}
    assert users == {"similarity.py"}
