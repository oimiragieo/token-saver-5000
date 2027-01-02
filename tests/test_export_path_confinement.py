"""Graph exports may only create new files inside the export directory (CWE-22, CWE-73)."""

from types import SimpleNamespace

import networkx as nx
import pytest

from src.export_paths import export_dir
from src.handlers.visualization_handlers import (
    handle_export_graph_graphml,
    handle_visualize_graph_html,
)


@pytest.fixture
def exports(tmp_path, monkeypatch):
    directory = tmp_path / "exports"
    monkeypatch.setenv("GOTCONTEXT_EXPORT_DIR", str(directory))
    return directory


@pytest.fixture
def context():
    graph = nx.Graph()
    graph.add_edge("doc_n0", "doc_n1", weight=0.5)
    chunks = {
        node: SimpleNamespace(text="attacker controlled text", importance=0.5, metadata={})
        for node in graph
    }
    return {"compressor": SimpleNamespace(graphs={"doc": graph}, chunks=chunks)}


@pytest.mark.asyncio
async def test_export_writes_inside_the_export_directory(context, exports):
    result = await handle_export_graph_graphml(
        context, {"file_id": "doc", "output_path": "reports/graph.graphml"}
    )
    target = exports / "reports" / "graph.graphml"
    assert nx.read_graphml(target).number_of_nodes() == 2
    assert str(target) in result, "the caller must be told where the file actually is"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "handler,suffix",
    [(handle_export_graph_graphml, ".graphml"), (handle_visualize_graph_html, ".html")],
)
async def test_exports_reject_paths_outside_the_export_directory(
    context, exports, tmp_path, handler, suffix
):
    outside = tmp_path / f"outside{suffix}"
    link = exports / "link"
    exports.mkdir()
    link.symlink_to(tmp_path)

    for path in (
        str(outside),
        f"../outside{suffix}",
        f"a/../../outside{suffix}",
        f"link/x{suffix}",
    ):
        with pytest.raises(ValueError, match="export directory"):
            await handler(context, {"file_id": "doc", "output_path": path})
    assert not outside.exists()
    assert not (tmp_path / f"x{suffix}").exists()


@pytest.mark.asyncio
async def test_exports_never_overwrite_or_follow_an_existing_entry(context, exports, tmp_path):
    exports.mkdir()
    existing = exports / "graph.graphml"
    existing.write_text("precious", encoding="utf-8")
    victim = tmp_path / "victim"
    (exports / "dangling.graphml").symlink_to(victim)

    for name in ("graph.graphml", "dangling.graphml"):
        with pytest.raises(ValueError, match="already exists"):
            await handle_export_graph_graphml(context, {"file_id": "doc", "output_path": name})
    assert existing.read_text(encoding="utf-8") == "precious"
    assert not victim.exists()


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["authorized_keys", "graph.html", ".graphml", "graph.graphml/"])
async def test_exports_require_the_matching_extension(context, exports, name):
    with pytest.raises(ValueError, match="must end with '.graphml'"):
        await handle_export_graph_graphml(context, {"file_id": "doc", "output_path": name})


@pytest.mark.asyncio
async def test_failed_export_leaves_nothing_behind(context, exports):
    with pytest.raises(ValueError):
        await handle_export_graph_graphml(
            context, {"file_id": "missing", "output_path": "graph.graphml"}
        )
    assert list(exports.rglob("*.graphml")) == []


def test_default_export_directory_sits_with_the_engine_data(tmp_path, monkeypatch):
    monkeypatch.delenv("GOTCONTEXT_EXPORT_DIR", raising=False)
    monkeypatch.delenv("GOTCONTEXT_DATA_DIR", raising=False)
    monkeypatch.chdir(tmp_path)
    assert export_dir() == tmp_path.resolve() / ".semantic_modulator_data" / "exports"


def test_the_export_directory_can_start_with_the_home_directory(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    monkeypatch.setenv("GOTCONTEXT_EXPORT_DIR", "~/graphs")
    assert export_dir() == (tmp_path / "graphs").resolve()
