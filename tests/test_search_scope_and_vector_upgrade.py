"""Search ranks only documents in scope, and only vectors of the active embedding model."""

import asyncio
import json
import logging

import networkx as nx
import numpy as np
import pytest

from src import constants
from src.code_compression_adapter import CodeCompressionAdapter
from src.embeddings_onnx import _uses_cls_pooling
from src.handlers.compression_handlers import handle_find_duplicates, handle_search_semantic
from src.identity_scope import compose_scoped_file_id
from src.semantic_compressor import SemanticCompressor
from src.semantic_compressor_types import SemanticNode

TEXTS = {
    "bees": "The bees filled the wooden frames with honey before the autumn rain.",
    "harbour": "Dock workers unloaded the container ship overnight.",
    "tariffs": "The tariff on imported steel rose to twenty percent in March.",
}


@pytest.fixture
def adapter():
    return CodeCompressionAdapter()


def _restore(adapter, file_id, text, vector, model=None):
    node_id = f"{file_id}_n0"
    graph = nx.Graph(source_bytes=len(text))
    if model:
        graph.graph["embedding_model"] = model
    graph.add_node(node_id)
    node = SemanticNode(
        node_id,
        text,
        np.asarray(vector, dtype=np.float32),
        0.5,
        {"position": 0, "tokens": 12, "entities": []},
    )
    adapter.restore_persisted_document(file_id, {node_id: node}, graph, {})


class _Persistence:
    def __init__(self):
        self.saved = {}

    def save_document(self, file_id, chunks, graph_data, metadata):
        self.saved[file_id] = (chunks, graph_data)
        return True


def _context(adapter):
    return {"compressor": adapter, "persistence": _Persistence()}


def _search(context, query, **args):
    result = json.loads(asyncio.run(handle_search_semantic(context, {"query": query, **args})))
    return [item["node_id"] for item in result["results"]]


@pytest.mark.parametrize("model", [None, "all-MiniLM-L6-v2"])
@pytest.mark.parametrize("evidence_aware", [False, True])
def test_vectors_of_another_model_are_replaced_before_ranking(adapter, model, evidence_aware):
    rng = np.random.default_rng(7)
    for name, text in TEXTS.items():
        _restore(adapter, name, text, rng.normal(size=384), model)
    asyncio.run(adapter.ingest_file_async("The violin maker carves the scroll.", "violin"))
    context = _context(adapter)

    found = _search(context, "honey from the hive", top_k=1, evidence_aware=evidence_aware)

    assert found == ["bees_n0"]
    assert set(context["persistence"].saved) == set(TEXTS)
    _, graph = context["persistence"].saved["bees"]
    assert graph["graph"]["embedding_model"] == adapter._text_compressor.embedding_model
    context["persistence"].saved.clear()
    _search(context, "honey from the hive", top_k=1)
    assert not context["persistence"].saved


def test_query_guided_skeleton_replaces_only_the_vectors_it_ranks(adapter):
    _restore(adapter, "bees", TEXTS["bees"], np.ones(384))
    _restore(adapter, "harbour", TEXTS["harbour"], np.ones(384))

    adapter._text_compressor._generate_skeleton("bees", query="honey")

    assert adapter._text_compressor.outdated_vectors == {"harbour"}


def test_current_vectors_are_kept(adapter):
    asyncio.run(adapter.ingest_file_async(TEXTS["bees"], "bees"))
    graph = adapter.graphs["bees"]
    assert graph.graph["embedding_model"] == adapter._text_compressor.embedding_model
    vector = adapter.chunks["bees_n0"].embedding
    adapter.restore_persisted_document("bees", dict(adapter.chunks), graph, {})
    _search(_context(adapter), "honey")
    assert adapter.chunks["bees_n0"].embedding is vector


def test_other_scopes_cannot_crowd_out_results(adapter):
    for index in range(30):
        other = compose_scoped_file_id(f"bees{index}", workspace_id="other")
        asyncio.run(adapter.ingest_file_async(TEXTS["bees"], other))
    mine = compose_scoped_file_id("harbour", workspace_id="mine")
    asyncio.run(adapter.ingest_file_async(TEXTS["harbour"], mine))
    asyncio.run(adapter.ingest_file_async(TEXTS["tariffs"], "tariffs"))
    context = _context(adapter)

    for evidence_aware in (False, True):
        options = {"top_k": 1, "evidence_aware": evidence_aware}
        assert _search(context, "honey from bees", workspace_id="mine", **options)
        assert _search(context, "honey from bees", **options) == ["tariffs_n0"]


def test_find_duplicates_never_reports_other_scopes(adapter):
    for workspace in ("a", "b"):
        file_id = compose_scoped_file_id("bees", workspace_id=workspace)
        asyncio.run(adapter.ingest_file_async(TEXTS["bees"], file_id))
    context = _context(adapter)
    for scope in ({}, {"workspace_id": "a"}):
        assert json.loads(asyncio.run(handle_find_duplicates(context, scope)))["duplicates"] == []


def test_plain_search_uses_the_configured_ranking(adapter, monkeypatch):
    for name, text in TEXTS.items():
        asyncio.run(adapter.ingest_file_async(text, name))
    assert adapter.search_semantic_with_scores_typed("steel tariff")[1] == "cosine"
    monkeypatch.setattr(constants, "SEARCH_RANKING", "hybrid")
    ranked, score_type = adapter.search_semantic_with_scores_typed("steel tariff", top_k=1)
    assert (ranked[0][0], score_type) == ("tariffs_n0", "rrf")


def test_unknown_ranking_is_reported_and_replaced_by_the_default(monkeypatch, caplog):
    monkeypatch.setenv("GOTCONTEXT_SEARCH_RANKING", "other")
    with caplog.at_level(logging.WARNING):
        assert constants.search_ranking_from_env() == "vector"
    assert "GOTCONTEXT_SEARCH_RANKING" in caplog.text
    monkeypatch.setenv("GOTCONTEXT_SEARCH_RANKING", " Hybrid ")
    assert constants.search_ranking_from_env() == "hybrid"


@pytest.mark.parametrize(
    "model, expected",
    [
        ("BAAI/bge-small-en-v1.5", True),
        ("ibm-granite/granite-embedding-small-english-r2", True),
        ("all-MiniLM-L6-v2", False),
        ("BAAI/bge-m3-retromae", True),
    ],
)
def test_onnx_pooling_matches_the_published_model_configuration(model, expected):
    assert _uses_cls_pooling(model) is expected


def test_a_query_skeleton_compares_vectors_of_one_model():
    text = "\n\n".join(
        f"## {title}\n\n{body}"
        for title, body in {
            "Harbour": "Ships wait outside the harbour until a pilot is on board.",
            "Bakery": "The bakery bakes bread before sunrise and sells it warm.",
            "Library": "The library lends novels for three weeks and maps for one.",
            "Garden": "The garden opens in April and closes after the first frost.",
            "Museum": "The museum shows clocks, compasses and early telescopes.",
            "Station": "Trains leave the station every ten minutes on weekdays.",
        }.items()
    )
    compressor = SemanticCompressor(skeleton_ratio=0.2)
    compressor.ingest_file(text, "town")
    expected = compressor.read_skeleton("town", query="When does a pilot board a ship?")
    nodes = list(compressor.chunks.values())
    for node, vector in zip(nodes, [n.embedding for n in reversed(nodes)]):
        node.embedding = vector
    compressor.outdated_vectors.add("town")

    assert compressor.read_skeleton("town", query="When does a pilot board a ship?") == expected
