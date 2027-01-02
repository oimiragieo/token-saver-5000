"""Ingest keeps every word of a document and nothing of its previous version.

Compression hides text behind node identifiers, and modulate_region returns the original. The
encoder is a stub without a model, so the tests can make all passages near duplicates.
"""

import json
from collections import Counter

import numpy as np
import pytest

import src.constants
from src.code_compression_adapter import CodeCompressionAdapter
from src.code_compressor import CodeSemanticCompressor
from src.embeddings import EmbeddingManager
from src.intra_doc_dedup import pick_diverse
from src.semantic_compressor import SemanticCompressor
from src.semantic_compressor_types import FidelityLevel


class _KeywordEncoder:
    """Embeds a text by the first known topic in it. Texts without a topic are identical."""

    topics = ("alpha", "bravo", "charlie", "delta")

    def __init__(self):
        self.fail = False

    def encode(self, texts, **_kwargs):
        if self.fail:
            raise RuntimeError("encoder is down")
        rows = np.zeros((len(texts), len(self.topics) + 1))
        for row, text in zip(rows, texts, strict=True):
            hits = [i for i, topic in enumerate(self.topics) if topic in text.lower()]
            row[hits[0] if hits else -1] = 1.0
        return rows


@pytest.fixture
def encoder(monkeypatch):
    stub = _KeywordEncoder()
    monkeypatch.setattr(EmbeddingManager, "get_text_embedder", lambda *_a, **_k: stub)
    monkeypatch.setattr(EmbeddingManager, "get_code_embedder", lambda *_a, **_k: stub)
    return stub


@pytest.fixture
def compressor(encoder):
    return SemanticCompressor()


def _nodes(compressor, file_id):
    return [compressor.chunks[node_id] for node_id in compressor.graphs[file_id].nodes()]


def _words(compressor, file_id):
    return Counter(word for node in _nodes(compressor, file_id) for word in node.text.split())


def _assert_nothing_lost(compressor, file_id, original):
    missing = Counter(original.split()) - _words(compressor, file_id)
    assert not missing, f"{sum(missing.values())} words lost, e.g. {list(missing)[:5]}"


INVOICE = "Invoice INV-{0:04d} for customer {1} totals ${2}.00 and is due on day {3}."


@pytest.mark.parametrize(
    "separator", [" ", "\n", "\n\n"], ids=["one-paragraph", "lines", "paragraphs"]
)
def test_near_identical_records_all_survive_ingest(compressor, separator):
    text = separator.join(INVOICE.format(i, i * 7, i * 13 + 99, i % 30 + 1) for i in range(40))

    result = compressor.ingest_file(text, "invoices")

    _assert_nothing_lost(compressor, "invoices", text)
    assert result.total_tokens >= 0.95 * compressor._count_tokens(text)


def test_near_identical_long_clauses_all_survive_ingest(compressor):
    text = "\n\n".join(
        f"Clause {i}: The borrower shall repay loan number {1000 + i}. "
        + "Standard terms apply. " * 90
        for i in range(12)
    )

    compressor.ingest_file(text, "contract")

    _assert_nothing_lost(compressor, "contract", text)


def test_near_duplicates_do_not_crowd_distinct_passages_out_of_the_skeleton(compressor):
    repeated = [f"## Notice {i}\n\nStandard boilerplate paragraph number {i}." for i in range(16)]
    distinct = [f"## Part {topic}\n\nThe {topic} subsystem." for topic in _KeywordEncoder.topics]
    compressor.ingest_file("\n\n".join(repeated + distinct), "mixed")

    skeleton = compressor._generate_skeleton("mixed").skeleton_text  # 4 anchors: 20% of 20 nodes

    anchors = [block for block in skeleton.split("\n\n") if "[ANCHOR]" in block]
    assert len(anchors) == 4
    assert sum("boilerplate" in block for block in anchors) <= 1


@pytest.mark.parametrize(
    ("count", "max_nodes", "expected"),
    [
        (0, 1000, []),
        (2, 1000, ["a", "b"]),  # a2 is similar to a, so b comes first
        (3, 1000, ["a", "b", "no-embedding"]),  # without an embedding, the rank decides
        (5, 1000, ["a", "b", "no-embedding", "zero", "a2"]),  # returns three anchors
        (9, 1000, ["a", "b", "no-embedding", "zero", "a2"]),
        (2, 1, ["a", "a2"]),  # above max_nodes, only the rank decides
    ],
)
def test_pick_diverse_leaves_near_duplicates_until_last(count, max_nodes, expected):
    ranked = [
        ("a", np.array([1.0, 0.0])),
        ("a2", np.array([5.0, 0.1])),
        ("b", np.array([0.0, 1.0])),
        ("no-embedding", None),
        ("zero", np.zeros(2)),
    ]

    assert pick_diverse(ranked, count, max_nodes=max_nodes) == expected


@pytest.mark.parametrize("gap", ["\n", "\n\n", "\n\n\n", "  \n"], ids=repr)
def test_oversized_section_keeps_the_text_right_after_its_heading(compressor, gap):
    body = "\n\n".join(f"Paragraph {i}. " + "Filler words here. " * 60 for i in range(6))
    text = f"## Limits{gap}5 retries, then stop.\n\n{body}\n\n## Next\n\nMore text."

    compressor.ingest_file(text, "limits")

    _assert_nothing_lost(compressor, "limits", text)
    first = next(n.text for n in _nodes(compressor, "limits") if "5 retries" in n.text)
    assert first.split()[:4] == ["##", "Limits", "5", "retries,"]


def _assert_exact_slices(compressor, file_id, source):
    """The nodes are consecutive parts of the source with only whitespace between them."""
    position = 0
    for node in _nodes(compressor, file_id):
        start = source.index(node.text, position)
        gap = source[position:start]
        assert not gap.strip(), f"lost before {node.node_id}: {gap!r}"
        assert gap[-1:] in {"", "\n", "\r"} or not set(gap) & {"\n", "\r"}, "indentation lost"
        assert node.text in compressor.modulate_region([node.node_id], FidelityLevel.RAW)
        position = start + len(node.text)
    assert not source[position:].strip()


CODE = "\n\n".join(
    f"    def step_{i}(self):\n        # alpha\n        for x in y:\n\n            call(x,  {i})\n"
    for i in range(60)
)
SECTIONS = "# Guide\n\n" + "\n\n".join(
    f"## Part {i}\n- item\n    - nested {i}\n\n" + "\n\n".join(["    code  line. " * 60] * i)
    for i in range(8)
)
SOURCES = {
    "code": f"class Job:\n{CODE}",
    "indented start": f"\n\n{CODE}\n\n",
    "sections": SECTIONS,
    "yaml": "".join(f"job{i}:\n  run: |\n    echo  {i}.\n    exit 0\n" for i in range(200)),
    "one line": "One sentence.  Another one!   " * 200,
    "chinese": "第一句话。  第二句话！\n　　第三句话？" * 100,
}


@pytest.mark.parametrize("strategy", ["auto", "fixed", "semantic"])
@pytest.mark.parametrize("newline", ["\n", "\r\n", "\r", " \t\n"], ids=repr)
@pytest.mark.parametrize("name", SOURCES)
@pytest.mark.asyncio
async def test_nodes_are_exact_slices_of_the_source(compressor, name, newline, strategy):
    text = SOURCES[name].replace("\n", newline)

    await compressor.ingest_file_async(text, "doc", chunking_strategy=strategy)

    _assert_exact_slices(compressor, "doc", text)


@pytest.mark.parametrize(
    "text",
    [
        json.dumps([{"id": i, "note": "alpha,  ]"} for i in range(200)], indent=4),
        "\n[" + " ,\n\n ".join(str(i) for i in range(900)) + " ]\n",
        "\r\n\r\n".join(f'  {{"id": {i},  "v": [1, {i}]}}' for i in range(200)),
        "id, name\n\n" + "\n".join(f'{i % 3}, "a,  {i}"' for i in range(400)) + "\n",
    ],
    ids=["json", "numbers", "jsonl", "csv"],
)
def test_records_are_exact_slices_of_the_source(compressor, monkeypatch, text):
    monkeypatch.setattr(src.constants, "STRUCTURED_CHUNKING_ENABLED", True)
    compressor.ingest_file(text, "doc")

    assert len(_nodes(compressor, "doc")) > 1
    _assert_exact_slices(compressor, "doc", text)


@pytest.mark.parametrize("strategy", ["auto", "fixed", "semantic"])
@pytest.mark.parametrize("newline", ["\r\n", "\r", " \t\n"], ids=repr)
@pytest.mark.asyncio
async def test_every_type_of_line_ending_separates_paragraphs(compressor, newline, strategy):
    for name in ("code", "sections"):
        text = SOURCES[name]
        await compressor.ingest_file_async(text, name, chunking_strategy=strategy)
        await compressor.ingest_file_async(
            text.replace("\n", newline), f"{name}-other", chunking_strategy=strategy
        )
        sizes = [node.metadata["tokens"] for node in _nodes(compressor, f"{name}-other")]
        assert len(sizes) > 1
        assert max(sizes) <= 768

    unix, other = _nodes(compressor, "sections"), _nodes(compressor, "sections-other")
    assert [node.text.split() for node in other] == [node.text.split() for node in unix]
    headings = [[node.metadata.get("heading_text") for node in nodes] for nodes in (unix, other)]
    assert headings[0] == headings[1]


LONG = "\n\n".join(f"## Section {i}\n\nOld secret number {i}." for i in range(8))
SHORT = "## Only\n\nNew text.\n\n## Two\n\nMore new text."


def _reingest_sync(compressor, text):
    compressor.ingest_file(text, "doc")


def _reingest_diff(compressor, text):
    compressor.diff_reingest("doc", text)


@pytest.mark.parametrize("reingest", [_reingest_sync, _reingest_diff], ids=["ingest", "diff"])
def test_reingest_leaves_nothing_of_the_old_version(compressor, reingest):
    compressor.ingest_file(LONG, "doc")
    compressor.ingest_file(LONG, "doc_n1")  # has the form of a node id of "doc"

    reingest(compressor, SHORT)

    old = [node_id for node_id, node in compressor.chunks.items() if "secret" in node.text]
    assert old == list(compressor.graphs["doc_n1"].nodes())
    assert set(compressor.chunks) == {n for g in compressor.graphs.values() for n in g.nodes()}


@pytest.mark.parametrize("failure", ["_build_similarity_edges", "_generate_skeleton"])
def test_late_failure_keeps_previous_chunks_graph_and_metadata(compressor, monkeypatch, failure):
    compressor.ingest_file(LONG, "doc", metadata={"title": "original"})
    old_graph = compressor.graphs["doc"]
    old_nodes = _nodes(compressor, "doc")
    old_summary = compressor._baseline_skeleton_cache["doc"]

    def fail(*args, **kwargs):
        raise RuntimeError("late failure")

    with monkeypatch.context() as patch:
        patch.setattr(compressor, failure, fail)
        with pytest.raises(RuntimeError, match="late failure"):
            compressor.ingest_file(SHORT, "doc", metadata={"title": "changed"})
    assert compressor.graphs["doc"] is old_graph
    assert all(compressor.chunks[n.node_id] is n for n in old_nodes)
    assert compressor.file_metadata["doc"] == {"title": "original"}
    assert compressor._generate_skeleton("doc").skeleton_text == old_summary


@pytest.mark.asyncio
async def test_diff_reuses_vectors_counts_repeated_text_and_preserves_metadata(
    compressor, monkeypatch
):
    monkeypatch.setattr(compressor, "_prepare_raw_chunks", lambda text, *_a, **_k: text.split("|"))
    calls = []
    original_encode = compressor._encode_async

    async def record(chunks):
        calls.append(list(chunks))
        return await original_encode(chunks)

    monkeypatch.setattr(compressor, "_encode_async", record)
    await compressor.ingest_file_async("alpha|alpha|bravo", "doc", metadata={"title": "original"})
    assert calls == [["alpha", "bravo"]]
    nodes = _nodes(compressor, "doc")
    assert [node.text for node in nodes] == ["alpha", "alpha", "bravo"]
    assert [node.metadata["position"] for node in nodes] == [0, 1, 2]
    np.testing.assert_array_equal(nodes[0].embedding, nodes[1].embedding)
    assert not np.shares_memory(nodes[0].embedding, nodes[1].embedding)
    assert not np.array_equal(nodes[0].embedding, nodes[2].embedding)

    calls.clear()
    same = await compressor.diff_reingest_async("doc", "alpha|alpha|bravo")
    assert same.chunks_unchanged == 3
    assert calls == []
    result = await compressor.diff_reingest_async("doc", "alpha|bravo|delta")
    assert (result.chunks_unchanged, result.chunks_updated) == (2, 1)
    assert result.chunks_added == result.chunks_removed == 0
    assert calls == [["delta"]]
    assert compressor.file_metadata["doc"] == {"title": "original"}
    assert [n.text for n in _nodes(compressor, "doc")] == ["alpha", "bravo", "delta"]


def test_managed_model_reuses_exact_vectors_across_documents(monkeypatch):
    monkeypatch.setattr(EmbeddingManager, "_instance", None)
    manager = EmbeddingManager()
    calls = []

    class Model:
        def __init__(self, name, revision=None):
            self.name = name

        def encode(self, texts, **kwargs):
            calls.append((self.name, texts))
            return np.array([[len(t), len(self.name)] for t in texts], dtype=float)

    monkeypatch.setattr("src.embeddings._sentence_transformer_cls", lambda: Model)
    compressor = SemanticCompressor(model_name="one")
    monkeypatch.setattr(compressor, "_prepare_raw_chunks", lambda text, *_a, **_k: text.split("|"))
    compressor.ingest_file("alpha|bravo", "first")
    _nodes(compressor, "first")[0].embedding[:] = 99
    compressor.ingest_file("longer|alpha", "second")
    assert calls == [("one", ["alpha", "bravo"]), ("one", ["longer"])]
    np.testing.assert_array_equal(_nodes(compressor, "second")[0].embedding, [6, 3])
    np.testing.assert_array_equal(_nodes(compressor, "second")[1].embedding, [5, 3])

    other = SemanticCompressor(model_name="second")
    other.ingest_file("alpha", "other")
    np.testing.assert_array_equal(_nodes(other, "other")[0].embedding, [5, 6])
    compressor.model = Model("alternate")
    compressor.ingest_file("alpha", "custom")
    np.testing.assert_array_equal(_nodes(compressor, "custom")[0].embedding, [5, 9])
    manager.clear_cache()
    SemanticCompressor(model_name="one").ingest_file("alpha", "after-clear")
    assert calls[-3:] == [("second", ["alpha"]), ("alternate", ["alpha"]), ("one", ["alpha"])]


def test_failed_model_output_is_not_cached(monkeypatch):
    monkeypatch.setattr(EmbeddingManager, "_instance", None)
    manager = EmbeddingManager()
    model = _KeywordEncoder()
    manager._model_cache["retry"] = model
    compressor = SemanticCompressor(model_name="retry")
    with monkeypatch.context() as broken:
        broken.setattr(model, "encode", lambda *_a, **_k: np.array([[np.nan, 0]]))
        with pytest.raises(ValueError, match="non-finite"):
            compressor.ingest_file("alpha", "doc")
    assert manager.get_cache_stats()["lru_cache"]["entries"] == 0
    compressor.ingest_file("alpha", "doc")
    assert manager.get_cache_stats()["lru_cache"]["entries"] == 1
    model.fail = True
    with pytest.raises(RuntimeError, match="encoder is down"):
        compressor.ingest_file("bravo", "doc")
    assert [node.text for node in _nodes(compressor, "doc")] == ["alpha"]


@pytest.mark.parametrize("returned", [1, 3])
def test_wrong_embedding_count_leaves_existing_graph_intact(compressor, monkeypatch, returned):
    monkeypatch.setattr(compressor, "_prepare_raw_chunks", lambda text, *_a, **_k: text.split("|"))
    compressor.ingest_file("alpha", "doc")
    monkeypatch.setattr(compressor.model, "encode", lambda *_a, **_k: np.ones((returned, 5)))
    with pytest.raises(ValueError, match="Embedding count"):
        compressor.ingest_file("alpha|bravo", "doc")
    assert [node.text for node in _nodes(compressor, "doc")] == ["alpha"]


def test_failed_reingest_keeps_the_previous_version(compressor, encoder):
    compressor.ingest_file(LONG, "doc")
    before = {node_id: node.text for node_id, node in compressor.chunks.items()}

    encoder.fail = True
    with pytest.raises(RuntimeError, match="encoder is down"):
        compressor.ingest_file(SHORT, "doc")

    assert {node_id: node.text for node_id, node in compressor.chunks.items()} == before
    assert set(compressor.graphs["doc"].nodes()) == set(before)


def test_code_reingest_leaves_nothing_of_the_old_version(encoder):
    compressor = CodeSemanticCompressor()
    compressor.ingest_code_file("def old():\n    return 1\n", "m.py", filepath="m.py")

    compressor.ingest_code_file("def new():\n    return 2\n", "m.py", filepath="m.py")

    assert set(compressor.chunks) == set(compressor.graphs["m.py"].nodes())
    assert not any("old" in node_id for node_id in compressor.chunks)


@pytest.mark.asyncio
async def test_reingest_as_another_content_type_replaces_the_document(encoder):
    adapter = CodeCompressionAdapter()
    code = "def old():\n    return 'secret'\n"

    await adapter.ingest_file_async(code, "doc", file_path="m.py")
    await adapter.ingest_file_async(SHORT, "doc")
    assert not any("secret" in str(vars(node)) for node in adapter.chunks.values())
    assert set(adapter.chunks) == set(adapter.graphs["doc"].nodes())

    await adapter.ingest_file_async(code, "doc", file_path="m.py")
    assert not any("New text" in str(vars(node)) for node in adapter.chunks.values())
    assert set(adapter.chunks) == set(adapter.graphs["doc"].nodes())


@pytest.mark.asyncio
async def test_completed_async_ingests_release_per_document_locks(compressor):
    import asyncio

    await asyncio.gather(
        *(compressor.ingest_file_async(f"alpha version {i}", "same") for i in range(6))
    )
    _assert_nothing_lost(compressor, "same", "alpha version 5")
    assert not compressor._doc_locks

    await asyncio.gather(
        *(compressor.ingest_file_async("alpha record", f"new_{i}") for i in range(8))
    )
    assert not compressor._doc_locks


@pytest.mark.parametrize("operation", ["search", "skeleton", "prune"])
@pytest.mark.asyncio
async def test_partial_legacy_vectors_keep_text_readable(
    compressor, encoder, monkeypatch, operation
):
    import json

    from src.handlers.compression_handlers import handle_prune_by_relevance

    monkeypatch.setattr(compressor, "_prepare_raw_chunks", lambda *a, **k: ["alpha", "bravo"])
    await compressor.ingest_file_async("alpha bravo", "legacy")
    first, second = _nodes(compressor, "legacy")
    first.embedding = None
    if operation == "search":
        assert compressor.search_semantic("bravo", file_id="legacy") == [second.node_id]
        assert compressor._max_dense_cosine("bravo", file_id="legacy") == pytest.approx(1)
    elif operation == "skeleton":
        skeleton = compressor._generate_skeleton("legacy", query="bravo")
        assert skeleton.total_nodes == 2
        assert first.node_id in skeleton.node_map
    else:
        monkeypatch.setattr(
            EmbeddingManager, "encode", lambda *_a: pytest.fail("used default encoder")
        )
        result = json.loads(
            await handle_prune_by_relevance(
                {"compressor": compressor}, {"doc_id": "legacy", "query": "bravo", "keep_ratio": 1}
            )
        )
        assert result["kept_node_ids"] == [second.node_id]


@pytest.mark.asyncio
async def test_prune_uses_the_document_encoder_for_code_and_text(encoder, monkeypatch):
    import json

    from src.handlers.compression_handlers import handle_prune_by_relevance

    code_encoder = _KeywordEncoder()
    code_encoder.topics = ("alpha", "bravo")
    monkeypatch.setattr(EmbeddingManager, "get_code_embedder", lambda *_a, **_k: code_encoder)
    monkeypatch.setattr(EmbeddingManager, "encode", encoder.encode)
    adapter = CodeCompressionAdapter()
    await adapter.ingest_file_async("alpha bravo", "text")
    await adapter.ingest_file_async("def alpha():\n    return 1\n", "code", file_path="alpha.py")

    for file_id in ("text", "code"):
        result = json.loads(
            await handle_prune_by_relevance(
                {"compressor": adapter}, {"doc_id": file_id, "query": "alpha", "keep_ratio": 1}
            )
        )
        assert set(result["kept_node_ids"]) == set(adapter.graphs[file_id].nodes)


@pytest.mark.asyncio
async def test_prune_explains_incompatible_restored_vectors(compressor, encoder, monkeypatch):
    import json

    from src.handlers.compression_handlers import handle_prune_by_relevance

    monkeypatch.setattr(EmbeddingManager, "encode", encoder.encode)
    await compressor.ingest_file_async("alpha", "old")
    _nodes(compressor, "old")[0].embedding = np.ones(3)
    result = json.loads(
        await handle_prune_by_relevance(
            {"compressor": compressor}, {"doc_id": "old", "query": "alpha"}
        )
    )
    assert "re-ingest" in result["error"].lower()
