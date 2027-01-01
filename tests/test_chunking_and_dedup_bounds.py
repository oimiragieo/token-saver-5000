"""Limits of chunking and deduplication for unusual documents.

- Dense CJK text without spaces or ASCII punctuation is split into several chunks.
- The search for duplicates within a document compares at most ``_MAX_DEDUP_NODES`` nodes, so
  that its quadratic cost stays bounded.
- Minified JavaScript on one line is split at balanced braces.
- Go and Rust signatures with generics are never split within a line.
- JSON leaf types survive splitting, and blank text is not detected as structured.

No test loads an embedding model.
"""

from __future__ import annotations

import time

import numpy as np

from src.code_compressor import CodeSemanticCompressor
from src.intra_doc_dedup import collapse_redundant_nodes, find_intra_duplicates
from src.semantic_compressor import SemanticCompressor
from src.semantic_compressor_types import CompressorState
from src.structured_content import detect_structured_content, split_json_records

# ---------------------------------------------------------------------------
# Long CJK text without spaces is split into several chunks
# ---------------------------------------------------------------------------

_CJK_SENTENCE = "这是一个关于人工智能系统设计与实现的详细技术说明文档。"
_CJK_CORE = _CJK_SENTENCE[:-1]  # strip the trailing full-width period for substring counting


def _bare_semantic_compressor() -> SemanticCompressor:
    c = object.__new__(SemanticCompressor)
    CompressorState.__init__(c)
    # Deterministic, whitespace-independent token proxy (CJK has no spaces, so
    # the real _count_tokens's word-count fallback would misreport a single
    # dense blob as "1 token" -- character count scales correctly instead).
    c._count_tokens = lambda t: len(t)
    return c


def test_dense_cjk_oversized_paragraph_splits_into_multiple_chunks():
    c = _bare_semantic_compressor()
    text = _CJK_SENTENCE * 40  # one dense "paragraph": no \n\n, no ASCII punctuation
    chunks = c._chunk_text(text, max_chunk_size=200, strategy="fixed")
    assert len(chunks) > 1, "dense CJK oversized paragraph collapsed into one mega-chunk"
    joined = "".join(chunks)
    assert "�" not in joined  # zero U+FFFD replacement chars (no corruption)
    assert joined.count(_CJK_CORE) == 40  # every repetition survives intact


def test_dense_cjk_semantic_strategy_also_splits():
    """The "semantic" strategy splits such text as well.

    The embeddings are random, because only the limit on the chunk size matters here.
    """

    class _StubModel:
        def encode(self, texts):
            rng = np.random.RandomState(0)
            return rng.rand(len(texts), 8)

    c = _bare_semantic_compressor()
    c.model = _StubModel()
    c.model_name = None
    text = _CJK_SENTENCE * 40
    chunks = c._chunk_text(text, max_chunk_size=200, strategy="semantic")
    assert len(chunks) > 1
    joined = "".join(chunks)
    assert "�" not in joined
    assert joined.count(_CJK_CORE) == 40


def test_ascii_oversized_paragraph_splits_at_sentences():
    """ASCII text is split at the end of sentences."""
    c = _bare_semantic_compressor()
    sentence = "The deployment pipeline builds one artifact for the staging cluster. "
    text = sentence * 40
    chunks = c._chunk_text(text, max_chunk_size=200, strategy="fixed")
    assert len(chunks) > 1
    joined = " ".join(chunks)
    assert joined.count("staging cluster") == 40


# ---------------------------------------------------------------------------
# Duplicates within a document
# ---------------------------------------------------------------------------


def test_find_intra_duplicates_respects_max_nodes_cap():
    emb = np.array([1.0, 0.0, 0.0])
    nodes = {f"n{i}": {"text": f"t{i}", "embedding": emb.copy()} for i in range(5)}
    dupes = find_intra_duplicates(nodes, threshold=0.9, max_nodes=3)
    involved = {d["node_a"] for d in dupes} | {d["node_b"] for d in dupes}
    assert involved <= {"n0", "n1", "n2"}
    assert "n3" not in involved
    assert "n4" not in involved


def test_intra_dedup_bounded_time_on_large_near_duplicate_corpus():
    """A large document of similar chunks, above the default limit of 1000, finishes quickly."""
    n = 2500
    rng = np.random.RandomState(0)
    base = rng.rand(8)
    nodes = {
        f"n{i}": {
            "text": f"repeated line {i}",
            "embedding": base + rng.normal(scale=1e-4, size=8),
        }
        for i in range(n)
    }
    t0 = time.perf_counter()
    dupes = find_intra_duplicates(nodes, threshold=0.9)
    elapsed = time.perf_counter() - t0
    assert isinstance(dupes, list)
    assert elapsed < 8.0, f"find_intra_duplicates took {elapsed:.2f}s for N={n} -- cap not applied"

    # Combining the duplicates finishes as well and keeps at least one node.
    collapsed = collapse_redundant_nodes(nodes, threshold=0.9)
    assert isinstance(collapsed, dict)
    assert len(collapsed) >= 1


# ---------------------------------------------------------------------------
# Minified JavaScript in a single line with many functions
# ---------------------------------------------------------------------------


def test_minified_single_line_js_multiple_functions_bounded():
    cc = object.__new__(CodeSemanticCompressor)
    n_funcs = 500
    funcs = [f"function f{i}(a,b){{if(a){{return a+b}}return b-a}}" for i in range(n_funcs)]
    code = "".join(funcs)  # single line, zero whitespace between functions
    assert "\n" not in code
    assert len(code) > 20_000

    t0 = time.perf_counter()
    chunks = cc.chunk_javascript_code(code, "min.js")
    elapsed = time.perf_counter() - t0
    assert elapsed < 5.0, f"chunk_javascript_code took {elapsed:.2f}s on a single-line blob"
    assert len(chunks) > 1
    names = {ch.name for ch in chunks}
    assert "f0" in names
    assert f"f{n_funcs - 1}" in names
    for ch in chunks:
        assert ch.code.count("{") == ch.code.count("}"), f"unbalanced/truncated: {ch.code!r}"


# ---------------------------------------------------------------------------
# Generics in Rust and Go. Both languages are chunked by line.
# ---------------------------------------------------------------------------


def test_rust_generic_signature_never_bisected_mid_line():
    sig_line = "fn foo<T: Clone + Send>(x: T) -> T { x }"
    lines = [f"// line {i}" for i in range(49)] + [sig_line] + [f"// tail {i}" for i in range(10)]
    code = "\n".join(lines)  # sig_line is the last line of the first chunk of 50 lines

    cc = object.__new__(CodeSemanticCompressor)
    chunks = cc._chunk_by_lines(code, "f.rs", lines_per_chunk=50)
    assert len(chunks) >= 2

    reconstructed = "\n".join(ch.code for ch in chunks)
    assert reconstructed == code  # byte-identical round trip

    hits = [ch for ch in chunks if sig_line in ch.code]
    assert len(hits) == 1, "generic signature line split across chunk boundary"
    assert hits[0].code.count("<T: Clone + Send>") == 1


def test_go_generic_signature_never_bisected_mid_line():
    sig_line = "func Map[T, U any](s []T, f func(T) U) []U { return nil }"
    lines = [f"// line {i}" for i in range(20)] + [sig_line] + [f"// tail {i}" for i in range(20)]
    code = "\n".join(lines)

    cc = object.__new__(CodeSemanticCompressor)
    chunks = cc._chunk_by_lines(code, "f.go", lines_per_chunk=50)
    reconstructed = "\n".join(ch.code for ch in chunks)
    assert reconstructed == code
    hits = [ch for ch in chunks if sig_line in ch.code]
    assert len(hits) == 1
    assert hits[0].code.count("[T, U any]") == 1


# ---------------------------------------------------------------------------
# Case #5 -- JSON leaf-type ambiguity ("007" string vs bare 7, null, 1e10)
# must survive byte-identical (span-preserving split, never reserialized).
# ---------------------------------------------------------------------------


def test_split_json_records_preserves_ambiguous_leaf_types_byte_identical():
    text = '[{"code": "007", "n": 7, "id": null, "big": 1e10, "flag": true}, {"code": "008"}]'
    out = split_json_records(text)
    assert out == [
        '{"code": "007", "n": 7, "id": null, "big": 1e10, "flag": true}',
        '{"code": "008"}',
    ]
    assert '"007"' in out[0]  # string leaf stays quoted (not coerced to int 7)
    assert '"n": 7' in out[0]  # numeric leaf stays bare
    assert '"id": null' in out[0]
    assert '"big": 1e10' in out[0]  # scientific notation not reformatted


# ---------------------------------------------------------------------------
# Blank text in the detector for structured content
# ---------------------------------------------------------------------------


def test_detect_structured_content_whitespace_variants_return_none():
    for blob in ("", "   ", "\n\n\t  \n", "\r\n \r\n", "\t\t\t"):
        assert detect_structured_content(blob) is None


# ---------------------------------------------------------------------------
# Checks with a real embedding model. They are slow, so pytest does not collect them.
# ---------------------------------------------------------------------------


def manual_case6_needle_in_long_table_survives_at_any_position():  # pragma: no cover
    """A relevant table row is found at the start, in the middle and at the end."""
    from src.semantic_compressor import SemanticCompressor

    def _table(needle_at: int, n_rows: int = 120) -> str:
        rows = []
        for i in range(n_rows):
            if i == needle_at:
                rows.append(
                    "| {} | quetzalcoatl-anomaly-9471 | the unique query-relevant marker row |".format(
                        i
                    )
                )
            else:
                rows.append(f"| {i} | filler-{i} | ordinary boilerplate content for row {i} |")
        return "| idx | key | value |\n|---|---|---|\n" + "\n".join(rows)

    query = "quetzalcoatl-anomaly-9471 unique query-relevant marker"
    for position_name, idx in (("start", 2), ("middle", 60), ("end", 117)):
        c = SemanticCompressor()
        file_id = f"needle_{position_name}"
        c.ingest_file(_table(idx), file_id)
        ranked = c.search_semantic_with_scores(query, file_id=file_id, top_k=3)
        assert ranked, f"no results for needle at {position_name}"
        top_node_id = ranked[0][0]
        top_text = c.chunks[top_node_id].text
        assert (
            "quetzalcoatl-anomaly-9471" in top_text
        ), f"the row at position={position_name} (row {idx}) did not rank first"


def manual_case12_fact_at_midpoint_vs_boundary_recall_parity():  # pragma: no cover
    """A fact in the middle of a document of 15,000 to 20,000 tokens ranks first."""
    from src.semantic_compressor import SemanticCompressor

    def _doc(fact_at_fraction: float, n_sections: int = 40) -> str:
        sections = []
        fact_idx = int(n_sections * fact_at_fraction)
        for i in range(n_sections):
            body = " ".join(
                f"Sentence {k} of section {i} discusses routine operational detail {k}."
                for k in range(40)
            )
            if i == fact_idx:
                body += " The secret launch code is glimmerfax-77219-omega."
            sections.append(f"## Section {i}\n\n{body}")
        return "# Long Document\n\n" + "\n\n".join(sections)

    query = "What is the secret launch code?"
    for label, frac in (("midpoint", 0.5), ("boundary", 0.98)):
        c = SemanticCompressor()
        file_id = f"longctx_{label}"
        c.ingest_file(_doc(frac), file_id)
        ranked = c.search_semantic_with_scores(query, file_id=file_id, top_k=3)
        assert ranked, f"no results for fact at {label}"
        top_node_id = ranked[0][0]
        assert (
            "glimmerfax-77219-omega" in c.chunks[top_node_id].text
        ), f"fact at {label} did not rank first"
