"""Skeletons after the client has compacted its context.

The tests cover a JSON round trip, truncated text and repeated ingestion of a document.
"""

from __future__ import annotations

import json

from src.semantic_compressor import SemanticCompressor


def _make_large_document(tokens: int = 2000) -> str:
    """Return a document that grows with the given number, with about 2.2 times as many tokens."""
    paragraphs = []
    words = [
        "The",
        "semantic",
        "compression",
        "engine",
        "builds",
        "a",
        "graph",
        "of",
        "related",
        "concepts",
        "using",
        "embeddings",
        "and",
        "PageRank",
        "to",
        "identify",
        "the",
        "most",
        "important",
        "nodes",
    ]
    for i in range(tokens // 10):
        para = " ".join(words[j % len(words)] for j in range(i, i + 20))
        paragraphs.append(para)
    return "\n\n".join(paragraphs)


class TestSkeletonSurvivesJsonRoundTrip:
    def test_skeleton_survives_json_dumps_loads(self):
        compressor = SemanticCompressor()
        doc = _make_large_document(1000)
        compressor.ingest_file(doc, "json_roundtrip_doc")

        skeleton = compressor.read_skeleton("json_roundtrip_doc")
        assert skeleton, "Skeleton should not be empty"

        serialized = json.dumps({"skeleton": skeleton})
        deserialized = json.loads(serialized)
        recovered = deserialized["skeleton"]

        assert recovered == skeleton, "Skeleton should survive JSON round-trip exactly"

    def test_skeleton_is_valid_utf8(self):
        compressor = SemanticCompressor()
        doc = _make_large_document(800)
        compressor.ingest_file(doc, "utf8_doc")
        skeleton = compressor.read_skeleton("utf8_doc")

        encoded = skeleton.encode("utf-8")
        decoded = encoded.decode("utf-8")
        assert decoded == skeleton


class TestSkeletonSurvivesTruncation:
    def test_skeleton_is_much_smaller_than_original(self):
        compressor = SemanticCompressor()
        doc = _make_large_document(2000)
        compressor.ingest_file(doc, "truncation_doc")
        skeleton = compressor.read_skeleton("truncation_doc")

        original_chars = len(doc)
        skeleton_chars = len(skeleton)
        ratio = original_chars / skeleton_chars if skeleton_chars > 0 else float("inf")

        assert ratio > 2, (
            f"Skeleton should be at least 2x smaller than original "
            f"(got {ratio:.1f}x: {original_chars} -> {skeleton_chars})"
        )

    def test_truncated_skeleton_still_has_structure(self):
        compressor = SemanticCompressor()
        doc = _make_large_document(1500)
        compressor.ingest_file(doc, "partial_doc")
        skeleton = compressor.read_skeleton("partial_doc")

        # The last 20% of the skeleton are removed.
        truncation_point = int(len(skeleton) * 0.8)
        truncated = skeleton[:truncation_point]

        assert len(truncated) > 50, "Truncated skeleton should still have content"
        assert any(
            word in truncated for word in ["semantic", "compression", "engine", "graph"]
        ), "Truncated skeleton should retain key terms"


class TestSkeletonSelfContained:
    def test_skeleton_has_no_external_urls(self):
        compressor = SemanticCompressor()
        doc = _make_large_document(1000)
        compressor.ingest_file(doc, "selfcontained_doc")
        skeleton = compressor.read_skeleton("selfcontained_doc")

        assert "http://" not in skeleton
        assert "https://" not in skeleton
        assert "file://" not in skeleton

    def test_skeleton_parseable_standalone(self):
        compressor = SemanticCompressor()
        doc = _make_large_document(1000)
        compressor.ingest_file(doc, "standalone_doc")
        skeleton = compressor.read_skeleton("standalone_doc")

        lines = [line.strip() for line in skeleton.splitlines() if line.strip()]
        assert len(lines) > 0, "Skeleton should have content lines"


class TestCompressionPreservesKeyInformation:
    def test_compression_ratio_of_long_document(self):
        """The skeleton of a long document is much shorter than the document."""
        compressor = SemanticCompressor()
        doc = _make_large_document(2000)
        result = compressor.ingest_file(doc, "long_doc")

        savings_pct = (1 - 1 / result.compression_ratio) * 100
        assert savings_pct >= 50, (
            f"Compression should save at least 50% tokens "
            f"(got {savings_pct:.1f}%, ratio={result.compression_ratio:.1f}x)"
        )

    def test_reingestion_produces_consistent_skeleton(self):
        compressor = SemanticCompressor()
        doc = _make_large_document(1000)

        compressor.ingest_file(doc, "consistency_doc_1")
        skeleton1 = compressor.read_skeleton("consistency_doc_1")

        compressor.ingest_file(doc, "consistency_doc_2")
        skeleton2 = compressor.read_skeleton("consistency_doc_2")

        # The skeletons contain different document identifiers, so only their length is compared.
        len_diff = abs(len(skeleton1) - len(skeleton2))
        max_len = max(len(skeleton1), len(skeleton2))
        assert len_diff / max_len < 0.2, (
            f"Re-ingested skeleton lengths should be within 20% "
            f"(got {len(skeleton1)} vs {len(skeleton2)})"
        )
