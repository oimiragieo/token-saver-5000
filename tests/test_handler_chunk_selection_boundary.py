"""The handlers select the chunks of exactly one document.

Node ids start with the document id, and one document id can start with another:
"report-large_n0" starts with "report". The handlers must use ``_node_belongs_to_file``, as the
compressor does. Otherwise the text or the heading of another document would be used.
"""

from __future__ import annotations

from src.handlers.compression_handlers import chunks_for_file


class _Node:
    def __init__(self, text: str):
        self.text = text
        self.metadata: dict = {}


def _corpus() -> dict[str, _Node]:
    """Return the chunks of two documents, where the first id is a prefix of the second."""
    return {
        "doc_n0": _Node("SHORT doc heading"),
        "doc_n1": _Node("short body"),
        "doc-large_n0": _Node("LONG doc heading"),
        "doc-large_n1": _Node("long body"),
        "doc-large_n2": _Node("more long body"),
    }


class TestPrefixSiblingIsolation:
    def test_the_shorter_id_does_not_capture_its_prefix_sibling(self):
        selected = chunks_for_file(_corpus(), "doc")
        assert [nid for nid, _ in selected] == ["doc_n0", "doc_n1"]

    def test_the_longer_id_still_gets_its_own_chunks(self):
        selected = chunks_for_file(_corpus(), "doc-large")
        assert [nid for nid, _ in selected] == [
            "doc-large_n0",
            "doc-large_n1",
            "doc-large_n2",
        ]

    def test_reconstructed_text_carries_no_sibling_content(self):
        """The combined text contains nothing of the other document."""
        text = "\n\n".join(node.text for _, node in chunks_for_file(_corpus(), "doc"))
        assert "LONG doc heading" not in text
        assert "SHORT doc heading" in text


class TestCodeNodeIdsAlsoIsolate:
    """Code nodes use `{file_id}::{symbol}`, not `{file_id}_n{i}`."""

    def test_code_node_format_respects_the_boundary(self):
        corpus = {
            "main.py::run": _Node("def run"),
            "main.py.bak::run": _Node("def run backup"),
        }
        selected = chunks_for_file(corpus, "main.py")
        assert [nid for nid, _ in selected] == ["main.py::run"]


class TestOrdering:
    def test_selection_is_sorted_for_deterministic_reconstruction(self):
        """The chunks keep the order of the document, on which the heading heuristic depends."""
        shuffled = {
            "doc_n1": _Node("second"),
            "doc_n0": _Node("first"),
        }
        assert [nid for nid, _ in chunks_for_file(shuffled, "doc")] == ["doc_n0", "doc_n1"]


class TestEmptyAndMissing:
    def test_unknown_file_id_returns_empty_not_everything(self):
        assert chunks_for_file(_corpus(), "nonexistent") == []

    def test_empty_corpus_is_safe(self):
        assert chunks_for_file({}, "doc") == []
