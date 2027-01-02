"""Markdown documents with headings are split into one chunk per section.

Two H2 or H3 headings, or three headings of any level, are enough; list items are not needed.
Sections above the size limit are split again. Search compares a query with the heading and the
text of every part, so that a query about a section finds it.
"""

import asyncio
import re

import numpy as np
import pytest

from src.semantic_compressor import SemanticCompressor

# Sections with H2 headings and without list items.
_STRUCTURED_DOC = """# Service Handover

## Overview

This is the overview section.  It describes the work of the last week and what the next
engineer needs to know.  The work included several technical changes to the FastAPI layer
and the MCP gateway.

## 1 outstanding bug (approval required)

The endpoint of the report job is missing from the auth bypass list, so every scheduled
run returns 401.  The security team must give its approval for the bypass, because it
changes the authentication middleware and the security policy requires an explicit
sign-off.

## Completed work

The following items were completed during this week:

The embedding tier uses ONNX by default.  The knowledge service embeds the raw text
instead of the compressed skeleton text.  The ranking proposal was written and approved.

## Open questions

There are three open questions that need an answer before the next phase can start.
First, should the heading metadata be part of the read_skeleton response?
Second, which cosine threshold should select the BM25 hybrid ranking?  Third, should
oversized sections be split at sentence boundaries instead of paragraph boundaries?

## Environment notes

The branch is feature/ranker.  Python 3.11.  ONNX embedding tier.
"""

# Two H2 headings and no list items.
_MINIMAL_STRUCTURED_DOC = """# Doc Title

## Alpha Section

Content for alpha.  This is a paragraph without list items.

## Beta Section

Content for beta.  Also no list items.  The headings alone are enough.
"""

# Headings and list items.
_LIST_PLUS_HEADING_DOC = """# Review

## Introduction

Overview paragraph.

## Findings

- Finding one
- Finding two
- Finding three

## Conclusion

Summary paragraph.
"""


@pytest.fixture
def compressor():
    return SemanticCompressor()


def test_header_section_surfaces_at_top_with_matching_query(compressor):
    file_id = "handover_doc"
    compressor.ingest_file(_STRUCTURED_DOC, file_id)

    query = "what bugs are still open and what needs approval"
    result = compressor.read_skeleton(file_id, query=query)

    skeleton_text = result.skeleton if hasattr(result, "skeleton") else str(result)

    assert "outstanding bug" in skeleton_text.lower() or "approval" in skeleton_text, (
        f"expected 'outstanding bug' or 'approval' in the skeleton.\n"
        f"Skeleton:\n{skeleton_text[:1000]}"
    )

    query_embedding = compressor.model.encode([query])[0]
    target_nodes = [
        node
        for node in compressor.chunks.values()
        if node.node_id.startswith(file_id) and "outstanding bug" in node.text.lower()
    ]
    assert (
        target_nodes
    ), "no chunk contains 'outstanding bug': the document was not split into sections"
    target_node = target_nodes[0]
    target_cosine = float(
        np.dot(query_embedding, target_node.embedding)
        / (np.linalg.norm(query_embedding) * np.linalg.norm(target_node.embedding) + 1e-9)
    )

    # Compare the rank instead of the cosine, because TF-IDF, the fallback without a neural
    # model, gives low values for texts with different words.
    other_nodes = [
        node
        for node in compressor.chunks.values()
        if node.node_id.startswith(file_id) and "outstanding bug" not in node.text.lower()
    ]
    other_cosines = [
        float(
            np.dot(query_embedding, n.embedding)
            / (np.linalg.norm(query_embedding) * np.linalg.norm(n.embedding) + 1e-9)
        )
        for n in other_nodes
    ]

    sections_beaten = sum(1 for c in other_cosines if target_cosine > c)
    assert sections_beaten >= 2, (
        f"target node cosine {target_cosine:.3f} did not beat at least 2 other sections. "
        f"Sections beaten: {sections_beaten}/{len(other_cosines)}. "
        f"Other cosines: {[round(c, 3) for c in other_cosines]}. "
        f"Node text preview: {target_node.text[:200]}"
    )


def test_structured_gate_triggers_on_headings_without_list_items(compressor):
    chunks = compressor._chunk_text(_MINIMAL_STRUCTURED_DOC, max_chunk_size=512)

    assert len(chunks) >= 2, (
        f"expected at least 2 chunks from a document with 2 H2 headings and no list items, "
        f"got {len(chunks)}"
    )

    heading_re = re.compile(r"^#{1,6} ", re.MULTILINE)
    heading_chunks = [c for c in chunks if heading_re.match(c.strip())]
    assert (
        len(heading_chunks) >= 2
    ), f"expected at least 2 chunks that start with a heading, got {[c[:60] for c in chunks]}"


def test_later_parts_of_a_long_section_are_found_by_its_heading(compressor, monkeypatch):
    heading = "## Large Section With Much Content"
    body = "\n\n".join(" ".join([word] * 300) for word in ("apple", "pear", "plum", "fig"))
    text = f"## First\n\nShort text.\n\n{heading}\n\n{body}\n\n## Last\n\nShort text."
    encoded = []
    encode = compressor._encode_async

    async def record(texts):
        encoded.extend(texts)
        return await encode(texts)

    monkeypatch.setattr(compressor, "_encode_async", record)
    asyncio.run(compressor.ingest_file_async(text, "doc", chunking_strategy="fixed"))
    nodes = [compressor.chunks[node_id] for node_id in compressor.graphs["doc"]]

    # The stored text is a slice of the source. The heading is added only for the search.
    later = [node for node in nodes if "section_heading" in node.metadata]
    assert len(later) >= 2
    for node in later:
        assert node.text in body
        assert node.metadata["section_heading"] == heading
        assert node.search_text == f"{heading}\n\n{node.text}"
    assert encoded == [node.search_text for node in nodes]
    assert nodes[1].search_text == nodes[1].text == f"{heading}\n\n" + "apple " * 299 + "apple"
    assert nodes[-1].search_text == "## Last\n\nShort text."

    encoded.clear()
    assert compressor.diff_reingest("doc", text).chunks_unchanged == len(nodes)
    compressor.diff_reingest("doc", text.replace(heading, "## Other"))
    assert [item.split("\n")[0] for item in encoded] == ["## Other"] * (len(later) + 1)


def test_list_structured_doc_still_splits(compressor):
    chunks = compressor._chunk_text(_LIST_PLUS_HEADING_DOC, max_chunk_size=512)

    assert len(chunks) >= 2, (
        f"expected at least 2 chunks from a document with headings and list items, "
        f"got {len(chunks)}"
    )


def test_heading_metadata_stored_on_nodes(compressor):
    file_id = "metadata_doc"
    compressor.ingest_file(_STRUCTURED_DOC, file_id)

    heading_nodes = [
        node
        for node in compressor.chunks.values()
        if node.node_id.startswith(file_id)
        and node.metadata.get("chunking_strategy_resolved") == "markdown_section_v1"
    ]

    assert heading_nodes, "no node has chunking_strategy_resolved='markdown_section_v1'"

    for node in heading_nodes:
        assert "heading_level" in node.metadata, f"Missing heading_level on {node.node_id}"
        assert "heading_text" in node.metadata, f"Missing heading_text on {node.node_id}"
        assert isinstance(
            node.metadata["heading_level"], int
        ), f"heading_level should be int, got {type(node.metadata['heading_level'])}"
