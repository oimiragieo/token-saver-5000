"""The ingest_context response contains the estimate of the compression advisor.

It includes the estimated size, the reasoning and the confidence, and a note if the document is
too small to compress. The header of a skeleton explains once how to expand hidden nodes.
"""

from __future__ import annotations

import json
from unittest.mock import AsyncMock, Mock, patch

import pytest

from src.handlers import compression_handlers as ch
import src.handlers.compression_handlers_ingest as ch_ingest
from src.semantic_compressor import SemanticCompressor

# The headings give one node per section. Plain paragraphs would be combined into one node and
# there would be no hidden nodes.
_MULTI_NODE_DOC = "# System Overview\n\n" + "\n\n".join(
    f"## {topic}\n\n"
    + " ".join(
        f"Sentence {k} about the {topic} subsystem behavior and design rationale "
        f"unique to {topic} number {k}."
        for k in range(20)
    )
    for topic in ("Authentication", "Billing", "Resilience", "Caching", "Webhooks")
)


def _make_context():
    compressor = Mock()
    compressor.graphs = {}
    compressor.chunks = {}
    compressor.file_metadata = {}
    resource_manager = Mock()
    resource_manager.check_document_size_async = AsyncMock(return_value=(True, ""))
    resource_manager.register_document_async = AsyncMock()
    version_manager = Mock()
    version_manager.add_version_async = AsyncMock()
    persistence = Mock()
    persistence.save_document.return_value = True
    persistence.save_file_sync_metadata.return_value = True
    sync_manager = Mock()
    sync_manager.export_metadata.return_value = []
    context = {
        "compressor": compressor,
        "persistence": persistence,
        "resource_manager": resource_manager,
        "sync_manager": sync_manager,
        "version_manager": version_manager,
        "retrieval_history": {},
    }
    return context, compressor


def _make_skeleton(total_tokens: int, skeleton_tokens: int) -> Mock:
    sk = Mock()
    sk.total_nodes = 5
    sk.total_tokens = total_tokens
    sk.skeleton_tokens = skeleton_tokens
    sk.compression_ratio = (total_tokens / skeleton_tokens) if skeleton_tokens else 1.0
    sk.skeleton_text = "Mock skeleton"
    return sk


def _make_estimate(
    *, ratio=1.1, compressed=190, confidence="low", reasoning="Overhead dominates."
) -> Mock:
    est = Mock()
    est.compression_ratio = ratio
    est.original_tokens = 200
    est.estimated_compressed = compressed
    est.confidence = confidence
    est.reasoning = reasoning
    return est


@pytest.mark.asyncio
async def test_ingest_surfaces_reasoning_confidence_and_estimated_compressed():
    context, compressor = _make_context()
    compressor.ingest_file_async = AsyncMock(return_value=_make_skeleton(1000, 100))
    args = {"text": "x" * 4000, "file_id": "wc_estimate"}
    with (
        patch.object(ch_ingest, "CompressionAdvisor") as MockAdvisor,
        patch.object(ch_ingest, "validate_file_id"),
    ):
        MockAdvisor.return_value.estimate_compression.return_value = _make_estimate(
            ratio=9.5, compressed=105, confidence="high", reasoning="Large structured doc."
        )
        result = await ch.handle_ingest(context, args)
    data = json.loads(result)
    assert data["estimate"]["reasoning"] == "Large structured doc."
    assert data["estimate"]["confidence"] == "high"
    assert data["estimate"]["estimated_compressed"] == 105
    assert data["note"] is None  # no note, because the savings are high


@pytest.mark.asyncio
async def test_ingest_small_doc_returns_note():
    """A result that is longer than the document is explained by a note."""
    context, compressor = _make_context()
    # The skeleton is longer than the document.
    compressor.ingest_file_async = AsyncMock(return_value=_make_skeleton(60, 90))
    args = {"text": "Small snippet that is over twenty characters long.", "file_id": "wc_small"}
    with (
        patch.object(ch_ingest, "CompressionAdvisor") as MockAdvisor,
        patch.object(ch_ingest, "validate_file_id"),
    ):
        MockAdvisor.return_value.estimate_compression.return_value = _make_estimate()
        result = await ch.handle_ingest(context, args)
    data = json.loads(result)
    assert data["note"] is not None
    assert "too small" in data["note"].lower()
    assert data["token_savings_percent"] <= 0


def test_hidden_boilerplate_hoisted_to_header_once():
    """Hidden nodes show their identifier, and only the header explains how to expand them."""
    compressor = SemanticCompressor(skeleton_ratio=0.2)
    compressor.ingest_file(_MULTI_NODE_DOC, "wc_hidden_doc")
    skeleton = compressor._generate_skeleton("wc_hidden_doc")
    text = skeleton.skeleton_text

    hidden_node_lines = [
        ln for ln in text.splitlines() if ln.lstrip().startswith("[") and "[HIDDEN]" in ln
    ]
    assert hidden_node_lines, f"expected hidden nodes at aggressive ratio:\n{text}"
    assert text.count("Detail hidden (use modulate_region to expand)") == 0
    for ln in hidden_node_lines:
        assert "[HIDDEN]" in ln
        assert ln.lstrip().startswith("[")  # the identifier for modulate_region
    assert "modulate_region" in text
    assert "Skeleton-Version: 2" in text
