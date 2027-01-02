"""The estimated size of a skeleton is close to the size of the skeleton that the engine creates."""

from zlib import crc32

import numpy as np
import pytest

from src.compression_advisor import CompressionAdvisor, estimate_skeleton_tokens
from src.embeddings import EmbeddingManager
from src.savings_discover import ContextAnalyzer
from src.semantic_compressor import SemanticCompressor


def _prose(sentences: int) -> str:
    """Return varied text with about 11 tokens per sentence."""
    return " ".join(
        f"The deployment pipeline builds artifact number {i} for the staging cluster."
        for i in range(sentences)
    )


def _markdown(sections: int, sentences: int) -> str:
    return "# Guide\n\n" + "\n\n".join(
        f"## Step {i}\n\n{_prose(sentences)}" for i in range(sections)
    )


def _code(functions: int) -> str:
    return "\n\n\n".join(
        f"def handler_{i}(request, context):\n"
        f'    """Return the response for request type {i}."""\n'
        f"    limits = context.limits_for({i})\n"
        "    if request.size > limits.max_size:\n"
        f'        raise ValueError("request {i} is too large")\n'
        "    return context.render(request, limits)"
        for i in range(functions)
    )


class _UnrelatedTexts:
    """Gives two different texts a similarity of 0.2, so that each paragraph is a topic of its own.

    The engine then splits a text at its headings and by size, because this gives fewer nodes.
    """

    def encode(self, texts, **_kwargs):
        vectors = np.zeros((len(texts), 1025))
        vectors[:, 0] = 1.0
        for row, text in zip(vectors, texts, strict=True):
            row[1 + crc32(text.encode()) % 1024] = 2.0
        return vectors / np.sqrt(5)


@pytest.fixture
def engine(monkeypatch):
    monkeypatch.setattr(EmbeddingManager, "get_text_embedder", lambda *_a, **_k: _UnrelatedTexts())
    return SemanticCompressor(skeleton_ratio="auto")


DOCUMENTS = {
    "short prose": _prose(50),
    "long prose": _prose(600),
    "many short sections": _markdown(20, 4),
    "few long sections": _markdown(6, 40),
    "source code": _code(40),
    "Chinese": "\n\n".join(
        f"第{i}节说明了部署流程。{'每个服务都有自己的配置文件。' * 9}" for i in range(40)
    ),
}


@pytest.mark.parametrize("text", DOCUMENTS.values(), ids=DOCUMENTS.keys())
def test_the_estimate_is_close_to_the_skeleton_of_the_engine(engine, text):
    skeleton = engine.ingest_file(text, "doc")
    estimate = CompressionAdvisor().estimate_compression(text)

    assert estimate.estimated_compressed == pytest.approx(skeleton.skeleton_tokens, rel=0.3)
    assert estimate.best_case["ratio"] > estimate.compression_ratio > estimate.worst_case["ratio"]


def test_all_tools_use_the_same_estimate():
    text = DOCUMENTS["few long sections"]
    found = ContextAnalyzer().analyze_text(text, file_ext=".md")
    assert found.recommendation == "compress"
    assert found.estimated_compressed == (
        CompressionAdvisor().estimate_compression(text).estimated_compressed
    )


def test_a_text_with_many_short_sections_is_better_read_directly():
    """The skeleton has a line for each section, so it can be longer than the text."""
    text = _markdown(60, 1)
    estimate = CompressionAdvisor().estimate_compression(text)

    assert estimate.original_tokens > 500
    assert estimate.token_savings_pct <= 0
    assert "as-is" in estimate.reasoning
    assert ContextAnalyzer().analyze_text(text).recommendation == "direct_read"


def test_a_tiny_text_is_better_sent_unchanged():
    estimate = CompressionAdvisor().estimate_compression(_prose(8))  # About 90 tokens
    assert estimate.compression_ratio <= 1.5
    assert "as-is" in estimate.reasoning


def test_longer_documents_have_a_higher_estimate():
    """A longer document has a lower share of anchors."""
    sizes = [50, 800, 3_200, 9_500]  # About 600, 9,600, 38,000 and 114,000 tokens
    advisor = CompressionAdvisor()
    ratios = [advisor.estimate_compression(_prose(n)).compression_ratio for n in sizes]
    assert ratios == sorted(ratios)


@pytest.mark.parametrize("ratio", [0.01, 0.2, 0.8, 1.0])
def test_a_skeleton_has_at_least_one_anchor_and_at_most_all_nodes(ratio):
    assert estimate_skeleton_tokens(1, ratio) == estimate_skeleton_tokens(1, 1.0)
    assert estimate_skeleton_tokens(10, ratio) <= estimate_skeleton_tokens(10, 1.0)
