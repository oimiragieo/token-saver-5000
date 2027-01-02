"""Alignment scores are normalized, and invalid weights are rejected."""

from types import SimpleNamespace

import pytest

from src.scar_compressor import SCAREnhancedCompressor
from src.semantic_compressor import SemanticCompressor

TEST_DOC = """
Service retries are bounded and use exponential backoff.
Errors include timeout, dependency failure, and invalid payload.
Observability includes traces, logs, and request identifiers.
"""


def test_search_with_alignment_scores_are_normalized():
    base = SemanticCompressor()
    base.ingest_file(TEST_DOC, "scar_norm_doc")

    scar = SCAREnhancedCompressor(
        base_compressor=base,
        use_learnable_compression=True,
        use_alignment_guidance=True,
    )
    results = scar.search_with_alignment(
        query="retry and timeout behavior",
        file_id="scar_norm_doc",
        top_k=3,
        alignment_weight=0.5,
    )

    assert results
    for _, score in results:
        assert 0.0 <= score <= 1.0


def test_search_with_alignment_rejects_invalid_weight():
    base = SemanticCompressor()
    base.ingest_file(TEST_DOC, "scar_weight_doc")
    scar = SCAREnhancedCompressor(
        base_compressor=base,
        use_learnable_compression=False,
        use_alignment_guidance=False,
    )

    with pytest.raises(ValueError, match="alignment_weight"):
        scar.search_with_alignment(
            query="retry behavior",
            file_id="scar_weight_doc",
            top_k=3,
            alignment_weight=1.2,
        )


@pytest.mark.parametrize("method", ["get_embedding_dimension", "get_sentence_embedding_dimension"])
def test_scar_uses_encoder_dimension(method):
    model = SimpleNamespace(**{method: lambda: 16})
    scar = SCAREnhancedCompressor(SimpleNamespace(model=model), use_alignment_guidance=False)
    assert scar.learnable_compressor.input_dim == 16
    assert scar.learnable_compressor.compressed_dim == 4


def test_alignment_module_accepts_a_batch():
    """The metrics of a batch are the means of its rows."""
    torch = pytest.importorskip("torch")
    from src.scar_compressor import SemanticAlignmentModule

    module = SemanticAlignmentModule(embedding_dim=8)
    sources, targets = torch.randn(3, 8), torch.randn(3, 8)
    with torch.no_grad():
        _, batch = module(sources, targets)
        rows = [module(source, target)[1] for source, target in zip(sources, targets, strict=True)]

    for name, value in batch.items():
        assert value == pytest.approx(sum(row[name] for row in rows) / 3, abs=1e-5), name
