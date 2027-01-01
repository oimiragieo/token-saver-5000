"""The estimated compression ratio is positive for every skeleton ratio.

A value below 1.0 means that the result is longer than the document.
"""

from __future__ import annotations

import pytest

from src.compression_advisor import CompressionAdvisor

_TXT = "Semantic compression keeps the important nodes and drops the rest. " * 8


@pytest.mark.parametrize("skeleton_ratio", [0.4, 0.5, 0.8, 0.95, 1.0])
def test_estimate_ratio_stays_positive_for_high_skeleton_ratio(skeleton_ratio):
    est = CompressionAdvisor().estimate_compression(_TXT, skeleton_ratio=skeleton_ratio)
    assert est.compression_ratio > 0  # a ratio of zero would cause a division by zero
    assert est.estimated_compressed > 0


def test_estimate_designed_band_boost_preserved():
    a = CompressionAdvisor()
    # Between 0.05 and 0.2, a lower skeleton ratio gives a higher estimate.
    r_low = a.estimate_compression(_TXT, skeleton_ratio=0.05).compression_ratio
    r_center = a.estimate_compression(_TXT, skeleton_ratio=0.2).compression_ratio
    assert r_low > r_center > 0


def test_medium_doc_never_predicts_expansion():
    """A document that compresses is never estimated to grow."""
    a = CompressionAdvisor()

    def _sized_prose(sentences: int) -> str:
        return " ".join(
            f"The deployment pipeline builds artifact number {i} for the staging cluster."
            for i in range(sentences)
        )

    for sentences in (50, 200, 500):  # about 600, 2,400 and 6,000 tokens
        est = a.estimate_compression(_sized_prose(sentences))
        assert (
            est.compression_ratio >= 1.0
        ), f"{sentences}-sentence doc predicts expansion: {est.compression_ratio:.2f}x"
        assert est.estimated_compressed <= est.original_tokens
