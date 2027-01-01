"""The estimated ratio follows the number of nodes that the engine keeps.

compute_adaptive_ratio keeps 80% of the nodes below 8k tokens, 50% below 32k, 20% below 100k
and 10% above. The estimate must not exceed what these values allow.
"""

from src.compression_advisor import CompressionAdvisor


def _prose(sentences: int) -> str:
    """Return varied text with about 11 tokens per sentence."""
    return " ".join(
        f"The deployment pipeline builds artifact number {i} for the staging cluster."
        for i in range(sentences)
    )


class TestEstimateMirrorsAdaptiveCurve:
    def setup_method(self):
        self.advisor = CompressionAdvisor()

    def test_tiny_doc_estimates_no_compression(self):
        """Below 200 tokens a skeleton saves nothing, so the advice is to send the text as it is."""
        est = self.advisor.estimate_compression(_prose(8))  # About 90 tokens
        assert est.compression_ratio <= 1.5
        assert "as-is" in est.reasoning

    def test_sub_8k_doc_estimate_is_conservative_not_7x(self):
        """Most nodes of a document below 8k tokens are kept, so the estimate is low."""
        est = self.advisor.estimate_compression(_prose(50))  # About 600 tokens
        assert (
            est.compression_ratio < 2.5
        ), f"the estimate for a document below 8k tokens is too high: {est.compression_ratio:.2f}x"
        assert est.confidence == "low"
        assert "80%" in est.reasoning

    def test_band_estimates_are_monotonic_nondecreasing(self):
        """The estimate does not decrease for longer documents."""
        sizes = [50, 800, 3_200, 9_500]  # About 600, 9,600, 38,000 and 114,000 tokens
        ratios = [self.advisor.estimate_compression(_prose(n)).compression_ratio for n in sizes]
        assert ratios == sorted(ratios), f"non-monotonic estimate curve: {ratios}"

    def test_largest_band_stays_below_measured_ceiling_plus_margin(self):
        """Above 100,000 tokens the estimate is between 5x and 12x."""
        est = self.advisor.estimate_compression(_prose(9_500))  # About 114,000 tokens
        assert 5.0 <= est.compression_ratio <= 12.0
