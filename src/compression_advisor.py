"""Estimate the compressed size of a document before it is compressed.

The estimate uses the size of the document and repeated text. It needs no embeddings.
"""

import re
from typing import Any
from dataclasses import dataclass

import tiktoken

from .cache_economics import (
    ExplainAnalyzeTrace,
    ProviderCacheProfile,
    compute_crossover_hit_rate,
    compute_tier_preserving_max_ratio,
    get_provider_cache_profile,
)
from .metrics import compute_cost_savings
from .token_estimation import encode_document_text


@dataclass
class CompressionEstimate:
    """Estimated result of a compression."""

    original_tokens: int
    estimated_compressed: int
    compression_ratio: float
    token_savings_pct: float
    confidence: str  # "high", "medium", "low"
    reasoning: str
    best_case: dict[str, Any]
    worst_case: dict[str, Any]
    cost_telemetry: dict[str, Any] | None = None


class CompressionAdvisor:
    """Estimates the result of a compression and recommends whether to compress.

    Example:
        >>> advisor = CompressionAdvisor()
        >>> estimate = advisor.estimate_compression(text)
        >>> print(f"Estimated: {estimate.compression_ratio:.1f}x")
    """

    def __init__(self, encoding_name: str = "cl100k_base"):
        """Create an advisor that counts tokens with the given tiktoken encoding."""
        self.encoder = tiktoken.get_encoding(encoding_name)

    def estimate_compression(
        self, text: str, skeleton_ratio: float = 0.2, model: str | None = None
    ) -> CompressionEstimate:
        """Estimate the result of compressing a document.

        Args:
            text: The document text to analyze
            skeleton_ratio: Fraction of the nodes that the skeleton shows as anchors
            model: Optional model whose prices are used for ``cost_telemetry``

        Returns:
            CompressionEstimate with the estimated size and the reasoning
        """
        original_tokens = len(encode_document_text(self.encoder, text))

        redundancy_score = self._estimate_redundancy(text)

        # The size bands are those of compute_adaptive_ratio. The ratios are at the low end,
        # because results within a band vary with the redundancy of the text.
        if original_tokens < 200:
            base_ratio = 1.0
            confidence = "high"
            reasoning = (
                f"Very small document ({original_tokens} tokens). The fixed overhead of the "
                "skeleton usually cancels the savings. Send the text as-is."
            )
        elif original_tokens < 8_000:
            base_ratio = 1.2 + (redundancy_score * 0.8)
            confidence = "low"
            reasoning = (
                f"Small document ({original_tokens} tokens). The skeleton keeps about 80% of "
                "the nodes at this size, so expect small savings. Redundant text can compress "
                "more than estimated."
            )
        elif original_tokens < 32_000:
            base_ratio = 2.0 + (redundancy_score * 1.0)
            confidence = "medium"
            reasoning = (
                f"Medium document ({original_tokens:,} tokens). The skeleton keeps about 50% "
                f"of the nodes at this size. Estimate: {2.0 + (redundancy_score * 1.0):.1f}x. "
                "Redundant text can compress more than estimated."
            )
        elif original_tokens < 100_000:
            base_ratio = 4.0 + (redundancy_score * 2.0)
            confidence = "medium"
            reasoning = (
                f"Large document ({original_tokens:,} tokens). The skeleton keeps about 20% of "
                "the nodes at this size."
            )
        else:
            base_ratio = 6.0 + (redundancy_score * 4.0)
            confidence = "medium"
            reasoning = (
                f"Very large document ({original_tokens:,} tokens). The skeleton keeps about "
                f"10% of the nodes at this size. Estimate: "
                f"{6.0 + (redundancy_score * 4.0):.1f}x with a skeleton ratio of "
                f"{skeleton_ratio * 100:.0f}%."
            )

        # A low skeleton ratio increases the estimate. A high one does not reduce it, because
        # hidden nodes are shortened whatever the number of anchors.
        ratio_adjustment = max(1.0, min(2.0, 1.0 + (0.2 - skeleton_ratio) * 5))
        adjusted_ratio = base_ratio * ratio_adjustment

        estimated_compressed = int(original_tokens / adjusted_ratio)

        # The structure of the skeleton sets a lower limit for its size.
        min_size = max(30, int(original_tokens * 0.05))
        estimated_compressed = max(estimated_compressed, min_size)

        def savings_pct(compressed_tokens: int) -> float:
            return (1 - compressed_tokens / original_tokens) * 100 if original_tokens else 0.0

        token_savings_pct = savings_pct(estimated_compressed)

        best_ratio = adjusted_ratio * 1.3
        worst_ratio = adjusted_ratio * 0.7

        best_case = {
            "compressed_tokens": max(min_size, int(original_tokens / best_ratio)),
            "ratio": best_ratio,
            "savings_pct": savings_pct(max(min_size, int(original_tokens / best_ratio))),
            "scenario": "High redundancy and clear structure",
        }

        worst_case = {
            "compressed_tokens": max(min_size, int(original_tokens / worst_ratio)),
            "ratio": worst_ratio,
            "savings_pct": savings_pct(max(min_size, int(original_tokens / worst_ratio))),
            "scenario": "Low redundancy and weak structure",
        }

        return CompressionEstimate(
            original_tokens=original_tokens,
            estimated_compressed=estimated_compressed,
            compression_ratio=adjusted_ratio,
            token_savings_pct=token_savings_pct,
            confidence=confidence,
            reasoning=reasoning,
            best_case=best_case,
            worst_case=worst_case,
            cost_telemetry=(
                compute_cost_savings(
                    original_tokens=original_tokens,
                    compressed_tokens=estimated_compressed,
                    model=model,
                ).to_dict()
                if model
                else None
            ),
        )

    def _estimate_redundancy(self, text: str) -> float:
        """Estimate the redundancy from 0.0 to 1.0 by repeated phrases and words."""
        words = text.lower().split()
        if len(words) < 10:
            return 0.0

        trigrams = [" ".join(words[i : i + 3]) for i in range(len(words) - 2)]
        unique_trigrams = len(set(trigrams))
        total_trigrams = len(trigrams)
        repetition_rate = 1 - (unique_trigrams / max(total_trigrams, 1))

        sentences = re.split(r"[.!?]+", text)
        if len(sentences) < 3:
            return repetition_rate

        # The first and last sentences share many words if the text stays on one topic.
        start_text = " ".join(sentences[:5]).lower()
        end_text = " ".join(sentences[-5:]).lower()

        start_words = set(start_text.split())
        end_words = set(end_text.split())
        if not start_words or not end_words:
            return repetition_rate

        overlap = len(start_words & end_words) / len(start_words | end_words)

        redundancy = (repetition_rate * 0.7) + (overlap * 0.3)
        return min(redundancy, 1.0)

    def _estimate_structure(self, text: str) -> float:
        """Estimate the structure from 0.0 to 1.0 by headers, paragraphs, lists and sentences."""
        score = 0.0

        header_patterns = [
            r"^#{1,6}\s+",  # Markdown header
            r"^[A-Z][A-Za-z\s]+:$",  # Title followed by a colon
            r"^\d+\.\s+[A-Z]",  # Numbered section
        ]
        header_count = sum(
            len(re.findall(pattern, text, re.MULTILINE)) for pattern in header_patterns
        )
        if header_count > 0:
            score += 0.3

        paragraphs = text.split("\n\n")
        if len(paragraphs) >= 3:
            score += 0.2

        list_markers = len(re.findall(r"^[ \t]*[-*•]\s+", text, re.MULTILINE))
        if list_markers > 0:
            score += 0.2

        # A similar length of all sentences indicates edited text.
        sentences = re.split(r"[.!?]+", text)
        if len(sentences) >= 5:
            sentence_lengths = [len(s.split()) for s in sentences if s.strip()]
            if sentence_lengths:
                avg_len = sum(sentence_lengths) / len(sentence_lengths)
                variance = sum((x - avg_len) ** 2 for x in sentence_lengths) / len(sentence_lengths)
                if variance < 100:
                    score += 0.3

        return min(score, 1.0)

    def format_estimate(self, estimate: CompressionEstimate) -> str:
        """Format an estimate as text with several lines."""
        lines = [
            "[COMPRESSION ESTIMATE]",
            "-" * 60,
            f"Original tokens:        {estimate.original_tokens:,}",
            f"Estimated compressed:   {estimate.estimated_compressed:,} tokens",
            f"Compression ratio:      {estimate.compression_ratio:.1f}×",
            f"Token savings:          {estimate.token_savings_pct:.1f}%",
            f"Confidence:             {estimate.confidence.upper()}",
            "",
            "[REASONING]",
            f"   {estimate.reasoning}",
            "",
            "[BEST CASE]",
            f"   Compressed: {estimate.best_case['compressed_tokens']:,} tokens "
            f"({estimate.best_case['ratio']:.1f}×, {estimate.best_case['savings_pct']:.1f}% savings)",
            f"   {estimate.best_case['scenario']}",
            "",
            "[WORST CASE]",
            f"   Compressed: {estimate.worst_case['compressed_tokens']:,} tokens "
            f"({estimate.worst_case['ratio']:.1f}×, {estimate.worst_case['savings_pct']:.1f}% savings)",
            f"   {estimate.worst_case['scenario']}",
            "-" * 60,
        ]

        if estimate.original_tokens < 100:
            lines.append("Recommendation: Document may be too small for effective compression.")
            lines.append("   Consider larger documents, or combine several small ones.")
        elif estimate.token_savings_pct > 80:
            lines.append("Recommendation: Very good candidate for compression.")
            lines.append(
                f"   Expected to save ~{int(estimate.original_tokens - estimate.estimated_compressed):,} tokens."
            )
        else:
            lines.append("Recommendation: Good candidate for compression.")
            lines.append(
                f"   Expected to save ~{int(estimate.original_tokens - estimate.estimated_compressed):,} tokens."
            )

        return "\n".join(lines)

    def advise_with_cache_economics(
        self,
        text: str,
        profile: ProviderCacheProfile | str = "anthropic_sonnet_4_6",
        expected_hit_rate: float = 0.5,
        skeleton_ratio: float = 0.2,
    ) -> ExplainAnalyzeTrace:
        """Recommend whether to compress a text that the provider can also keep in its cache.

        Compression can cost more than it saves: a cached prefix is cheaper to read, and a
        compressed prefix can become too short for the cache.
        """
        prof = (
            profile
            if isinstance(profile, ProviderCacheProfile)
            else get_provider_cache_profile(profile)
        )
        if not text or not text.strip():
            return ExplainAnalyzeTrace(
                decision="abstain",
                reason="The document is empty.",
                recommended_ratio=1.0,
                crossover_hit_rate=1.0,
                tier_preserving_max_ratio=1,
                estimated_net_savings_pct=0.0,
            )
        estimate = self.estimate_compression(text, skeleton_ratio=skeleton_ratio)
        doc_tokens = estimate.original_tokens
        r_est = max(1.0, estimate.compression_ratio)
        tier_tokens = prof.persistent_tier_tokens
        r_max_safe = compute_tier_preserving_max_ratio(doc_tokens, tier_tokens)

        if doc_tokens < 200 or r_est <= 1.0:
            return ExplainAnalyzeTrace(
                decision="abstain",
                reason=f"The document ({doc_tokens} tokens) is too small to save tokens.",
                recommended_ratio=1.0,
                crossover_hit_rate=1.0,
                tier_preserving_max_ratio=r_max_safe,
                estimated_net_savings_pct=0.0,
            )

        if doc_tokens < tier_tokens:
            return ExplainAnalyzeTrace(
                decision="compress",
                reason=(
                    f"Compression at {r_est:.2f}x is recommended. The document ({doc_tokens} "
                    f"tokens) is too short for the provider cache ({tier_tokens} tokens), so the "
                    f"cache hit rate does not matter."
                ),
                recommended_ratio=round(r_est, 4),
                crossover_hit_rate=1.0,
                tier_preserving_max_ratio=r_max_safe,
                estimated_net_savings_pct=round(100.0 * (1.0 - 1.0 / r_est), 2),
            )

        if (doc_tokens / r_est) < tier_tokens:
            if r_max_safe <= 1:
                crossover = compute_crossover_hit_rate(
                    r_est, prof.cache_write_mult, prof.cache_read_mult
                )
                return ExplainAnalyzeTrace(
                    decision="abstain",
                    reason=(
                        f"Compressing {doc_tokens} tokens at {r_est:.2f}x would shorten the prefix "
                        f"to less than the minimum for caching ({tier_tokens} tokens)."
                    ),
                    recommended_ratio=1.0,
                    crossover_hit_rate=round(crossover, 4),
                    tier_preserving_max_ratio=r_max_safe,
                    estimated_net_savings_pct=0.0,
                )
            recommended_ratio = float(r_max_safe)
            crossover = compute_crossover_hit_rate(
                recommended_ratio, prof.cache_write_mult, prof.cache_read_mult
            )
            if expected_hit_rate >= crossover:
                return ExplainAnalyzeTrace(
                    decision="abstain",
                    reason=(
                        f"The expected cache hit rate ({expected_hit_rate:.2f}) is at least the "
                        f"break-even rate ({crossover:.2f}), so the uncompressed prefix is cheaper."
                    ),
                    recommended_ratio=1.0,
                    crossover_hit_rate=round(crossover, 4),
                    tier_preserving_max_ratio=r_max_safe,
                    estimated_net_savings_pct=0.0,
                )
            net_savings = self._compute_cache_adjusted_savings_pct(
                recommended_ratio,
                prof.cache_write_mult,
                prof.cache_read_mult,
                expected_hit_rate,
            )
            return ExplainAnalyzeTrace(
                decision="cap",
                reason=(
                    f"The ratio was limited from {r_est:.2f}x to {recommended_ratio:.1f}x to keep "
                    f"the prefix above the minimum for caching ({tier_tokens} tokens)."
                ),
                recommended_ratio=recommended_ratio,
                crossover_hit_rate=round(crossover, 4),
                tier_preserving_max_ratio=r_max_safe,
                estimated_net_savings_pct=net_savings,
            )

        crossover = compute_crossover_hit_rate(r_est, prof.cache_write_mult, prof.cache_read_mult)
        if expected_hit_rate >= crossover:
            return ExplainAnalyzeTrace(
                decision="abstain",
                reason=(
                    f"The expected cache hit rate ({expected_hit_rate:.2f}) is at least the "
                    f"break-even rate ({crossover:.2f}), so the uncompressed prefix is cheaper."
                ),
                recommended_ratio=1.0,
                crossover_hit_rate=round(crossover, 4),
                tier_preserving_max_ratio=r_max_safe,
                estimated_net_savings_pct=0.0,
            )

        net_savings = self._compute_cache_adjusted_savings_pct(
            r_est, prof.cache_write_mult, prof.cache_read_mult, expected_hit_rate
        )
        return ExplainAnalyzeTrace(
            decision="compress",
            reason=(
                f"Compression at {r_est:.2f}x is recommended "
                f"(maximum ratio for caching: {r_max_safe}x, break-even hit rate: {crossover:.2f})."
            ),
            recommended_ratio=round(r_est, 4),
            crossover_hit_rate=round(crossover, 4),
            tier_preserving_max_ratio=r_max_safe,
            estimated_net_savings_pct=net_savings,
        )

    @staticmethod
    def _compute_cache_adjusted_savings_pct(
        ratio: float, alpha: float, beta: float, hit_rate: float
    ) -> float:
        denom = max(1e-9, alpha * (1.0 - hit_rate) + beta * hit_rate)
        return round(100.0 * (1.0 - (1.0 / ratio) / denom), 2)


def estimate_compression_size(text: str, skeleton_ratio: float = 0.2) -> dict[str, Any]:
    """Estimate the compression of a text and return the estimate as a dictionary."""
    advisor = CompressionAdvisor()
    est = advisor.estimate_compression(text, skeleton_ratio)

    return {
        "original_tokens": est.original_tokens,
        "estimated_compressed": est.estimated_compressed,
        "compression_ratio": est.compression_ratio,
        "token_savings_pct": est.token_savings_pct,
        "confidence": est.confidence,
        "reasoning": est.reasoning,
        "best_case": est.best_case,
        "worst_case": est.worst_case,
    }
