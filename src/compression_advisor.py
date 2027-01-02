"""Estimate the size of a skeleton before a document is ingested.

The text is split into nodes in the same way as by the engine, because the size of a skeleton
depends on the number of nodes. The estimate needs no embeddings.
"""

from collections.abc import Callable
from dataclasses import dataclass
from statistics import fmean
from typing import Any

import tiktoken

from .cache_economics import (
    ExplainAnalyzeTrace,
    ProviderCacheProfile,
    compute_crossover_hit_rate,
    compute_tier_preserving_max_ratio,
    get_provider_cache_profile,
)
from .constants import DEFAULT_CHUNK_SIZE
from .metrics import compute_cost_savings
from .semantic_compressor_types import compute_adaptive_ratio
from .text_chunking import SENTENCE_END_RE, split_at_headings
from .token_estimation import encode_document_text

# Number of tokens in the parts of a skeleton, measured with the documentation, the source code and
# the configuration files of this repository. The line of an anchor has two identifiers, its
# importance, a summary and up to three entities. The line of a hidden node has an identifier and
# the start of its text.
_HEADER_TOKENS = 55
_ANCHOR_TOKENS = 31
_HIDDEN_NODE_TOKENS = 12
_SUMMARY_CHARS = 150
_HIDDEN_NODE_CHARS = 50
_TYPICAL_SUMMARY_TOKENS = 34

# The advice for a shorter text is to send it unchanged.
SMALL_TEXT_TOKENS = 200


def estimate_skeleton_tokens(
    nodes: int,
    skeleton_ratio: float,
    summary_tokens: float = _TYPICAL_SUMMARY_TOKENS,
    hidden_node_tokens: float = _TYPICAL_SUMMARY_TOKENS / 3,
) -> int:
    """Estimate the size of a skeleton from the number of nodes and the share of anchors.

    The other arguments are the average sizes of a summary and of the text of a hidden node.
    """
    anchors = min(nodes, max(1, int(nodes * skeleton_ratio)))
    return int(
        _HEADER_TOKENS
        + anchors * (_ANCHOR_TOKENS + summary_tokens)
        + (nodes - anchors) * (_HIDDEN_NODE_TOKENS + hidden_node_tokens)
    )


def estimate_skeleton(
    text: str, skeleton_ratio: float | str, count_tokens: Callable[[str], int]
) -> tuple[int, int]:
    """Return the number of nodes of a text and the estimated size of its skeleton in tokens.

    A summary is the first sentence of a node.
    """
    chunks = split_at_headings(text, DEFAULT_CHUNK_SIZE, count_tokens)
    if not chunks:
        return 0, _HEADER_TOKENS
    if skeleton_ratio == "auto":
        skeleton_ratio = compute_adaptive_ratio(len(text.split()))
    summaries = [SENTENCE_END_RE.split(chunk.strip(), maxsplit=1)[0] for chunk in chunks]
    return len(chunks), estimate_skeleton_tokens(
        len(chunks),
        float(skeleton_ratio),
        fmean(count_tokens(summary[:_SUMMARY_CHARS]) for summary in summaries),
        fmean(count_tokens(summary[:_HIDDEN_NODE_CHARS]) for summary in summaries),
    )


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
        self, text: str, skeleton_ratio: float | str = "auto", model: str | None = None
    ) -> CompressionEstimate:
        """Estimate the result of compressing a document.

        Args:
            text: The document text to analyze
            skeleton_ratio: Fraction of the nodes that the skeleton shows as anchors. "auto" depends
                on the length of the text, as in the engine
            model: Optional model whose prices are used for ``cost_telemetry``

        Returns:
            CompressionEstimate with the estimated size and the reasoning
        """
        original_tokens = self._count_tokens(text)
        nodes, estimated_compressed = estimate_skeleton(text, skeleton_ratio, self._count_tokens)

        def ratio(compressed_tokens: int) -> float:
            return original_tokens / compressed_tokens

        def savings_pct(compressed_tokens: int) -> float:
            return (1 - compressed_tokens / original_tokens) * 100 if original_tokens else 0.0

        if original_tokens < SMALL_TEXT_TOKENS or estimated_compressed >= original_tokens:
            confidence = "high" if original_tokens < SMALL_TEXT_TOKENS else "medium"
            reasoning = (
                f"The text has {original_tokens:,} tokens, and its skeleton about "
                f"{estimated_compressed:,}. Send the text as-is."
            )
        else:
            confidence = "medium"
            reasoning = (
                f"The text has {original_tokens:,} tokens in about {nodes:,} nodes. The skeleton "
                "shows a summary of the most important nodes and one line for each other node."
            )

        def case(factor: float, scenario: str) -> dict[str, Any]:
            tokens = int(estimated_compressed * factor)
            return {
                "compressed_tokens": tokens,
                "ratio": ratio(tokens),
                "savings_pct": savings_pct(tokens),
                "scenario": scenario,
            }

        return CompressionEstimate(
            original_tokens=original_tokens,
            estimated_compressed=estimated_compressed,
            compression_ratio=ratio(estimated_compressed),
            token_savings_pct=savings_pct(estimated_compressed),
            confidence=confidence,
            reasoning=reasoning,
            best_case=case(0.75, "Short summaries and few key entities"),
            worst_case=case(1.25, "Long summaries or a long file_id"),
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

    def _count_tokens(self, text: str) -> int:
        return len(encode_document_text(self.encoder, text))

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

        if estimate.original_tokens < SMALL_TEXT_TOKENS or estimate.token_savings_pct <= 0:
            lines.append("Recommendation: The document is too small for compression.")
            lines.append("   Send the text unchanged, or combine several small documents.")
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
        skeleton_ratio: float | str = "auto",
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

        if doc_tokens < SMALL_TEXT_TOKENS or r_est <= 1.0:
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


def estimate_compression_size(text: str, skeleton_ratio: float | str = "auto") -> dict[str, Any]:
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
