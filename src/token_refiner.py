"""Removal of words with little information from text.

``TokenRefiner`` removes filler words such as articles and keeps numbers, code identifiers, quoted
text and URLs. With a query, it can score words by Marginal Information Gain instead (MIG, from
COMI, arXiv 2602.01719): the relevance to the query minus the similarity to words that are already
selected.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Words that can be removed
FILLER_WORDS = frozenset(
    {
        "the",
        "a",
        "an",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "have",
        "has",
        "had",
        "do",
        "does",
        "did",
        "will",
        "would",
        "could",
        "should",
        "may",
        "might",
        "shall",
        "can",
        "need",
        "dare",
        "basically",
        "actually",
        "essentially",
        "really",
        "very",
        "quite",
        "just",
        "simply",
        "merely",
        "rather",
        "somewhat",
        "perhaps",
        "this",
        "that",
        "these",
        "those",
        "which",
        "who",
        "whom",
        "it",
        "its",
    }
)

# Words that match one of these patterns are kept
PRESERVE_PATTERNS = [
    re.compile(r"^\d[\d,._]*$"),  # Numbers: 42, 3.14, 1,000
    re.compile(r"^[a-z_][a-z0-9_]*_\w+", re.I),  # snake_case identifiers
    re.compile(r"^[a-z]+[A-Z]"),  # camelCase identifiers
    re.compile(r'^["\']'),  # Quoted strings
    re.compile(r"^https?://"),  # URLs
    re.compile(r"^/[\w/.]"),  # File paths
    re.compile(r"^[A-Z]{2,}$"),  # Acronyms
    re.compile(r"^\$\w"),  # Variables like $HOME
    re.compile(r"^[@#]\w"),  # Tags such as @param
]


@dataclass
class RefinedResult:
    """Text before and after the removal. Tokens are words separated by spaces."""

    original_text: str
    refined_text: str
    original_tokens: int
    refined_tokens: int
    removed_count: int
    compression_ratio: float  # original / refined


@dataclass
class MIGConfig:
    """Settings of the MIG scorer.

    Attributes:
        lambda_redundancy: Weight of the similarity to selected words, 0.0 for no penalty.
        min_corpus_tokens: Has no effect.
    """

    lambda_redundancy: float = 0.5
    min_corpus_tokens: int = 10


class MIGScorer:
    """Score words by Marginal Information Gain (COMI, arXiv 2602.01719).

        MIG(t) = relevance(t, query) - lambda * max_similarity(t, selected)

    Words that match ``preserve_patterns`` get the score 1.0. Without a query or without
    scikit-learn, all other words get 0.5.
    """

    def __init__(
        self,
        config: Optional[MIGConfig] = None,
        preserve_patterns: list[re.Pattern] | None = None,
    ) -> None:
        self.config = config or MIGConfig()
        self.preserve_patterns = preserve_patterns or PRESERVE_PATTERNS

    def score_tokens_mig(
        self,
        tokens: list[str],
        query: str,
    ) -> list[tuple[str, float]]:
        """Return each token with its score from 0.0 to 1.0, in the original order."""
        if not tokens:
            return []

        forced: set[int] = set()
        for i, token in enumerate(tokens):
            stripped = token.strip(".,;:!?()[]{}\"'")
            for pattern in self.preserve_patterns:
                if stripped and pattern.match(stripped):
                    forced.add(i)
                    break

        if not query or not query.strip():
            return self._fallback_scores(tokens, forced)

        try:
            return self._score_tfidf_mig(tokens, query, forced)
        except Exception:
            return self._fallback_scores(tokens, forced)

    def _fallback_scores(self, tokens: list[str], forced: set[int]) -> list[tuple[str, float]]:
        """Return 1.0 for the ``forced`` tokens and 0.5 for the others."""
        return [(t, 1.0 if i in forced else 0.5) for i, t in enumerate(tokens)]

    def _score_tfidf_mig(
        self, tokens: list[str], query: str, forced: set[int]
    ) -> list[tuple[str, float]]:
        """Compare the tokens with the query and with each other by their TF-IDF vectors."""
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer

        n = len(tokens)

        corpus = tokens + [query]
        if len(corpus) < 2:
            return self._fallback_scores(tokens, forced)

        vectorizer = TfidfVectorizer(max_features=500, lowercase=True)
        try:
            matrix = vectorizer.fit_transform(corpus)
        except ValueError:
            # Neither the tokens nor the query contain a word of two or more characters.
            return self._fallback_scores(tokens, forced)

        # Rows have length 1, or 0 for tokens such as punctuation. Their product is the cosine
        # similarity.
        token_vecs = matrix[:n].toarray()
        relevances = token_vecs @ matrix[n].toarray().ravel()
        scores = np.full(n, -1.0)
        max_sim = np.zeros(n)
        for i in sorted(forced):
            scores[i] = 1.0
            np.maximum(max_sim, token_vecs @ token_vecs[i], out=max_sim)

        # Only the newest selected token can raise the highest similarity of the others.
        for _ in range(n - len(forced)):
            gains = relevances - self.config.lambda_redundancy * max_sim
            gains[scores >= 0] = -np.inf
            best = int(np.argmax(gains))
            scores[best] = max(0.01, min(1.0, float(gains[best]) + 0.5))
            np.maximum(max_sim, token_vecs @ token_vecs[best], out=max_sim)
        return [(tokens[i], float(scores[i])) for i in range(n)]


class TokenRefiner:
    """Remove words with little information from text.

    The scoring mode ``'heuristic'`` removes filler words. The mode ``'mig'`` uses
    :class:`MIGScorer` when ``refine`` gets a query.
    """

    def __init__(
        self,
        filler_words: frozenset[str] = FILLER_WORDS,
        preserve_patterns: list[re.Pattern] | None = None,
        scoring_mode: str = "heuristic",
        mig_config: Optional[MIGConfig] = None,
    ) -> None:
        self.filler_words = filler_words
        self.preserve_patterns = preserve_patterns or PRESERVE_PATTERNS
        self.scoring_mode = scoring_mode
        self.mig_config = mig_config
        self._mig_scorer: Optional[MIGScorer] = None
        if scoring_mode == "mig":
            self._mig_scorer = MIGScorer(
                config=mig_config,
                preserve_patterns=self.preserve_patterns,
            )

    def score_token(self, token: str) -> float:
        """Return a score from 0.0 (can be removed) to 1.0 (must be kept)."""
        stripped = token.strip(".,;:!?()[]{}\"'")
        if not stripped:
            return 0.5  # Punctuation

        lower = stripped.lower()

        for pattern in self.preserve_patterns:
            if pattern.match(stripped):
                return 1.0

        if lower in self.filler_words:
            return 0.1

        if len(stripped) <= 2:
            return 0.3

        return 0.7

    def score_tokens(self, text: str) -> list[tuple[str, float]]:
        """Return each word of the text with its score."""
        tokens = text.split()
        return [(t, self.score_token(t)) for t in tokens]

    def refine(
        self,
        text: str,
        target_ratio: float = 0.7,
        query: Optional[str] = None,
    ) -> RefinedResult:
        """Remove words with low scores from each sentence.

        The first and last word of a sentence and sentences of up to three words are kept.

        Args:
            text: Input text.
            target_ratio: Share of the words to keep at least. 1.0 returns the text unchanged.
            query: Query for the scoring mode ``'mig'``. The heuristic mode ignores it.
        """
        if not text or not text.strip() or target_ratio >= 1.0:
            token_count = len(text.split()) if text else 0
            return RefinedResult(
                original_text=text,
                refined_text=text,
                original_tokens=token_count,
                refined_tokens=token_count,
                removed_count=0,
                compression_ratio=1.0,
            )

        sentences = re.split(r"(?<=[.!?])\s+", text)
        refined_sentences = []
        total_original = 0
        total_removed = 0

        for sentence in sentences:
            tokens = sentence.split()
            if not tokens:
                continue
            total_original += len(tokens)

            if len(tokens) <= 3:
                refined_sentences.append(sentence)
                continue

            if self.scoring_mode == "mig" and self._mig_scorer is not None and query:
                scored = self._mig_scorer.score_tokens_mig(tokens, query)
            else:
                scored = [(t, self.score_token(t)) for t in tokens]

            threshold = 0.4 if self.scoring_mode == "mig" else 0.1
            removable_indices = [
                i
                for i, (_, score) in enumerate(scored)
                if score <= threshold and i != 0 and i != len(tokens) - 1
            ]

            target_keep = max(2, int(len(tokens) * target_ratio))
            to_remove = min(len(removable_indices), len(tokens) - target_keep)

            if to_remove <= 0:
                refined_sentences.append(sentence)
                continue

            removable_indices_sorted = sorted(removable_indices, key=lambda i: scored[i][1])
            remove_set = set(removable_indices_sorted[:to_remove])
            kept = [t for i, t in enumerate(tokens) if i not in remove_set]
            total_removed += to_remove
            refined_sentences.append(" ".join(kept))

        refined_text = " ".join(refined_sentences)
        refined_tokens = total_original - total_removed

        return RefinedResult(
            original_text=text,
            refined_text=refined_text,
            original_tokens=total_original,
            refined_tokens=refined_tokens,
            removed_count=total_removed,
            compression_ratio=round(total_original / max(1, refined_tokens), 2),
        )
