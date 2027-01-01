"""Estimate the quality of a compression (0.0 to 1.0) without running it.

The estimate simulates the selection of nodes and combines three values:

* Entity retention: share of the named entities that remain.
* Coverage: share of the sentences with at least one word in the compressed text.
* Relevance: share of the query words that occur in the compressed text, or the coverage without a
  query.

The estimate compares words only and uses no embedding model. ``auto_select_profile()`` in
``compression_profiles.py`` uses it to choose the profile with the strongest compression that
reaches the quality a caller asks for.
"""

from __future__ import annotations

import re
from typing import Optional

from src.constants import (
    COMPRESSION_PROFILES,
    QUALITY_COVERAGE_WEIGHT,
    QUALITY_ENTITY_WEIGHT,
    QUALITY_RELEVANCE_WEIGHT,
)


class QualityPredictor:
    """Predict how much information a compression profile keeps."""

    def extract_entities(self, text: str) -> list[str]:
        """Return capitalized words as an approximation of the named entities in a text.

        The first word of each sentence is left out, because it is always capitalized. Each entity
        is returned once, in order of appearance.
        """
        if not text:
            return []

        words = text.split()
        entities: list[str] = []
        seen: set[str] = set()

        sentence_starters: set[int] = {0}
        for i, word in enumerate(words[:-1]):
            stripped = word.rstrip()
            if stripped and stripped[-1] in ".!?":
                sentence_starters.add(i + 1)

        for i, word in enumerate(words):
            if i in sentence_starters:
                continue
            clean = word.strip(".,;:!?()[]{}\"'")
            if clean and clean[0].isupper() and clean not in seen:
                entities.append(clean)
                seen.add(clean)

        return entities

    @staticmethod
    def _words(text: str) -> list[str]:
        """Return the words of a text in lowercase without the punctuation around them."""
        words = (word.strip(".,;:!?()[]{}\"'") for word in text.lower().split())
        return [word for word in words if word]

    def compute_entity_retention(self, entities: list[str], compressed: str) -> float:
        """Return the share (0.0 to 1.0) of the entities that the compressed text contains.

        The result is 1.0 when ``entities`` is empty.
        """
        if not entities:
            return 1.0
        found = sum(1 for e in entities if e in compressed)
        return found / len(entities)

    def compute_coverage(self, sentences: list[str], compressed: str) -> float:
        """Return the share (0.0 to 1.0) of the sentences that the compressed text covers.

        A sentence is covered when at least one of its words with three or more characters is a word
        of the compressed text. A sentence without such words counts as covered.
        """
        if not sentences:
            return 1.0
        if not compressed:
            return 0.0

        compressed_words = set(self._words(compressed))
        covered = 0
        for sentence in sentences:
            words = self._words(sentence)
            meaningful = [w for w in words if len(w) >= 3]
            if not meaningful:
                covered += 1
                continue
            if any(w in compressed_words for w in meaningful):
                covered += 1

        return covered / len(sentences)

    def simulate_compression(self, text: str, profile_name: str) -> str:
        """Return the sentences that a compression with the given profile would probably keep.

        The score of a sentence increases with its number of words, up to 20, and with its share of
        capitalized words. The ``skeleton_ratio`` of the profile sets the share of the sentences
        that are kept, in their original order.

        Args:
            text: Original text.
            profile_name: Key of ``COMPRESSION_PROFILES``. An unknown name selects "balanced".
        """
        if not text or not text.strip():
            return ""

        profile_spec = COMPRESSION_PROFILES.get(
            profile_name, COMPRESSION_PROFILES.get("balanced", {})
        )
        ratio = float(profile_spec.get("skeleton_ratio", 0.25))

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if not sentences:
            return text

        def _score(sentence: str) -> float:
            words = sentence.split()
            if not words:
                return 0.0
            length_score = min(1.0, len(words) / 20.0)
            uppercase = sum(1 for w in words[1:] if w and w[0].isupper())
            entity_density = uppercase / len(words)
            return length_score + entity_density

        scored = sorted(enumerate(sentences), key=lambda x: _score(x[1]), reverse=True)
        keep_n = max(1, round(len(sentences) * ratio))
        kept_indices = sorted(i for i, _ in scored[:keep_n])
        return " ".join(sentences[i] for i in kept_indices)

    def predict_quality(
        self,
        original: str,
        compressed: str,
        query: Optional[str] = None,
    ) -> float:
        """Return the estimated quality (0.0 to 1.0) of a compressed text.

        The score is the weighted sum of these values:

        - Entity retention, with the weight ``QUALITY_ENTITY_WEIGHT``.
        - Coverage, with the weight ``QUALITY_COVERAGE_WEIGHT``.
        - Relevance, with the weight ``QUALITY_RELEVANCE_WEIGHT``. Without a query, the coverage is
          used in its place.
        """
        if not original or not original.strip():
            return 1.0

        entities = self.extract_entities(original)
        entity_score = self.compute_entity_retention(entities, compressed)

        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", original) if s.strip()]
        coverage_score = self.compute_coverage(sentences, compressed)

        if query and compressed:
            query_words = set(self._words(query))
            comp_words = set(self._words(compressed))
            if query_words:
                relevance_score = len(query_words & comp_words) / len(query_words)
            else:
                relevance_score = coverage_score
        else:
            relevance_score = coverage_score

        score = (
            QUALITY_ENTITY_WEIGHT * entity_score
            + QUALITY_COVERAGE_WEIGHT * coverage_score
            + QUALITY_RELEVANCE_WEIGHT * relevance_score
        )
        return max(0.0, min(1.0, score))

    def predict_all_profiles(self, text: str, query: Optional[str] = None) -> dict[str, float]:
        """Return the estimated quality (0.0 to 1.0) for each profile name."""
        results: dict[str, float] = {}
        for profile_name in COMPRESSION_PROFILES:
            simulated = self.simulate_compression(text, profile_name)
            results[profile_name] = self.predict_quality(text, simulated, query)
        return results
