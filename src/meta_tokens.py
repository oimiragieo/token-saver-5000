"""Reversible shortening of repetitive text, inspired by arXiv 2506.00307.

Phrases that occur several times are replaced by symbols (§1, §2, ...) and a dictionary
is put in front of the text:

    §1=first repeated phrase | §2=second repeated phrase
    ---
    text that refers to §1 and §2

``decompress`` restores the input exactly, including indentation and blank lines. Only
words separated by single spaces form a phrase. Text that already contains the symbol
prefix is returned unchanged.
"""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field

SYMBOL_PREFIX = "\u00a7"  # §  (Unicode SECTION SIGN U+00A7)


@dataclass
class MetaTokenEntry:
    """A single meta-token dictionary entry."""

    symbol: str
    expansion: list[str]
    frequency: int
    savings: int


@dataclass
class MetaTokenResult:
    """Result of a meta-token compression pass."""

    original_text: str
    compressed_text: str
    dictionary: list[MetaTokenEntry] = field(default_factory=list)
    original_tokens: int = 0
    compressed_tokens: int = 0
    savings_tokens: int = 0
    compression_ratio: float = 1.0


class MetaTokenCompressor:
    """Lossless meta-token compressor for repetitive text.

    Args:
        min_length: Minimum n-gram length to consider (default 2).
        min_frequency: Minimum occurrence count for substitution (default 2).
        max_entries: Maximum dictionary entries (default 50).
        symbol_prefix: Prefix for meta-token symbols (default '§').
    """

    def __init__(
        self,
        min_length: int = 2,
        min_frequency: int = 2,
        max_entries: int = 50,
        symbol_prefix: str = SYMBOL_PREFIX,
    ) -> None:
        self.min_length = min_length
        self.min_frequency = min_frequency
        self.max_entries = max_entries
        self.symbol_prefix = symbol_prefix

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def find_repeated_subsequences(
        self, tokens: list[str], min_length: int | None = None
    ) -> dict[tuple[str, ...], list[int]]:
        """Find repeated token n-grams using a sliding window.

        Args:
            tokens: List of string tokens to scan.
            min_length: Minimum n-gram length (overrides instance default).

        Returns:
            Dict mapping ``tuple[str, ...]`` -> list of start indices.
            Only entries with at least ``self.min_frequency`` occurrences.
        """
        min_len = min_length if min_length is not None else self.min_length
        max_len = min(20, len(tokens) // 2 + 1)
        words = tuple(tokens)
        repeated: dict[tuple[str, ...], list[int]] = {}
        starts: dict[tuple[str, ...], list[int]] = defaultdict(list)

        for length in range(min_len, max_len + 1):
            for i in range(len(words) - length + 1):
                starts[words[i : i + length]].append(i)

            # Legacy negative slice bounds can produce the same key at different lengths.
            if min_len < 0 and length < max_len:
                continue
            matches = {
                seq: indices
                for seq, indices in starts.items()
                if len(indices) >= self.min_frequency
            }
            if not matches:
                break  # A longer match would have a matching prefix of this length.
            repeated.update(matches)
            starts.clear()

        return repeated

    def rank_by_savings(
        self, subsequences: dict[tuple[str, ...], list[int]]
    ) -> list[tuple[tuple[str, ...], int, int]]:
        """Rank subsequences by net token savings.

        Net savings = frequency * (length - 1) - length
        where ``length`` is the dictionary overhead (expansion tokens only;
        the symbol token itself replaces each occurrence so its cost is already
        accounted for in the ``freq * 1`` replacement cost).

        Args:
            subsequences: Output of :meth:`find_repeated_subsequences`.

        Returns:
            List of ``(seq_tuple, frequency, savings)`` sorted descending by savings.
            Entries with ``savings <= 0`` are excluded.
        """
        ranked = []
        for seq, indices in subsequences.items():
            freq = len(indices)
            length = len(seq)
            savings = freq * (length - 1) - length
            if savings > 0:
                ranked.append((seq, freq, savings))
        ranked.sort(key=lambda x: x[2], reverse=True)
        return ranked

    def compress(self, text: str) -> MetaTokenResult:
        """Compress *text* by replacing repeated subsequences with meta-tokens.

        Args:
            text: Input text (may contain newlines).

        Returns:
            :class:`MetaTokenResult` with original, compressed text, and stats.
        """
        if not text or not text.strip():
            return MetaTokenResult(
                original_text=text,
                compressed_text=text,
                dictionary=[],
                original_tokens=0,
                compressed_tokens=0,
                savings_tokens=0,
                compression_ratio=1.0,
            )

        original_count = len(text.split())
        unchanged = MetaTokenResult(
            original_text=text,
            compressed_text=text,
            dictionary=[],
            original_tokens=original_count,
            compressed_tokens=original_count,
            savings_tokens=0,
            compression_ratio=1.0,
        )
        if self.symbol_prefix in text:
            return unchanged

        ranked = self.rank_by_savings(self.find_repeated_subsequences(self._phrase_words(text)))

        # Replace greedily. A later phrase may contain the symbol of an earlier one.
        entries: list[MetaTokenEntry] = []
        body = text
        for seq, _freq, _savings in ranked[: self.max_entries]:
            length = len(seq)
            symbol = f"{self.symbol_prefix}{len(entries) + 1}"
            phrase = rf"(?<!\S){re.escape(' '.join(seq))}(?!\S)"
            replaced, count = re.subn(phrase, symbol, body)
            savings = count * (length - 1) - length
            if count >= self.min_frequency and savings > 0:
                entries.append(
                    MetaTokenEntry(
                        symbol=symbol, expansion=list(seq), frequency=count, savings=savings
                    )
                )
                body = replaced
        if not entries:
            return unchanged

        header = " | ".join(f"{e.symbol}={' '.join(e.expansion)}" for e in entries)
        compressed_text = f"{header}\n---\n{body}"
        if self.decompress(compressed_text) != text:
            return unchanged

        # The symbols in the dictionary itself are not counted, only the phrases.
        compressed_count = len(body.split()) + sum(len(e.expansion) for e in entries)
        return MetaTokenResult(
            original_text=text,
            compressed_text=compressed_text,
            dictionary=entries,
            original_tokens=original_count,
            compressed_tokens=max(1, compressed_count),
            savings_tokens=max(0, original_count - compressed_count),
            compression_ratio=round(original_count / max(1, compressed_count), 2),
        )

    def _phrase_words(self, text: str) -> list[str]:
        """Return the words of *text* with a unique break where a phrase cannot continue."""
        words: list[str] = []
        end = None
        for index, match in enumerate(re.finditer(r"\S+", text)):
            word = match.group()
            # A dictionary entry ends at " | ".
            if (end is not None and text[end : match.start()] != " ") or word == "|":
                words.append(f"\n{index}")
            if word != "|":
                words.append(word)
            end = match.end()
        return words

    def decompress(self, compressed_text: str) -> str:
        """Restore the input of :meth:`compress`.

        Args:
            compressed_text: Output of :meth:`compress`.

        Returns:
            The original text. Text without a dictionary is returned unchanged.
        """
        header, separator, body = compressed_text.partition("\n---\n")
        if not separator or not header.startswith(f"{self.symbol_prefix}1="):
            return compressed_text

        expansions = []
        for number, entry in enumerate(header.split(" | "), start=1):
            symbol, equals, expansion = entry.partition("=")
            if not equals or symbol != f"{self.symbol_prefix}{number}":
                return compressed_text
            expansions.append((symbol, expansion))

        for symbol, expansion in reversed(expansions):
            body = re.sub(rf"{re.escape(symbol)}(?!\d)", lambda _: expansion, body)
        return body
