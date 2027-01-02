"""Reversible shortening of repetitive text, inspired by arXiv 2506.00307.

Phrases that occur several times are replaced by symbols (§1, §2, ...) and a dictionary
is put in front of the text:

    §1=first repeated phrase | §2=second repeated phrase
    ---
    text that refers to §1 and §2

``decompress`` restores the input exactly, including indentation and blank lines. Only
words separated by single spaces form a phrase. Text that already contains the symbol
prefix, or that would not need fewer tokens, is returned unchanged.
"""

from __future__ import annotations

import heapq
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import chain

from .token_estimation import TokenEstimator

SYMBOL_PREFIX = "\u00a7"  # §  (Unicode SECTION SIGN U+00A7)


@dataclass
class MetaTokenEntry:
    """A symbol and the phrase that it replaces. ``savings`` is a number of words."""

    symbol: str
    expansion: list[str]
    frequency: int
    savings: int


@dataclass
class MetaTokenResult:
    """Output of :meth:`MetaTokenCompressor.compress`."""

    original_text: str
    compressed_text: str
    dictionary: list[MetaTokenEntry] = field(default_factory=list)
    original_tokens: int = 0
    compressed_tokens: int = 0
    savings_tokens: int = 0
    compression_ratio: float = 1.0


def _saved_words(frequency: int, length: int) -> int:
    """Return the words that a phrase saves: its occurrences shrink, but the dictionary has it."""
    return frequency * (length - 1) - length


class MetaTokenCompressor:
    """Replace repeated phrases with symbols. The input can be restored exactly.

    Args:
        min_length: Minimum number of words in a phrase.
        min_frequency: Minimum number of occurrences of a phrase.
        max_entries: Maximum number of phrases in the dictionary.
        symbol_prefix: First character of the symbols.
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

    def find_repeated_subsequences(
        self, tokens: list[str], min_length: int | None = None, limit: int | None = None
    ) -> dict[tuple[str, ...], list[int]]:
        """Return the phrases that occur at least ``self.min_frequency`` times.

        Args:
            tokens: The words of the text.
            min_length: Minimum number of words, or None for the value of the instance.
            limit: Return only the phrases that come first in :meth:`rank_by_savings`, which is
                much faster for long texts that repeat. Without it, all phrases are returned.

        Returns:
            Each phrase with the list of its start positions.
        """
        min_len = min_length if min_length is not None else self.min_length
        max_len = min(20, len(tokens) // 2 + 1)
        words = tuple(tokens)
        repeated: dict[tuple[str, ...], list[int]] = {}
        starts: dict[tuple[str, ...], list[int]] = defaultdict(list)
        positions: Iterable[int] = range(len(words) - min_len + 1)

        for length in range(min_len, max_len + 1):
            for i in positions:
                if i + length <= len(words):
                    starts[words[i : i + length]].append(i)

            # With a negative length, slices of different lengths can give the same phrase.
            if min_len < 0 and length < max_len:
                continue
            matches = {
                seq: indices
                for seq, indices in starts.items()
                if len(indices) >= self.min_frequency
            }
            if not matches:
                break  # A longer repeated phrase would start with a phrase of this length.
            starts.clear()
            if not limit:
                repeated.update(matches)
                continue

            # Phrases with equal savings keep their order, as in rank_by_savings.
            top = heapq.nlargest(
                limit,
                chain(repeated.items(), matches.items()),
                key=lambda item: _saved_words(len(item[1]), len(item[0])),
            )
            repeated = dict(top)
            lowest = 0
            if len(top) == limit:
                lowest = max(0, _saved_words(len(top[-1][1]), len(top[-1][0])))
            # A longer phrase is at most as frequent as its start, which limits its savings.
            positions = sorted(
                chain.from_iterable(
                    indices
                    for indices in matches.values()
                    if _saved_words(len(indices), max_len) > lowest
                )
            )

        return repeated

    def rank_by_savings(
        self, subsequences: dict[tuple[str, ...], list[int]]
    ) -> list[tuple[tuple[str, ...], int, int]]:
        """Sort phrases by the number of words that they save.

        Args:
            subsequences: Output of :meth:`find_repeated_subsequences`.

        Returns:
            ``(phrase, frequency, savings)``, the highest savings first. Phrases that save
            nothing are left out.
        """
        ranked = []
        for seq, indices in subsequences.items():
            freq = len(indices)
            savings = _saved_words(freq, len(seq))
            if savings > 0:
                ranked.append((seq, freq, savings))
        ranked.sort(key=lambda x: x[2], reverse=True)
        return ranked

    def compress(self, text: str) -> MetaTokenResult:
        """Replace the repeated phrases of *text* with symbols.

        Returns:
            The compressed text, or the unchanged text when it would not need fewer tokens.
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

        count_tokens = TokenEstimator().count_tokens
        original_count = count_tokens(text)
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

        ranked = self.rank_by_savings(
            self.find_repeated_subsequences(
                self._phrase_words(text), limit=max(0, self.max_entries)
            )
        )

        # A replacement can remove occurrences of the phrases that follow, so each phrase is counted
        # again.
        entries: list[MetaTokenEntry] = []
        body = text
        for seq, _freq, _savings in ranked[: self.max_entries]:
            length = len(seq)
            symbol = f"{self.symbol_prefix}{len(entries) + 1}"
            phrase = rf"(?<!\S){re.escape(' '.join(seq))}(?!\S)"
            replaced, count = re.subn(phrase, symbol, body)
            savings = _saved_words(count, length)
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
        compressed_count = count_tokens(compressed_text)
        if compressed_count >= original_count or self.decompress(compressed_text) != text:
            return unchanged

        return MetaTokenResult(
            original_text=text,
            compressed_text=compressed_text,
            dictionary=entries,
            original_tokens=original_count,
            compressed_tokens=compressed_count,
            savings_tokens=original_count - compressed_count,
            compression_ratio=round(original_count / compressed_count, 2),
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
            body = re.sub(rf"{re.escape(symbol)}(?!\d)", expansion.replace("\\", r"\\"), body)
        return body
