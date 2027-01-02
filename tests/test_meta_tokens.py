from __future__ import annotations

import random

import pytest

from src.meta_tokens import MetaTokenCompressor, MetaTokenEntry, MetaTokenResult
from src.token_estimation import TokenEstimator

# Replacing the long phrase saves tokens, not only words.
REPETITIVE = "\n".join(
    f"The scheduled maintenance window for the primary database cluster starts at {hour}:00."
    for hour in range(8)
)
count_tokens = TokenEstimator().count_tokens


def make_compressor(**kwargs) -> MetaTokenCompressor:
    return MetaTokenCompressor(**kwargs)


class TestFindRepeatedSubsequences:
    def test_stops_after_unique_bigrams(self):
        # The test counts hash calls, because run times vary. If no word pair repeats, no longer
        # phrase repeats.
        hashes = 0

        class Word(str):
            def __hash__(self):
                nonlocal hashes
                hashes += 1
                return super().__hash__()

        tokens = [Word(str(i)) for i in range(200)]
        assert make_compressor().find_repeated_subsequences(tokens) == {}
        assert hashes <= 8 * len(tokens)

    def test_a_limit_avoids_the_work_for_phrases_that_rank_too_low(self):
        # Every phrase of a text that occurs three times repeats, up to the maximum length.
        hashes = 0

        class Word(str):
            def __hash__(self):
                nonlocal hashes
                hashes += 1
                return super().__hash__()

        rng = random.Random(1)
        common = [f"{rng.choice('abcdefgh')} {i % 7}".split() for i in range(2000)]
        text = [Word(word) for i, pair in enumerate(common) for word in (*pair, str(i))] * 3
        compressor = make_compressor()
        found = compressor.find_repeated_subsequences(text, limit=50)
        assert hashes <= 20 * len(text)
        everything = compressor.find_repeated_subsequences(text)
        ranked = compressor.rank_by_savings(everything)
        assert compressor.rank_by_savings(found)[:50] == ranked[:50]

    @pytest.mark.parametrize("limit", [1, 3, 50])
    def test_a_limit_keeps_the_first_results_and_their_order(self, limit):
        rng = random.Random(limit)
        for _ in range(150):
            tokens = [rng.choice("abcde") for _ in range(rng.randint(0, 90))]
            tokens *= rng.randint(1, 3)
            compressor = make_compressor(min_frequency=rng.randint(1, 4))
            min_length = rng.randint(0, 4)
            everything = compressor.find_repeated_subsequences(tokens, min_length)
            found = compressor.find_repeated_subsequences(tokens, min_length, limit=limit)
            expected = compressor.rank_by_savings(everything)[:limit]
            assert compressor.rank_by_savings(found)[:limit] == expected

    def test_overlapping_matches_keep_start_positions_and_tie_order(self):
        found = make_compressor(min_frequency=3).find_repeated_subsequences(list("abababab"))
        assert list(found.items()) == [
            (tuple("ab"), [0, 2, 4, 6]),
            (tuple("ba"), [1, 3, 5]),
            (tuple("aba"), [0, 2, 4]),
            (tuple("bab"), [1, 3, 5]),
            (tuple("abab"), [0, 2, 4]),
        ]

    def test_find_repeated_returns_dict(self):
        """Each phrase is mapped to the list of its start positions."""
        c = make_compressor()
        tokens = ["the", "cat", "sat", "the", "cat", "ran"]
        result = c.find_repeated_subsequences(tokens)
        assert isinstance(result, dict)
        for key, val in result.items():
            assert isinstance(key, tuple)
            assert isinstance(val, list)

    def test_find_repeated_detects_bigram(self):
        c = make_compressor()
        tokens = ["the", "cat", "sat", "the", "cat", "ran"]
        result = c.find_repeated_subsequences(tokens)
        assert ("the", "cat") in result
        assert len(result[("the", "cat")]) >= 2

    def test_find_repeated_single_occurrence_excluded(self):
        c = make_compressor(min_frequency=2)
        tokens = ["one", "two", "three", "four"]
        result = c.find_repeated_subsequences(tokens)
        assert len(result) == 0

    def test_find_repeated_respects_min_length(self):
        c = make_compressor(min_length=3)
        tokens = ["the", "cat", "sat", "the", "cat", "ran"]
        result = c.find_repeated_subsequences(tokens, min_length=3)
        for key in result:
            assert len(key) >= 3


class TestRankBySavings:
    def test_rank_by_savings_ordering(self):
        c = make_compressor()
        # A phrase saves frequency * (length - 1) - length words.
        subsequences = {
            ("a", "b", "c", "d"): [0, 5, 10],
            ("x", "y", "z"): [0, 4, 8, 12, 16],
        }
        ranked = c.rank_by_savings(subsequences)
        assert len(ranked) == 2
        assert ranked[0][0] == ("x", "y", "z")  # 5 * 2 - 3 = 7
        assert ranked[1][0] == ("a", "b", "c", "d")  # 3 * 3 - 4 = 5

    def test_rank_by_savings_excludes_negative(self):
        c = make_compressor()
        subsequences = {
            ("a", "b"): [0, 2],  # 2 * 1 - 2 = 0
        }
        ranked = c.rank_by_savings(subsequences)
        assert len(ranked) == 0

    def test_rank_by_savings_returns_tuples(self):
        c = make_compressor()
        subsequences = {
            ("a", "b", "c"): [0, 4, 8, 12],  # 4 * 2 - 3 = 5
        }
        ranked = c.rank_by_savings(subsequences)
        assert len(ranked) == 1
        seq, freq, savings = ranked[0]
        assert seq == ("a", "b", "c")
        assert freq == 4
        assert savings == 5


class TestCompress:
    def test_tokens_are_counted_with_the_tokenizer(self):
        result = make_compressor().compress(REPETITIVE)
        assert result.original_tokens == count_tokens(REPETITIVE)
        assert result.compressed_tokens == count_tokens(result.compressed_text)
        assert result.savings_tokens == result.original_tokens - result.compressed_tokens > 0

    @pytest.mark.parametrize(
        "text",
        [
            "the cat sat the cat ran the cat jumped",
            "The user opened the page.\n" * 3 + "In the case of an error, the server logs the "
            "error in the log file of the server.",
        ],
    )
    def test_text_that_would_need_more_tokens_is_unchanged(self, text):
        """The replacement has fewer words, but a symbol such as §1 alone has two tokens."""
        result = make_compressor().compress(text)
        assert result.compressed_text == text
        assert result.dictionary == []
        assert result.original_tokens == result.compressed_tokens == count_tokens(text)
        assert (result.savings_tokens, result.compression_ratio) == (0, 1.0)

    def test_compress_finds_repeats(self):
        c = make_compressor()
        text = REPETITIVE
        result = c.compress(text)
        assert isinstance(result, MetaTokenResult)
        assert result.savings_tokens > 0

    def test_compress_empty(self):
        """An empty text is returned unchanged, with a ratio of 1.0."""
        c = make_compressor()
        result = c.compress("")
        assert result.original_text == ""
        assert result.compressed_text == ""
        assert result.savings_tokens == 0
        assert result.compression_ratio == 1.0

    def test_compress_no_repeats(self):
        c = make_compressor()
        text = "alpha beta gamma delta epsilon"
        result = c.compress(text)
        assert result.savings_tokens == 0
        assert result.compression_ratio == 1.0

    def test_compress_min_frequency(self):
        c = make_compressor(min_frequency=3)
        text = "the cat sat the cat ran"
        result = c.compress(text)
        # "the cat" occurs only twice.
        assert result.savings_tokens == 0

    def test_compress_min_length_respected(self):
        c = make_compressor(min_length=3, min_frequency=2)
        text = "the cat sat the cat ran the cat jumped"
        result = c.compress(text)
        # No phrase of three words repeats.
        assert result.savings_tokens == 0

    def test_compress_dictionary_format(self):
        """The dictionary comes first and is separated from the text by "---"."""
        c = make_compressor()
        result = c.compress(REPETITIVE)
        assert result.compressed_text.startswith("§1=")
        assert "\n---\n" in result.compressed_text

    def test_compress_savings_positive(self):
        c = make_compressor()
        result = c.compress(REPETITIVE)
        assert result.savings_tokens > 0

    def test_compress_ratio_gt_1(self):
        c = make_compressor()
        result = c.compress(REPETITIVE)
        assert result.compression_ratio > 1.0

    def test_compress_multiline(self):
        c = make_compressor()
        text = "the cat sat\nthe cat ran\nthe cat jumped"
        result = c.compress(text)
        decompressed = c.decompress(result.compressed_text)
        assert "cat" in decompressed
        assert "sat" in decompressed

    def test_compress_max_entries_limits_dictionary(self):
        c = make_compressor(max_entries=2)
        text = " ".join(
            [
                "the cat sat",
                "the dog ran",
                "the bird flew",
                "the cat sat",
                "the dog ran",
                "the bird flew",
                "the cat sat",
                "the dog ran",
                "the bird flew",
            ]
        )
        result = c.compress(text)
        assert len(result.dictionary) <= 2

    def test_compress_result_fields(self):
        c = make_compressor()
        text = "the cat sat the cat ran"
        result = c.compress(text)
        assert isinstance(result.original_text, str)
        assert isinstance(result.compressed_text, str)
        assert isinstance(result.dictionary, list)
        assert isinstance(result.original_tokens, int)
        assert isinstance(result.compressed_tokens, int)
        assert isinstance(result.savings_tokens, int)
        assert isinstance(result.compression_ratio, float)

    def test_compress_original_tokens_count(self):
        c = make_compressor()
        text = "one two three four five"
        result = c.compress(text)
        assert result.original_tokens == 5


class TestDecompress:
    def test_decompress_no_dictionary(self):
        """A text without a dictionary is returned unchanged."""
        c = make_compressor()
        text = "no separator here just plain text"
        result = c.decompress(text)
        assert result == text

    @pytest.mark.parametrize(
        "text",
        [
            "the cat sat the cat ran the cat jumped",
            "neural network training\nneural network inference\nneural network deployment",
            "the python interpreter executes the python code "
            "the python interpreter parses the python syntax "
            "the python interpreter optimizes the python bytecode",
        ],
    )
    def test_decompress_restores_the_text(self, text, monkeypatch):
        # These texts are too short to save tokens, so every replacement counts as a saving here.
        monkeypatch.setattr(
            TokenEstimator, "count_tokens", lambda _, text: 1 if text.startswith("§1=") else 2
        )
        compressor = make_compressor()
        compressed = compressor.compress(text).compressed_text
        assert compressed != text
        assert compressor.decompress(compressed) == text

    def test_decompress_empty_string(self):
        c = make_compressor()
        assert c.decompress("") == ""

    def test_decompress_no_equals_sign(self):
        """A header that is not a dictionary does not cause an error."""
        c = make_compressor()
        result = c.decompress("no-equals-here\n---\nbody text")
        assert "body text" in result


class TestMetaTokenEntry:
    def test_entry_fields(self):
        entry = MetaTokenEntry(symbol="§1", expansion=["the", "cat"], frequency=3, savings=2)
        assert entry.symbol == "§1"
        assert entry.expansion == ["the", "cat"]
        assert entry.frequency == 3
        assert entry.savings == 2
