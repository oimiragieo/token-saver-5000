from __future__ import annotations

from src.meta_tokens import MetaTokenCompressor, MetaTokenEntry, MetaTokenResult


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
    def test_compress_finds_repeats(self):
        c = make_compressor()
        text = "the cat sat the cat ran the cat jumped"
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
        text = "the cat sat the cat ran the cat jumped"
        result = c.compress(text)
        if result.savings_tokens > 0:
            assert "§1=" in result.compressed_text
            assert "---" in result.compressed_text

    def test_compress_savings_positive(self):
        c = make_compressor()
        text = "machine learning model machine learning algorithm machine learning framework"
        result = c.compress(text)
        assert result.savings_tokens > 0

    def test_compress_ratio_gt_1(self):
        c = make_compressor()
        text = "machine learning model machine learning algorithm machine learning framework"
        result = c.compress(text)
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
        """Tokens are counted as words."""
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

    def test_compress_decompress_roundtrip_simple(self):
        c = make_compressor()
        text = "the cat sat the cat ran the cat jumped"
        compressed = c.compress(text)
        decompressed = c.decompress(compressed.compressed_text)
        for word in ["cat", "sat", "ran", "jumped"]:
            assert word in decompressed

    def test_compress_decompress_roundtrip_multiline(self):
        c = make_compressor()
        text = "neural network training\nneural network inference\nneural network deployment"
        compressed = c.compress(text)
        decompressed = c.decompress(compressed.compressed_text)
        assert "neural" in decompressed
        assert "network" in decompressed

    def test_compress_decompress_roundtrip_technical(self):
        c = make_compressor()
        text = (
            "the python interpreter executes the python code "
            "the python interpreter parses the python syntax "
            "the python interpreter optimizes the python bytecode"
        )
        compressed = c.compress(text)
        decompressed = c.decompress(compressed.compressed_text)
        assert "python" in decompressed
        assert "interpreter" in decompressed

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
