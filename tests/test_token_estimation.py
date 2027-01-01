"""TokenEstimator.

- ``count_tokens``: tokens of tiktoken cl100k_base, or a quarter of the characters without tiktoken
- ``estimate_fast``: a quarter of the characters
- ``estimate_json``: half of the characters
- ``count_bytes``: size in UTF-8
- ``estimate_all``: all of these values
"""

import pytest
from unittest.mock import patch


from src.token_estimation import TokenEstimator


@pytest.fixture
def estimator():
    return TokenEstimator()


def test_fast_estimate_uses_len_div_4(estimator):
    text = "A" * 100
    result = estimator.estimate_fast(text)
    assert result == 100 // 4


def test_fast_estimate_on_short_text(estimator):
    assert estimator.estimate_fast("hi") == 0
    assert estimator.estimate_fast("hey!") == 1


def test_fast_estimate_on_empty_string(estimator):
    assert estimator.estimate_fast("") == 0


def test_json_estimate_uses_len_div_2(estimator):
    text = "B" * 200
    result = estimator.estimate_json(text)
    assert result == 200 // 2


def test_json_estimate_on_empty_string(estimator):
    assert estimator.estimate_json("") == 0


def test_byte_count_is_exact(estimator):
    text = "Hello"
    assert estimator.count_bytes(text) == len("Hello".encode("utf-8"))


def test_byte_count_on_empty_string(estimator):
    assert estimator.count_bytes("") == 0


def test_unicode_content_byte_difference(estimator):
    """Characters that are not ASCII need more than one byte."""
    text = "\u00e9\u00e0\u00fc"  # Three letters with accents, 2 bytes each in UTF-8
    char_len = len(text)
    byte_len = estimator.count_bytes(text)
    assert byte_len > char_len


def test_ascii_bytes_equal_char_count(estimator):
    text = "hello world 123"
    assert estimator.count_bytes(text) == len(text)


def test_accurate_count_is_positive_for_nonempty(estimator):
    result = estimator.count_tokens("Hello, world!")
    assert isinstance(result, int)
    assert result > 0


def test_accurate_count_zero_for_empty(estimator):
    assert estimator.count_tokens("") == 0


def test_accurate_count_matches_tiktoken():
    tiktoken = pytest.importorskip("tiktoken")
    enc = tiktoken.get_encoding("cl100k_base")
    est = TokenEstimator()
    text = "The quick brown fox jumps over the lazy dog."
    expected = len(enc.encode(text))
    assert est.count_tokens(text) == expected


def test_fallback_when_tiktoken_unavailable():
    """Without tiktoken, the estimate is a quarter of the number of characters."""
    with patch.dict("sys.modules", {"tiktoken": None}):
        est = TokenEstimator()
        text = "A" * 80
        result = est.count_tokens(text)
        assert result == 80 // 4


def test_estimate_all_returns_dict(estimator):
    result = estimator.estimate_all("some text")
    assert isinstance(result, dict)


def test_estimate_all_has_required_keys(estimator):
    result = estimator.estimate_all("some text")
    assert "accurate" in result
    assert "estimated" in result
    assert "json_estimated" in result
    assert "bytes" in result


def test_empty_string_returns_zeros(estimator):
    result = estimator.estimate_all("")
    assert result["estimated"] == 0
    assert result["json_estimated"] == 0
    assert result["bytes"] == 0
    assert result["accurate"] == 0


def test_estimate_all_values_are_non_negative(estimator):
    result = estimator.estimate_all("Hello there!")
    for key, value in result.items():
        assert value >= 0, f"estimate_all[{key!r}] is negative"


def test_estimate_all_json_estimate_gte_fast_estimate(estimator):
    """JSON needs more tokens per character, so the estimate for JSON is higher."""
    text = "word " * 50
    result = estimator.estimate_all(text)
    assert result["json_estimated"] >= result["estimated"]


def test_code_content_estimation(estimator):
    code = """
def fibonacci(n: int) -> int:
    if n <= 1:
        return n
    return fibonacci(n - 1) + fibonacci(n - 2)
"""
    result = estimator.estimate_all(code)
    assert result["bytes"] > 0
    assert result["estimated"] > 0
    assert result["json_estimated"] > 0


def test_code_content_byte_count_matches_utf8(estimator):
    code = "def foo(): pass\n"
    assert estimator.count_bytes(code) == len(code.encode("utf-8"))


def test_bytes_field_matches_count_bytes(estimator):
    text = "Testing consistency 123"
    result = estimator.estimate_all(text)
    assert result["bytes"] == estimator.count_bytes(text)


def test_estimated_field_matches_estimate_fast(estimator):
    text = "Testing fast estimate consistency"
    result = estimator.estimate_all(text)
    assert result["estimated"] == estimator.estimate_fast(text)


def test_json_estimated_field_matches_estimate_json(estimator):
    text = "Testing json estimate consistency"
    result = estimator.estimate_all(text)
    assert result["json_estimated"] == estimator.estimate_json(text)


@pytest.mark.parametrize(
    "counter", ["estimator", "advisor", "history", "extractive", "afm", "cache", "semantic"]
)
def test_literal_tokenizer_markers_are_ordinary_document_text(counter, estimator):
    from types import SimpleNamespace
    import tiktoken
    from src.afm import TokenCounter
    from src.cache_economics import OPENAI_GPT5, bill_prefix_turn
    from src.compression_advisor import CompressionAdvisor
    from src.extractive_baseline import ExtractiveCompressor
    from src.history_compaction import _count_tokens
    from src.semantic_compressor import SemanticCompressor

    text = "Show <|endoftext|> and <|fim_prefix|> as examples."
    encoding = tiktoken.get_encoding("cl100k_base")
    expected = len(encoding.encode(text, disallowed_special=()))
    if counter == "estimator":
        result = estimator.count_tokens(text)
    elif counter == "advisor":
        result = CompressionAdvisor().estimate_compression(text).original_tokens
    elif counter == "history":
        result = _count_tokens(text)
    elif counter == "extractive":
        result = ExtractiveCompressor()._count_tokens(text)
    elif counter == "afm":
        result = TokenCounter("gpt-4").count(text)
    elif counter == "cache":
        result = bill_prefix_turn([text, "old"], [text, text], OPENAI_GPT5)["total_tokens"]
        expected *= 2
    else:
        result = SemanticCompressor._count_tokens(
            SimpleNamespace(use_tiktoken=True, tokenizer=encoding), text
        )
    assert result == expected
