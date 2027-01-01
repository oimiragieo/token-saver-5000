"""Tests for `_extractive_anchor_content`.

An anchor shows the first sentences of a section up to a token budget. Without tiktoken, words
are counted, so no model is needed.
"""

from __future__ import annotations

from src.semantic_compressor import SemanticCompressor
from src.semantic_compressor_types import CompressorState


def _bare() -> SemanticCompressor:
    svc = object.__new__(SemanticCompressor)
    CompressorState.__init__(svc)
    svc.use_tiktoken = False  # force _count_tokens' word-count fallback (model-free)
    svc.tokenizer = None
    return svc


def test_empty_text_or_zero_budget_returns_empty():
    svc = _bare()
    assert svc._extractive_anchor_content("", 100) == ""
    assert svc._extractive_anchor_content("Some text.", 0) == ""
    assert svc._extractive_anchor_content("Some text.", -5) == ""


def test_keeps_multiple_sentences_up_to_budget():
    svc = _bare()
    text = "First sentence here. Second sentence follows. Third one too. Fourth extra."
    out = svc._extractive_anchor_content(text, 100)
    # More than one sentence if the budget allows it.
    assert "First sentence here." in out
    assert "Second sentence follows." in out
    assert out.count(".") >= 2


def test_at_least_one_sentence_even_if_over_budget():
    svc = _bare()
    text = "This single sentence has many words that clearly exceed a tiny budget."
    out = svc._extractive_anchor_content(text, 1)  # tiny budget
    assert out  # non-empty: at least one sentence is always kept
    assert out.startswith("This single sentence")


def test_strips_markdown_noise():
    svc = _bare()
    text = "## Heading here. See [the docs](http://x.test) and `code` inline."
    out = svc._extractive_anchor_content(text, 100)
    assert "##" not in out
    assert "http://x.test" not in out
    assert "`" not in out
    assert "the docs" in out  # link text preserved, url dropped


def test_budget_truncates_before_second_sentence():
    svc = _bare()
    # Each sentence = 4 words = int(4 * 1.3) = 5 tokens. Budget 6: first fits (5),
    # second (5 more -> 10 > 6) is dropped.
    text = "Aaa bbb ccc ddd. Eee fff ggg hhh. Iii jjj kkk lll."
    out = svc._extractive_anchor_content(text, 6)
    assert "Aaa bbb ccc ddd." in out
    assert "Eee fff ggg hhh." not in out


def test_deterministic_source_order_preserved():
    svc = _bare()
    text = "One statement. Two statement. Three statement."
    out = svc._extractive_anchor_content(text, 100)
    assert out.index("One") < out.index("Two") < out.index("Three")


def test_strips_bold_italic_emphasis():
    """Markdown emphasis with asterisks is removed; snake_case names stay unchanged."""
    svc = _bare()
    text = "The edge enforces a **token-bucket** rate limiter and an *async* queue."
    out = svc._extractive_anchor_content(text, 100)
    assert "**" not in out
    assert "*" not in out
    assert "token-bucket" in out  # inner text preserved
    assert "async" in out
    # snake_case identifiers must survive (underscores are not emphasis)
    out2 = svc._extractive_anchor_content("The gc_kb_query tool is fast here.", 100)
    assert "gc_kb_query" in out2
