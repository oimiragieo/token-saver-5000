"""Summaries and key entities for non-Latin text and for code.

- Text in any script counts as content, so the markdown markers are removed from its summary.
- CJK sentence ends separate sentences.
- An entity ends at the first parenthesis or quote: ``SettlementError(f"failed`` becomes
  ``SettlementError``.

No test loads a model.
"""

from src.semantic_compressor import SemanticCompressor
from src.semantic_compressor_types import CompressorState


def _c() -> SemanticCompressor:
    c = object.__new__(SemanticCompressor)
    CompressorState.__init__(c)
    # _extractive_anchor_content -> _count_tokens reads these; the word-count
    # fallback keeps the function model-free (no tiktoken / no model load).
    c.use_tiktoken = False
    c.tokenizer = None
    return c


def test_nonlatin_summary_strips_markdown_heading():
    c = _c()
    # CJK and Cyrillic headings are shown without the '#' marker.
    assert c._generate_summary("# 部署手册") == "部署手册"
    assert c._generate_summary("## Раздел безопасности") == "Раздел безопасности"


def test_latin_summary_still_strips_heading():
    c = _c()
    assert c._generate_summary("# Deployment Runbook") == "Deployment Runbook"
    assert c._generate_summary("## Section: overview here.") == "Section: overview here."


def test_summary_strips_blockquote_markers():
    # The lines of a blockquote are joined, and their '>' markers must not remain.
    c = _c()
    out = c._generate_summary(
        "# gotcontext.ai\n\n> Semantic compression API cuts token usage\n> via PageRank ranking."
    )
    assert ">" not in out, f"the summary contains a blockquote marker: {out!r}"
    assert "Semantic compression API" in out
    # Nested blockquote markers ('>> ') are stripped too.
    assert ">" not in c._generate_summary(">> nested quoted line of prose here.")


def test_summary_keeps_midline_greater_than_comparison():
    # Only '>' at the start of a line is a blockquote marker.
    c = _c()
    out = c._generate_summary("peak RSS must stay O(input) where a > b holds for all inputs.")
    assert ">" in out


def test_punctuation_only_fragment_still_skipped():
    c = _c()
    # A first fragment that contains only punctuation is skipped.
    out = c._generate_summary("!!! note\nReal content follows here.")
    assert "Real content" in out
    # Underscores alone are not content either.
    out2 = c._generate_summary("___\nActual body text.")
    assert "Actual body text" in out2


def test_extractive_anchor_keeps_nonlatin_sentence():
    c = _c()
    # _extractive_anchor_content must also treat non-Latin text as substantive.
    out = c._extractive_anchor_content("概述：服务运行在 Fly.io 上。", token_budget=50)
    assert "概述" in out and "#" not in out


def test_mid_content_heading_marker_stripped_all_langs():
    # Headings in the middle of a chunk are removed as well.
    c = _c()
    cjk = "# 部署手册\n\n## 概述\n服务运行在 Fly.io 上。数据库使用 Supabase。"
    s = c._generate_summary(cjk, max_length=200)
    assert "#" not in s, s
    a = c._extractive_anchor_content(cjk, token_budget=120)
    assert "#" not in a, a
    # English mid-heading too.
    en = c._generate_summary("# Title\n\n## Section\nReal body text here.", max_length=200)
    assert "#" not in en, en


def test_hash_not_at_line_start_preserved():
    # 'C#' and 'F#' are not headings.
    c = _c()
    s = c._generate_summary("We use the C# language and F# too.")
    assert "C#" in s and "F#" in s


def test_code_syntax_entity_recovers_clean_identifier():
    c = _c()
    ents = c._extract_key_entities(
        'The processor calls raise SettlementError(f"failed after {n}") when done'
    )
    # No entity may contain raw code syntax; the clean identifier is recovered.
    assert all(ch not in e for e in ents for ch in '()"'), ents
    assert "SettlementError" in ents


def test_legit_entities_with_dots_slashes_underscores_preserved():
    c = _c()
    ents = c._extract_key_entities(
        "We deploy on Fly.io using CI/CD and the gc_kb_query MCP tool via TCP/IP."
    )
    assert "Fly.io" in ents
    assert "CI/CD" in ents
    assert "TCP/IP" in ents


def test_apostrophe_entity_not_truncated():
    # An apostrophe does not end an entity, as in O'Reilly.
    c = _c()
    ents = c._extract_key_entities("The book was published by O'Reilly Media last year.")
    assert "O'Reilly" in ents


def test_cjk_summary_selects_first_sentence_not_whole_paragraph():
    # The summary is the first sentence, which can end with a CJK full stop.
    c = _c()
    s = c._generate_summary("服务运行在 Fly.io 上。数据库使用 Supabase。数据缓存用 Redis。")
    assert s == "服务运行在 Fly.io 上。", s


def test_japanese_summary_selects_first_sentence():
    c = _c()
    s = c._generate_summary("これはテストです。二番目の文はここにあります。")
    assert s == "これはテストです。", s


def test_fullwidth_question_exclamation_terminators_split():
    # Full-width '！' and '？' terminate a CJK sentence too.
    c = _c()
    assert c._generate_summary("你好吗？我很好。") == "你好吗？"
    assert c._generate_summary("太好了！下一句在这里。") == "太好了！"


def test_cjk_split_keeps_latin_first_sentence():
    # Latin text is split after '.', '!' and '?' followed by a space.
    c = _c()
    assert c._generate_summary("First sentence here. Second one follows.") == "First sentence here."
    # The dot in 'Fly.io' does not end a sentence.
    assert c._generate_summary("Deploy on Fly.io today. More text.") == "Deploy on Fly.io today."


def test_extractive_anchor_respects_cjk_sentence_boundary():
    # An anchor shows whole sentences up to its budget. With a budget of 1 it ends at the first
    # '。'.
    c = _c()
    out = c._extractive_anchor_content("第一句在这里。第二句在这里。第三句在这里。", token_budget=1)
    assert out == "第一句在这里。", out
