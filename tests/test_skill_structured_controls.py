"""Tags in the text control which segments the skill keeps and how much it compresses them."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL_SCRIPTS = ROOT / "skills" / "token-saver-context-compression" / "scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from _compression_engine import _score_components, compress_text  # noqa: E402


def test_structured_preserve_tag_keeps_segment():
    text = (
        "alpha one. alpha two. alpha three. alpha four. alpha five. "
        "<llmlingua, compress=False>must keep this critical sentence.</llmlingua>"
    )
    result = compress_text(text=text, mode="baseline", skeleton_ratio=0.1)

    selected_texts = [row["text"] for row in result.segments if row["selected"]]
    assert any("must keep this critical sentence" in item for item in selected_texts)


def test_structured_rate_tag_overrides_global_ratio_for_tagged_block():
    text = (
        "outside one. outside two. outside three. "
        "<llmlingua, compress=True, rate=0.75>"
        "inside a. inside b. inside c. inside d."
        "</llmlingua>"
        " outside four. outside five."
    )
    result = compress_text(text=text, mode="baseline", skeleton_ratio=0.1)

    inside_selected = [
        row for row in result.segments if row["selected"] and row["text"].startswith("inside ")
    ]
    assert len(inside_selected) >= 3


def test_structured_invalid_marker_raises_clear_error():
    text = "<llmlingua, compress=False>broken marker with no close"
    with pytest.raises(ValueError, match="Unclosed <llmlingua> tag"):
        compress_text(text=text, mode="baseline", skeleton_ratio=0.2)


def test_a_question_finds_its_sentence_in_every_script():
    russian = (
        "\u041e\u0442\u0447\u0451\u0442 \u0433\u043e\u0442\u043e\u0432. "
        "\u041a\u043b\u044e\u0447 \u0445\u0440\u0430\u043d\u0438\u0442\u0441\u044f \u0432 \u0441\u0435\u0439\u0444\u0435."
    )
    chinese = "\u62a5\u544a\u5df2\u7ecf\u5b8c\u6210\n\u94a5\u5319\u5728\u4fdd\u9669\u67dc\u91cc"
    for text, question in ((russian, "\u041a\u043b\u044e\u0447"), (chinese, "\u94a5\u5319")):
        result = compress_text(text=text, mode="query_guided", query=question, skeleton_ratio=0.5)
        scores = [
            _score_components(segment["text"], question, 0)["relevance"]
            for segment in result.segments
        ]
        assert scores[1] > scores[0], question
