"""Words of texts in different scripts, and the functions that compare them."""

import pytest

from src.bm25_utils import bm25_scores
from src.personalization import build_user_profile
from src.word_split import split_words


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("Retry max_retries=3, then stop.", ["retry", "max_retries", "3", "then", "stop"]),
        ("Grüße aus Zürich", ["grüße", "aus", "zürich"]),
        ("cafe\u0301 noir", ["cafe\u0301", "noir"]),
        ("Ключ в сейфе", ["ключ", "в", "сейфе"]),
        ("हिन्दी भाषा।", ["हिन्दी", "भाषा"]),
        ("保险柜API", ["保险", "险柜", "api"]),
    ],
)
def test_words_of_every_script(text, words):
    assert split_words(text) == words


@pytest.mark.parametrize(
    ("query", "texts"),
    [
        ("ключ", ["Отчёт готов", "Ключ в сейфе"]),
        ("钥匙", ["报告已经完成", "钥匙在保险柜里"]),
    ],
)
def test_the_keyword_search_finds_words_of_every_script(query, texts):
    scores = bm25_scores(query, texts)
    assert scores[1] > scores[0] == 0


def test_frequent_topics_contain_words_of_every_script():
    memories = [
        {
            "memory_id": "m1",
            "category": "general",
            "created_at": "2026-01-01T00:00:00Z",
            "text": "Развёртывание cafés 2026",
        }
    ] * 2
    topics = build_user_profile(memories, "u")["recurring_topics"]
    assert topics == ["развёртывание", "cafés"]
