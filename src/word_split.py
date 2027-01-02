"""Division of text into words, for every script."""

from __future__ import annotations

import re

# Characters of the scripts that have no spaces between words: Thai, Lao, Burmese, Khmer, Japanese
# and Chinese.
_UNSPACED = (
    r"\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3005-\u3007\u3040-\u30ff\u3400-\u4dbf"
    r"\u4e00-\u9fff\uf900-\ufaff\uff66-\uff9f\U00020000-\U0003ffff"
)
# Accents and vowel signs that follow a letter as separate characters: in Latin, Hebrew and Arabic
# texts, and in the scripts of India. Python does not count them as part of a word.
_MARKS = (
    r"\u0300-\u036f\u0591-\u05bd\u05bf\u05c1\u05c2\u05c4\u05c5\u05c7\u0610-\u061a\u064b-\u065f"
    r"\u0670\u06d6-\u06dc\u06df-\u06e4\u06e7\u06e8\u06ea-\u06ed\u0900-\u0963\u0966-\u0df3"
)
_UNSPACED_RE = re.compile(rf"[{_UNSPACED}]")
_WORD_RE = re.compile(rf"[{_UNSPACED}]+|(?:[^\W{_UNSPACED}]|[{_MARKS}])+")


def split_words(text: str) -> list[str]:
    """Return the words of a text in lower case. Digits and underscores are part of a word.

    Text in a script without spaces between words is split into pairs of adjacent characters.
    """
    words: list[str] = []
    for word in _WORD_RE.findall(text.lower()):
        if len(word) > 2 and _UNSPACED_RE.match(word):
            words.extend(word[i : i + 2] for i in range(len(word) - 1))
        else:
            words.append(word)
    return words
