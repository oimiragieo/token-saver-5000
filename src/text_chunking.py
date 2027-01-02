"""Split a text at its headings, paragraphs and sentences.

Every part is an exact slice of the text. The functions need no embeddings.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from itertools import pairwise

from .structured_content import group_parts_by_size, last_line_break

# Sentence boundaries. An ASCII mark counts only when a space follows, so that "Fly.io" stays
# whole. The full-width marks of Chinese and Japanese need no space.
SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+|(?<=[。！？])")
# One or more empty lines, which can contain spaces. A line ends with "\n", "\r\n" or "\r".
PARAGRAPH_BREAK_RE = re.compile(r"(?:\r\n|\r(?!\n)|\n)(?:[^\S\r\n]*(?:\r\n|\r(?!\n)|\n))+")
_HEADING_RE = re.compile(r"(?<![^\r\n])#{1,3} ")
_SECTION_START_RE = re.compile(r"(?<![^\r\n])(?=#{2,3} )")


def split_after(separator: re.Pattern[str], text: str) -> list[str]:
    """Cut a text after each match of a separator and leave out empty parts at both ends.

    Every part is a slice of the text. Spaces after a line break belong to the next part, because
    they are the indentation of its first line.
    """
    cuts = [0]
    for match in separator.finditer(text):
        cuts.append(last_line_break(text, *match.span()) + 1 or match.end())
    cuts.append(len(text))
    return [text[start:end] for start, end in pairwise(cuts) if text[start:end].strip()]


def split_paragraphs(text: str, max_tokens: int, count_tokens: Callable[[str], int]) -> list[str]:
    """Split a text between paragraphs. A paragraph above the limit is split at sentences."""
    parts: list[str] = []
    for paragraph in split_after(PARAGRAPH_BREAK_RE, text):
        if count_tokens(paragraph) > max_tokens:
            parts.extend(split_after(SENTENCE_END_RE, paragraph))
        else:
            parts.append(paragraph)
    return group_parts_by_size(parts, max_tokens, count_tokens)


def split_at_headings(text: str, max_tokens: int, count_tokens: Callable[[str], int]) -> list[str]:
    """Split Markdown with several headings at its H2 and H3 headings, and other text by size.

    A chunk that spans two sections has an embedding that matches neither heading well.
    """
    headings = _HEADING_RE.findall(text)
    has_sections = len(headings) >= 3 or len([h for h in headings if h != "# "]) >= 2
    sections = split_after(_SECTION_START_RE, text) if has_sections else []
    if len(sections) < 2:
        return split_paragraphs(text, max_tokens, count_tokens)
    chunks: list[str] = []
    for section in sections:
        if count_tokens(section) > max_tokens * 1.5:
            chunks.extend(split_paragraphs(section, max_tokens, count_tokens))
        else:
            chunks.append(section)
    return chunks
