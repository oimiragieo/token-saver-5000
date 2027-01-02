"""Split a long text into parts that fit into a tool result."""

from __future__ import annotations

import json

from ..constants import TOOL_RESULT_HARD_LIMIT_CHARS

# Characters that are left for the other fields of the result.
_RESERVED_CHARS = 4_000

MAX_PAGE_CHARS = max(1_000, TOOL_RESULT_HARD_LIMIT_CHARS - _RESERVED_CHARS)


def read_page(
    text: str, offset: int = 0, max_chars: int = MAX_PAGE_CHARS
) -> tuple[str, int | None]:
    """Return the part of a text from ``offset`` and the offset of the next part.

    A part that is not the last one ends after a line if possible. The offset of the next part is
    None at the end of the text. ``max_chars`` is the length of the part as JSON, in which a
    character can take up to six places.
    """
    end = min(len(text), offset + max_chars)
    while end > offset and (size := len(json.dumps(text[offset:end])) - 2) > max_chars:
        end = offset + (end - offset) * max_chars // size
    if end >= len(text):
        return text[offset:], None
    line_end = text.rfind("\n", offset + (end - offset) // 2, end)
    if line_end >= 0:
        end = line_end + 1
    return text[offset:end], end
