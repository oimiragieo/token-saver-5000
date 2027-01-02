#!/usr/bin/env python3
"""Token counts and compact JSON."""

from __future__ import annotations

import re
from typing import Any

_WORD_OR_PUNCT = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def count_tokens(text: str, encoding_name: str = "cl100k_base") -> int:
    """Return the number of tokens, or the number of words and punctuation marks without tiktoken."""
    try:
        import tiktoken  # type: ignore

        enc = tiktoken.get_encoding(encoding_name)
        return len(enc.encode(text))
    except Exception:
        return len(_WORD_OR_PUNCT.findall(text))


def compact_json(data: Any) -> str:
    """Return JSON without unnecessary whitespace."""
    import json

    return json.dumps(data, ensure_ascii=False, separators=(",", ":"))
