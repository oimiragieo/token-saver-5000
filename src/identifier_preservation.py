"""Keep identifiers in compressed tool output.

File paths, error codes, symbols, URLs, stack frames, environment variables, UUIDs and numbers
that the compression removed are listed in a footer. Without them, an agent would have to run
the tool again. The length of the scanned text, of a token and of the footer is limited, so that
a very large input cannot take long or produce a long footer.
"""

from __future__ import annotations

import re

_IDENTIFIER_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    # Every pattern must take time proportional to the input, even on input without spaces.
    # tests/test_regex_runtime.py measures this.
    # File paths with line and column: src/api/main.py:98 or app/main.py:12:3.
    # A match starts where a path segment starts, so a long word is scanned only once.
    (
        "file_path_loc",
        re.compile(r"(?<![\w.\-])(?:[\w.\-]+/){0,20}[\w.\-]*[\w\-]\.\w{1,8}(?::\d+(?::\d+)?)"),
    ),
    # Stack frames: at FunctionName (file.ts:12)
    ("stack_frame", re.compile(r"\bat\s+\S+\s*\(\S+:\d+(?::\d+)?\)")),
    # Words of capital letters, digits and underscores, such as ECONNREFUSED, TS2724 or E501.
    ("error_code", re.compile(r"\b[A-Z][A-Z_0-9]{2,}(?:Error|Exception|Warning)?\b")),
    # Every number from 200 to 599 that stands alone counts as an HTTP status code.
    ("http_status", re.compile(r"\b[2345]\d{2}\b")),
    ("url", re.compile(r"https?://\S+")),
    ("uuid", re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b")),
    # Names of environment variables, such as PATH or HTTP_PORT.
    ("env_var", re.compile(r"\b[A-Z][A-Z0-9_]{2,}\b")),
    # Numbers that carry meaning on their own: currency, scientific notation, percentages,
    # decimals and dotted versions. Plain integers are left out, because a text with many
    # numbers would fill the footer. Every repetition is bounded to keep the matching time low.
    (
        "numeric_literal",
        re.compile(
            r"[-+]?(?:"
            r"\d{1,20}(?:\.\d{1,20}){2,10}"  # dotted version: 1.58.7
            r"|[$€£¥]\d{1,20}(?:,\d{3}){0,10}(?:\.\d{1,20})?"  # currency: $1,234.50 / $1234.50
            r"|\d{1,20}(?:,\d{3}){0,10}(?:\.\d{1,20})?[eE][-+]?\d{1,6}"  # scientific: 1e-07
            r"|\d{1,20}(?:,\d{3}){0,10}(?:\.\d{1,20})?%"  # percent: 99.9%, 50%
            r"|\d{1,20}(?:,\d{3}){0,10}\.\d{1,20}"  # decimal: 3.14, 1,234.50
            r")"
        ),
    ),
    # Any word that starts with a letter, because symbols cannot be told apart from other words.
    ("symbol", re.compile(r"\b(?:[a-z][a-zA-Z0-9_]*|[A-Z][a-zA-Z0-9_]*)\b")),
]

# Shorter tokens are not kept.
_MIN_PRESERVE_TOKEN_LEN = 3

# Longer tokens are not identifiers and would fill the footer.
_MAX_TOKEN_LEN = 256

# Only this many characters at the start of the text are searched.
_MAX_EXTRACT_CHARS = 100_000

# Maximum number of identifiers in the footer.
_MAX_REINJECT = 200

# Maximum number of characters in the footer.
_MAX_FOOTER_CHARS = 4000


def extract_critical_identifiers(text: str) -> list[str]:
    """Return the identifiers in *text* without duplicates.

    Only the first ``_MAX_EXTRACT_CHARS`` characters are searched. Tokens that are shorter than
    ``_MIN_PRESERVE_TOKEN_LEN`` or longer than ``_MAX_TOKEN_LEN`` are skipped.

    :func:`apply_identifier_guard` fills the footer in the order of this list. The list
    therefore takes one token of each pattern in turn, so that a pattern with many matches
    does not displace the others.
    """
    scan = text[:_MAX_EXTRACT_CHARS]
    seen: set[str] = set()
    per_pattern: list[list[str]] = []
    for _pname, pat in _IDENTIFIER_PATTERNS:
        bucket: list[str] = []
        for m in pat.finditer(scan):
            tok = m.group(0).strip()
            if _MIN_PRESERVE_TOKEN_LEN <= len(tok) <= _MAX_TOKEN_LEN and tok not in seen:
                seen.add(tok)
                bucket.append(tok)
        per_pattern.append(bucket)

    tokens: list[str] = []
    round_index = 0
    while True:
        added_any = False
        for bucket in per_pattern:
            if round_index < len(bucket):
                tokens.append(bucket[round_index])
                added_any = True
        if not added_any:
            break
        round_index += 1
    return tokens


def apply_identifier_guard(
    compressed: str,
    critical_tokens: list[str],
) -> tuple[str, list[str]]:
    """Append the *critical_tokens* that are missing in *compressed* as a footer.

    ``_MAX_REINJECT`` limits the number of tokens and ``_MAX_FOOTER_CHARS`` their total length.
    Returns ``(final_text, list_of_reinjected_tokens)``.
    """
    missing = [t for t in critical_tokens if t not in compressed]
    if not missing:
        return compressed, []

    to_reinject: list[str] = []
    used = 0
    for tok in missing[:_MAX_REINJECT]:
        # 2 characters for the ", " separator between tokens.
        if used + len(tok) + 2 > _MAX_FOOTER_CHARS:
            break
        to_reinject.append(tok)
        used += len(tok) + 2
    if not to_reinject:
        return compressed, []

    footer = "\n[preserved identifiers: " + ", ".join(to_reinject) + "]"
    return compressed + footer, to_reinject
