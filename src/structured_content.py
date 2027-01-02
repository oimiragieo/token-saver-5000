"""Detects JSON, JSON Lines and CSV and splits them into records.

The sentence and Markdown chunkers would turn a JSON array into a single node. Splitting between
records makes each part available to ranking, search and retrieval.
"""

from __future__ import annotations

import csv as _csv
import io
import json
from collections.abc import Callable
from itertools import pairwise

# A collection with fewer records has nothing to split.
_MIN_RECORDS = 2


def detect_structured_content(text: str) -> str | None:
    """Return ``"json_array"``, ``"json_object"``, ``"jsonl"``, ``"csv"`` or ``None``.

    Prose and Markdown return ``None`` and go to the text chunker.
    """
    if not text or not text.strip():
        return None
    stripped = text.strip()

    # Check the whole text first, because a formatted array can also span many lines.
    if stripped[0] in "[{":
        try:
            parsed = json.loads(stripped)
        except (ValueError, TypeError, RecursionError):
            parsed = None
        if isinstance(parsed, list) and len(parsed) >= _MIN_RECORDS:
            return "json_array"
        if isinstance(parsed, dict):
            return "json_object"

    lines = [ln for ln in stripped.splitlines() if ln.strip()]

    # JSON Lines: each line is a JSON object or array.
    if len(lines) >= _MIN_RECORDS and all(ln.strip()[:1] in "[{" for ln in lines):
        ok = 0
        for ln in lines:
            try:
                json.loads(ln)
                ok += 1
            except (ValueError, TypeError, RecursionError):
                break
        if ok == len(lines):
            return "jsonl"

    # CSV: every row has the same number of columns, and there are at least two columns.
    if len(lines) >= _MIN_RECORDS and "," in lines[0]:
        try:
            rows = list(_csv.reader(io.StringIO(stripped)))
        except (_csv.Error, ValueError):
            rows = []
        rows = [r for r in rows if r]
        if len(rows) >= _MIN_RECORDS:
            ncol = len(rows[0])
            if ncol >= 2 and all(len(r) == ncol for r in rows):
                return "csv"

    return None


def split_json_records(text: str) -> list[str] | None:
    """Split a JSON array into the source text of its elements.

    The elements are cut out of the source instead of being serialized again. This keeps duplicate
    keys, exact numbers such as ``1e400`` and the formatting. Returns ``None`` if the text is not a
    JSON array with at least two elements.
    """
    stripped = (text or "").strip()
    if not stripped or stripped[0] != "[":
        return None
    decoder = json.JSONDecoder()
    records: list[str] = []
    i = 1  # After the opening bracket
    n = len(stripped)
    try:
        while i < n:
            while i < n and stripped[i] in " \t\r\n,":
                i += 1
            if i >= n or stripped[i] == "]":
                break
            _element, end = decoder.raw_decode(stripped, i)
            records.append(stripped[i:end].strip())
            i = end
    except (ValueError, TypeError, RecursionError):
        return None
    if len(records) < _MIN_RECORDS:
        return None
    return records


def split_jsonl_records(text: str) -> list[str] | None:
    """Split JSON Lines into one string per line.

    The JSON text of each line is kept as it is. Whitespace around it and empty lines are removed.
    Returns ``None`` if there are fewer than two lines or if a line is not a JSON object or array,
    so that the text chunker is used. Lines with a single number or string do not count as JSON
    Lines, because they look like a CSV file with one column.
    """
    stripped = (text or "").strip()
    if not stripped:
        return None
    lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
    if len(lines) < _MIN_RECORDS:
        return None
    for line in lines:
        if line[:1] not in "[{":
            return None
        try:
            json.loads(line)
        except (ValueError, TypeError, RecursionError):
            return None
    return lines


def split_csv_records(text: str) -> tuple[str, list[str]] | None:
    """Split a CSV table into the header line and the data lines.

    The lines are kept as they are, except that empty lines are removed. The header is returned
    separately so that the chunker can store it once.

    A quoted field can contain a line break, so a row can span several lines. Splitting by line
    would break such a row. The function therefore returns ``None`` if the number of rows differs
    from the number of lines, and the text chunker is used. It also returns ``None`` without a data
    row.
    """
    stripped = (text or "").strip()
    if not stripped:
        return None
    physical = [ln for ln in stripped.splitlines() if ln.strip()]
    if len(physical) < _MIN_RECORDS:
        return None
    try:
        logical = [r for r in _csv.reader(io.StringIO(stripped)) if any(c.strip() for c in r)]
    except (_csv.Error, ValueError):
        return None
    if len(logical) != len(physical):
        return None
    header, data_rows = physical[0], physical[1:]
    if not data_rows:
        return None
    return header, data_rows


def last_line_break(text: str, start: int, end: int) -> int:
    """Return the position of the last "\\n" or "\\r" between two positions, or -1."""
    return max(text.rfind("\n", start, end), text.rfind("\r", start, end))


def cut_before_records(text: str, records: list[str]) -> list[str]:
    """Cut a text before each record but the first, so that the parts joined are the text again.

    The indentation before a record stays with the record.

    Args:
        text: Source of the records
        records: Exact parts of the source in their order, for example from ``split_json_records``
    """
    starts: list[int] = []
    position = 0
    for record in records:
        start = text.index(record, position)
        line = last_line_break(text, position, start) + 1
        starts.append(line if line and text[line:start].isspace() else start)
        position = start + len(record)
    return [text[start:end] for start, end in pairwise([0, *starts[1:], len(text)])]


def group_parts_by_size(
    parts: list[str], max_tokens: int, count_tokens: Callable[[str], int]
) -> list[str]:
    """Join consecutive parts of a text into chunks of up to ``max_tokens`` tokens.

    Parts are never split. A part above the limit becomes a chunk of its own. If such a part is
    longer than the input limit of the embedding model, semantic search does not cover its end, but
    the node still contains the complete text.
    """
    chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0
    for part in parts:
        part_tokens = count_tokens(part)
        if current and current_tokens + part_tokens > max_tokens:
            chunks.append("".join(current))
            current, current_tokens = [], 0
        current.append(part)
        current_tokens += part_tokens
    if current:
        chunks.append("".join(current))
    return chunks
