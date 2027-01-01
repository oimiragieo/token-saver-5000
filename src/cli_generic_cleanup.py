"""Remove repetition from command output whose type is unknown.

``CLIOutputOptimizer`` uses these functions for its generic strategy.
"""

import json
import re

_SPINNER_CHARS = set("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")

# Rules of the generic strategy. They compare only consecutive lines, because distant
# duplicates in output of unknown type can be distinct records.

# Shorter lines are never collapsed. This protects structural lines such as a JSON "},"
# or a YAML "- name:", which repeat without being noise.
_MIN_COLLAPSIBLE_CONTENT_CHARS = 8

# Lines that differ only in their timestamps collapse from this run length on.
_MASKED_RUN_MIN_LEN = 5

# Blocks with this many stack frames or fewer stay complete.
_STACK_FRAME_BLOCK_MIN_LEN = 8
_STACK_FRAME_KEEP_TOP = 5
_STACK_FRAME_KEEP_BOTTOM = 2


def _char_savings_pct(before: str, after: str) -> float:
    """Return the percentage of characters saved.

    ``FilterResult.compression_pct`` counts lines. It can be high although hardly any
    characters were removed.
    """
    return (1.0 - len(after) / len(before)) * 100.0 if before else 0.0


# ISO 8601 timestamps ("2026-07-21T10:00:00.123Z", "...+02:00") and times ("HH:MM:SS.ms")
_TIMESTAMP_SHAPE_RE = re.compile(
    r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?"
    r"|\d{2}:\d{2}:\d{2}(?:[.,]\d+)?"
)
_MASK_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
# Integers and hexadecimal strings are not masked. They can be counters, amounts or
# identifiers, and lines that differ in them are distinct data.

# A run with one of these identifiers is treated as distinct data and not collapsed.
_DISTINCT_URL_RE = re.compile(r"https?://\S+")
_DISTINCT_UUID_RE = re.compile(
    r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE
)
# The bounded quantifiers prevent excessive backtracking.
_DISTINCT_FILE_PATH_RE = re.compile(
    r"(?<![\w.\-])(?:[\w.\-]+/){1,20}[\w.\-]*[\w\-]\.\w{1,8}(?::\d+(?::\d+)?)?"
)
# Upper-case error codes such as ECONNREFUSED, TS2724 or E501. Log levels have the same
# shape and are excluded with _LOG_LEVEL_WORDS.
_DISTINCT_ERROR_CODE_RE = re.compile(r"\b[A-Z][A-Z_0-9]{2,}(?:Error|Exception|Warning)?\b")
_LOG_LEVEL_WORDS = frozenset(
    {"DEBUG", "INFO", "WARN", "WARNING", "ERROR", "CRITICAL", "TRACE", "FATAL", "NOTICE"}
)

# Frame headers: 'File "x.py", line N' in Python, "at name (file:line:col)" in JavaScript
# and Java.
_PY_TRACEBACK_FRAME_RE = re.compile(r'^\s*File\s+"[^"]+",\s+line\s+\d+')
_JS_JAVA_FRAME_RE = re.compile(r"^\s*at\s+\S.*:\d+(?::\d+)?\)?\s*$")
# These lines separate two blocks of frames.
_BLOCK_BOUNDARY_RE = re.compile(r"^\s*(?:Caused by:|During handling of the above exception)")

# A line that contains only a timestamp and a log level, without a message
_TIMESTAMP_LEVEL_ONLY_RE = re.compile(
    r"^\s*(?:" + _TIMESTAMP_SHAPE_RE.pattern + r")"
    r"\s*[\[\(]?\s*(?:DEBUG|INFO|WARN(?:ING)?|ERROR|CRITICAL|TRACE|FATAL|NOTICE)\s*[\]\)]?\s*$",
    re.IGNORECASE,
)


# Structured lines (JSON, JSONL, YAML list items) are never collapsed: that would break the
# syntax and hide the number of records.
_JSON_STRUCTURAL_ONLY_RE = re.compile(r"^[\{\}\[\],]+,?$")
_JSON_KEY_VALUE_RE = re.compile(r'^"[^"]*"\s*:\s*.+?,?$')
_YAML_LIST_ITEM_RE = re.compile(r"^-\s+\S")
# Longer lines are checked only by shape and not parsed.
_STRUCTURED_LINE_MAX_CHARS = 2000


def _looks_like_json_value_shape(stripped: str) -> bool:
    """Return whether the first and last characters are those of a JSON object, array or string.

    The check does not parse, so it also covers very long records.
    """
    body = stripped[:-1] if stripped.endswith(",") else stripped
    if len(body) < 2:
        return False
    first, last = body[0], body[-1]
    if first == "{" and last == "}":
        return True
    if first == "[" and last == "]":
        return True
    if first == '"' and last == '"':
        return True
    return False


def _is_structured_line(line: str) -> bool:
    """Return whether *line* is JSON, a JSONL record or a YAML list item, at any length."""
    stripped = line.strip()
    if not stripped:
        return False
    if _JSON_STRUCTURAL_ONLY_RE.match(stripped):
        return True
    if _YAML_LIST_ITEM_RE.match(stripped):
        return True
    if _JSON_KEY_VALUE_RE.match(stripped):
        return True
    if _looks_like_json_value_shape(stripped):
        return True
    if len(stripped) > _STRUCTURED_LINE_MAX_CHARS:
        return False
    # Numbers, true, false and null. Array elements can end with a comma.
    candidate = stripped[:-1] if stripped.endswith(",") else stripped
    try:
        json.loads(candidate)
        return True
    except (ValueError, RecursionError):
        return False


# Longer lines are never collapsed or masked, because they usually contain data.
_MAX_COLLAPSE_LINE_CHARS = 2000


def _is_collapsible_content_line(line: str) -> bool:
    """Return whether *line* may be collapsed.

    The line must be within the length limits, contain a letter or digit, and not be
    structured content.
    """
    stripped = line.strip()
    if len(stripped) < _MIN_COLLAPSIBLE_CONTENT_CHARS:
        return False
    if len(stripped) > _MAX_COLLAPSE_LINE_CHARS:
        return False
    if _is_structured_line(line):
        return False
    return any(c.isalnum() for c in stripped)


_BARE_PERCENTAGE_RE = re.compile(r"^\d+%$")
_DOTS_ONLY_RE = re.compile(r"^[.·]+$")


def _strip_progress_noise_lines(lines: list[str]) -> list[str]:
    """Drop lines that contain only progress: a percentage, a spinner or dots.

    If text follows a spinner, the spinner is removed and the text is kept, so
    "⠋ candidate accepted" becomes "candidate accepted".
    """
    kept: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            kept.append(line)
            continue

        if _BARE_PERCENTAGE_RE.match(stripped) or _DOTS_ONLY_RE.match(stripped):
            continue

        if stripped[0] in _SPINNER_CHARS:
            remainder = stripped.lstrip("".join(_SPINNER_CHARS)).strip()
            if not remainder:
                continue
            if _BARE_PERCENTAGE_RE.match(remainder) or _DOTS_ONLY_RE.match(remainder):
                continue
            kept.append(remainder)
            continue

        kept.append(line)
    return kept


def _flush_dup_run(line: str, run: int) -> list[str]:
    """Return a run of identical lines, collapsed if the line may be collapsed."""
    if run <= 1:
        return [line]
    if _is_collapsible_content_line(line):
        return [f"{line} (repeated {run} times)"]
    return [line] * run


def _collapse_exact_dup_runs(lines: list[str]) -> list[str]:
    """Collapse consecutive identical lines that may be collapsed."""
    if not lines:
        return lines
    output: list[str] = []
    current = lines[0]
    run = 1
    for line in lines[1:]:
        if line == current:
            run += 1
            continue
        output.extend(_flush_dup_run(current, run))
        current = line
        run = 1
    output.extend(_flush_dup_run(current, run))
    return output


def _mask_line(line: str) -> str:
    """Replace timestamps and UUIDs with placeholders, to compare lines without them.

    Integers and hexadecimal strings stay as they are, because lines that differ in them
    are distinct data. The result is used only to group lines and is never returned.
    """
    masked = _TIMESTAMP_SHAPE_RE.sub("\x00TS\x00", line)
    masked = _MASK_UUID_RE.sub("\x00UUID\x00", masked)
    return masked


def _has_distinct_identifier(line: str) -> bool:
    """Return whether *line* contains a URL, UUID, file path or error code.

    Log levels such as WARN are not error codes.
    """
    if _DISTINCT_URL_RE.search(line) or _DISTINCT_UUID_RE.search(line):
        return True
    if _DISTINCT_FILE_PATH_RE.search(line):
        return True
    for match in _DISTINCT_ERROR_CODE_RE.finditer(line):
        if match.group(0) not in _LOG_LEVEL_WORDS:
            return True
    return False


def _flush_masked_run(run_lines: list[str]) -> list[str]:
    """Return a run of similar lines, collapsed to its first and last line if possible.

    The run must be long enough, every line must be collapsible, and no line may contain
    a distinct identifier.
    """
    if len(run_lines) < _MASKED_RUN_MIN_LEN:
        return run_lines
    if not all(_is_collapsible_content_line(ln) for ln in run_lines):
        return run_lines
    if any(_has_distinct_identifier(ln) for ln in run_lines):
        return run_lines
    elided = len(run_lines) - 2
    return [run_lines[0], f"... ({elided} similar lines elided) ...", run_lines[-1]]


def _collapse_masked_near_dup_runs(lines: list[str]) -> list[str]:
    """Collapse consecutive lines that differ only in their timestamps."""
    if not lines:
        return lines
    output: list[str] = []
    run: list[str] = [lines[0]]
    run_mask = _mask_line(lines[0])
    for line in lines[1:]:
        mask = _mask_line(line)
        if mask == run_mask:
            run.append(line)
            continue
        output.extend(_flush_masked_run(run))
        run = [line]
        run_mask = mask
    output.extend(_flush_masked_run(run))
    return output


def _classify_line_kind(line: str) -> str:
    """Return "boundary" ("Caused by:" and similar), "header" (stack frame) or "other"."""
    if _BLOCK_BOUNDARY_RE.match(line):
        return "boundary"
    if _PY_TRACEBACK_FRAME_RE.match(line) or _JS_JAVA_FRAME_RE.match(line):
        return "header"
    return "other"


def _group_frame_units(lines: list[str]) -> list[tuple[str, list[str]]]:
    """Group lines into (kind, lines) tuples.

    A "frame" consists of a header and at most one following line, which is the source
    line in Python. The two lines are kept or removed together.
    """
    units: list[tuple[str, list[str]]] = []
    i = 0
    n = len(lines)
    while i < n:
        kind = _classify_line_kind(lines[i])
        if kind == "header":
            unit_lines = [lines[i]]
            i += 1
            if i < n and _classify_line_kind(lines[i]) == "other" and lines[i].strip() != "":
                unit_lines.append(lines[i])
                i += 1
            units.append(("frame", unit_lines))
        else:
            units.append((kind, [lines[i]]))
            i += 1
    return units


def _elide_stack_frame_blocks(lines: list[str]) -> list[str]:
    """Remove the middle of long blocks of stack frames and state how many were removed.

    A line such as "Caused by:" ends a block, so the frames on both sides stay separate.
    """
    if not lines:
        return lines
    units = _group_frame_units(lines)
    output: list[str] = []
    block: list[list[str]] = []

    def _flush_block() -> None:
        if len(block) > _STACK_FRAME_BLOCK_MIN_LEN:
            elided = len(block) - _STACK_FRAME_KEEP_TOP - _STACK_FRAME_KEEP_BOTTOM
            for unit_lines in block[:_STACK_FRAME_KEEP_TOP]:
                output.extend(unit_lines)
            output.append(f"... ({elided} frames elided) ...")
            for unit_lines in block[-_STACK_FRAME_KEEP_BOTTOM:]:
                output.extend(unit_lines)
        else:
            for unit_lines in block:
                output.extend(unit_lines)
        block.clear()

    for kind, unit_lines in units:
        if kind == "frame":
            block.append(unit_lines)
            continue
        if block:
            _flush_block()
        output.extend(unit_lines)
    if block:
        _flush_block()
    return output


def _collapse_blank_runs(lines: list[str]) -> list[str]:
    """Collapse three or more consecutive blank lines into one."""
    if not lines:
        return lines
    output: list[str] = []
    blank_run = 0
    for line in lines:
        if line.strip() == "":
            blank_run += 1
            continue
        if blank_run:
            output.extend([""] * (1 if blank_run >= 3 else blank_run))
            blank_run = 0
        output.append(line)
    if blank_run:
        output.extend([""] * (1 if blank_run >= 3 else blank_run))
    return output


def _drop_timestamp_only_lines(lines: list[str]) -> list[str]:
    """Drop lines that contain only a timestamp and a log level. Lines with a message stay."""
    return [ln for ln in lines if not _TIMESTAMP_LEVEL_ONLY_RE.match(ln)]
