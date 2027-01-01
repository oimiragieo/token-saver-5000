"""Filter the output of command-line programs before it enters the context window.

The optimizer detects the type of the output and applies a strategy for it:

    git_diff        summary per file with insertions and deletions
    git_status      files grouped by type of change
    test_output     failures and the summary line
    install_output  warnings and the summary, without progress lines
    lint_output     issues grouped by rule code, with counts
    json_output     keys and types, with a preview of arrays
    ansi_output     text without ANSI escape codes and carriage returns
    progress_output text without percentage, spinner and ellipsis lines
    tree_output     files grouped by directory
    log_output      consecutive identical lines collapsed into one
    docker_output   containers or images in compact form
    generic         conservative rules for output of unknown type, applied only
                    with ``filter(..., fallback_strategy="generic")``
    unknown         no change, unless ``fallback_strategy`` is set

If the optional external program ``rtk`` is installed, texts of more than
500 characters are first passed to ``rtk --json``. The strategies above apply
when the program is missing or fails.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

from .filter_rules import FilterRuleEngine

if TYPE_CHECKING:
    from .extractive_lora_adapter import ExtractiveLoRAAdapter
    from .tee_recovery import TeeStore


@dataclass
class FilterResult:
    """Result of a single :meth:`CLIOutputOptimizer.filter` call.

    Attributes:
        original_text:   Unmodified input text.
        filtered_text:   Text after strategy application.
        original_lines:  Line count of *original_text*.
        filtered_lines:  Line count of *filtered_text*.
        command_detected: Detected (or hinted) command type string.
        strategy_applied: Name of the strategy method that was applied,
                          or ``"passthrough"`` when no strategy was needed.
        compression_pct: ``(1 - filtered_lines / original_lines) * 100``.
                         0.0 when *original_lines* is 0.
    """

    original_text: str
    filtered_text: str
    original_lines: int
    filtered_lines: int
    command_detected: str
    strategy_applied: str
    compression_pct: float = field(init=False)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.original_lines > 0:
            self.compression_pct = (1.0 - self.filtered_lines / self.original_lines) * 100.0
        else:
            self.compression_pct = 0.0


# Shorter texts are not filtered unless the caller gives a command hint.
_MIN_FILTER_CHARS = 50

# The external program receives only texts that are longer than this.
_RTK_MIN_CHARS = 500

# Command type -> name of the strategy method
STRATEGY_MAP: dict[str, str] = {
    "git_diff": "_git_diff_stats",
    "git_status": "_git_status_compact",
    "test_output": "_test_failure_focus",
    "install_output": "_install_summary",
    "lint_output": "_lint_group",
    "json_output": "_json_structure",
    "ansi_output": "_strip_ansi",
    "progress_output": "_progress_strip",
    "tree_output": "_tree_compress",
    "log_output": "_log_dedup",
    "docker_output": "_docker_compact",
    "generic": "_generic_conservative",
}

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[a-zA-Z]")

_SPINNER_CHARS = set("⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏")

_DETECT_DOCKER_RE = re.compile(r"CONTAINER\s+ID|IMAGE\s+COMMAND|REPOSITORY\s+TAG")
# The last line of pytest, for example "=== 12 passed, 1 warning in 0.34s ==="
_PYTEST_SUMMARY_RE = re.compile(
    r"^=+ (?:\d+ [a-z]+, ){0,8}\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b"
    r"[^\n=]{0,200} =+\s*\Z",
    re.MULTILINE,
)
_DETECT_TEST_PAIR_RE = re.compile(r"\b(PASSED|FAILED)\b.*\b(PASSED|FAILED)\b")
_DETECT_TEST_COUNT_RE = re.compile(r"\d\s+(?:passed|failed)", re.IGNORECASE)
_DETECT_TEST_SUMMARY_RE = re.compile(r"(?:passed|failed).*(?:passed|failed)", re.IGNORECASE)
_DETECT_LINT_RE = re.compile(
    r"^\S+:\d+:\d+:(?:.*(?:error|warning)|[ \t]+[A-Z]\d+)",
    re.MULTILINE | re.IGNORECASE,
)
_DETECT_PROGRESS_RE = re.compile(r"\d%|\r|⠋|⠙|⠹")

_TEST_FAILURES_HEADER_RE = re.compile(r"^=+\s*FAILURES\s*=+$")
_TEST_FAILURES_END_RE = re.compile(r"^=+\s*(?:short test summary|warnings)")
_TEST_BANNER_SUMMARY_RE = re.compile(r"^[^=]{0,80}={5}.*(?:passed|failed)", re.IGNORECASE)
_TEST_NAME_DELIM_RE = re.compile(r"^_+\s+(.+?)\s+_+$")

_INSTALL_SUMMARY_RES = (
    re.compile(r"\badded\s+\d+\s+(?:\w+\s+)?packages?\b", re.IGNORECASE),
    re.compile(r"Successfully installed", re.IGNORECASE),
    re.compile(r"up to date", re.IGNORECASE),
    re.compile(r"already satisfied", re.IGNORECASE),
    re.compile(r"found \d+ vulnerabilit", re.IGNORECASE),
)
_INSTALL_WARNING_RES = (
    re.compile(r"\bwarn\b", re.IGNORECASE),
    re.compile(r"\bwarning\b", re.IGNORECASE),
    re.compile(r"\bdeprecated\b", re.IGNORECASE),
)
_INSTALL_SKIP_RES = (
    re.compile(r"⸨", re.IGNORECASE),
    re.compile(r"^\s*\u280b", re.IGNORECASE),
    re.compile(r"timing\s", re.IGNORECASE),
    re.compile(r"^npm timing", re.IGNORECASE),
    re.compile(r"idealTree", re.IGNORECASE),
)

_LINT_LINE_RE = re.compile(r"^(\S+):(\d+):(\d+):\s+([A-Z]\d+)\s+(.*)", re.MULTILINE)
_PROGRESS_PCT_LINE_RE = re.compile(r"^\s*\d+%\s*$")
_PROGRESS_DOTS_LINE_RE = re.compile(r"^\s*[.·]+\s*$")

# Results of shutil.which("rtk") by search path, kept for a limited time
_RTK_WHICH_LOCK = threading.Lock()
_RTK_WHICH_CACHE: OrderedDict[tuple[str, str, int], tuple[object, Optional[str], float]] = (
    OrderedDict()
)
_RTK_WHICH_CACHE_MAX = 8
_RTK_WHICH_NEGATIVE_TTL_S = 60.0
_RTK_WHICH_POSITIVE_TTL_S = 300.0
_REAL_SHUTIL_WHICH = shutil.which


def _cached_which_rtk() -> Optional[str]:
    """Return the path of ``rtk``, cached until it expires or the search path changes."""
    which_fn = shutil.which
    key = (os.environ.get("PATH", ""), os.environ.get("PATHEXT", ""), id(which_fn))
    now = time.monotonic()
    with _RTK_WHICH_LOCK:
        entry = _RTK_WHICH_CACHE.get(key)
        if entry is not None:
            cached_fn, resolved, expires_at = entry
            still_valid = cached_fn is which_fn and now < expires_at
            if still_valid and resolved is not None and which_fn is _REAL_SHUTIL_WHICH:
                still_valid = os.path.isfile(resolved)
            if still_valid:
                _RTK_WHICH_CACHE.move_to_end(key)
                return resolved
            del _RTK_WHICH_CACHE[key]

    resolved = which_fn("rtk")
    ttl = _RTK_WHICH_POSITIVE_TTL_S if resolved is not None else _RTK_WHICH_NEGATIVE_TTL_S
    expires_at = time.monotonic() + ttl
    with _RTK_WHICH_LOCK:
        _RTK_WHICH_CACHE[key] = (which_fn, resolved, expires_at)
        _RTK_WHICH_CACHE.move_to_end(key)
        while len(_RTK_WHICH_CACHE) > _RTK_WHICH_CACHE_MAX:
            _RTK_WHICH_CACHE.popitem(last=False)
    return resolved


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

# If the log_output strategy saves less than this percentage of the characters, and the
# caller allows the generic fallback, the generic strategy is tried as well.
_LOG_FALLBACK_MAX_SAVINGS_PCT = 5.0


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


class CLIOutputOptimizer:
    """Detects the type of command output and filters it.

    Usage::

        optimizer = CLIOutputOptimizer()
        result = optimizer.filter(raw_output)
        print(result.filtered_text)
        print(f"{result.compression_pct:.1f}% compression")
    """

    def __init__(
        self,
        tee_store: Optional["TeeStore"] = None,
        extractive_adapter: Optional["ExtractiveLoRAAdapter"] = None,
    ):
        self._tee_store = tee_store
        self._extractive_adapter = extractive_adapter
        self._rule_engine = self._load_rule_engine()

    @staticmethod
    def _load_rule_engine() -> Optional[FilterRuleEngine]:
        """Load the project rules, or the global rules of the user if there are none."""
        engine = FilterRuleEngine()
        project = engine.load_project_rules(".")
        user = engine.load_user_rules()
        return engine if project.rules or user.rules else None

    def filter(
        self,
        text: str,
        command_hint: Optional[str] = None,
        fallback_strategy: Optional[str] = None,
    ) -> FilterResult:
        """Detect the type of *text* and apply the strategy for it.

        Args:
            text:         Raw CLI output to filter.
            command_hint: Optional override for the detected command type.
                          May be a built-in strategy key or a command matched by a TOML rule.
            fallback_strategy: Optional :data:`STRATEGY_MAP` key that is applied when the
                          type is ``"unknown"``. ``command_detected`` stays ``"unknown"``
                          and ``strategy_applied`` names the fallback. With ``"generic"``,
                          ``log_output`` uses the generic strategy as well if its own
                          strategy saves less than 5% of the characters and the generic
                          result is smaller. Other types always use their own strategy.
                          With ``None``, output of unknown type is not changed, unless the
                          optimizer has an extractive adapter.

        Returns:
            A :class:`FilterResult` with the filtered text and metadata.
        """
        if not text:
            return FilterResult(
                original_text=text,
                filtered_text=text,
                original_lines=0,
                filtered_lines=0,
                command_detected="unknown",
                strategy_applied="passthrough",
            )

        original_lines = len(text.splitlines())

        if len(text) < _MIN_FILTER_CHARS and not command_hint:
            return FilterResult(
                original_text=text,
                filtered_text=text,
                original_lines=original_lines,
                filtered_lines=original_lines,
                command_detected="unknown",
                strategy_applied="passthrough",
            )

        command_type = command_hint if command_hint in STRATEGY_MAP else self.detect_command(text)
        rule = None
        if self._rule_engine:
            rule = self._rule_engine.find_rule(command_hint or command_type)
            if rule is None and command_hint and command_hint != command_type:
                rule = self._rule_engine.find_rule(command_type)

        # A custom rule needs the original output, so it excludes the external program.
        rtk_result = self._try_rtk(text) if rule is None else None
        if rtk_result is not None:
            filtered_lines = len(rtk_result.splitlines())
            return FilterResult(
                original_text=text,
                filtered_text=rtk_result,
                original_lines=original_lines,
                filtered_lines=filtered_lines,
                command_detected=command_hint or "rtk",
                strategy_applied="rtk",
            )

        working_text = text
        if _ANSI_RE.search(working_text):
            working_text = self._strip_ansi(working_text)
            if command_type == "ansi_output" and rule is None:
                filtered_lines = len(working_text.splitlines())
                return FilterResult(
                    original_text=text,
                    filtered_text=working_text,
                    original_lines=original_lines,
                    filtered_lines=filtered_lines,
                    command_detected=command_type,
                    strategy_applied="_strip_ansi",
                )
            # Without the ANSI codes another type can match.
            if command_hint is None:
                command_type = self.detect_command(working_text)

        strategy_name = STRATEGY_MAP.get(command_type)
        if command_type == "unknown" and fallback_strategy and fallback_strategy in STRATEGY_MAP:
            strategy_name = STRATEGY_MAP[fallback_strategy]
        extra_metadata: dict = {}
        if (
            command_type == "unknown"
            and self._extractive_adapter is not None
            and (fallback_strategy in (None, "extractive"))
        ):
            lora_res = self._extractive_adapter.prune(working_text)
            filtered_text = lora_res.text
            applied = "extractive_lora" if lora_res.used_lora else "extractive_fallback"
            extra_metadata["extractiveness_ratio"] = lora_res.extractiveness_ratio
            extra_metadata["lora_cache_hit"] = lora_res.cache_hit
            if lora_res.fallback_reason:
                extra_metadata["lora_fallback_reason"] = lora_res.fallback_reason
        elif strategy_name and strategy_name != "_strip_ansi":
            strategy_fn = getattr(self, strategy_name)
            filtered_text = strategy_fn(working_text)
            applied = strategy_name
            # _log_dedup collapses only identical consecutive lines. It has no effect on
            # stack traces and on logs with changing timestamps, which the generic
            # strategy handles.
            if (
                command_type == "log_output"
                and fallback_strategy == "generic"
                and _char_savings_pct(working_text, filtered_text) < _LOG_FALLBACK_MAX_SAVINGS_PCT
            ):
                generic_text = self._generic_conservative(working_text)
                if len(generic_text) < len(filtered_text):
                    filtered_text = generic_text
                    applied = "_log_dedup+_generic_conservative"
        else:
            filtered_text = working_text
            applied = "passthrough"

        if rule is not None:
            rule_result = rule.apply(filtered_text)
            if rule_result != filtered_text:
                filtered_text = rule_result
                applied = f"{applied}+user_rules"

        filtered_lines = len(filtered_text.splitlines())
        result = FilterResult(
            original_text=text,
            filtered_text=filtered_text,
            original_lines=original_lines,
            filtered_lines=filtered_lines,
            command_detected=command_type,
            strategy_applied=applied,
            metadata=extra_metadata,
        )

        # Save the original output, so that it can be retrieved later.
        if self._tee_store and result.compression_pct > 0:
            tee_id = self._tee_store.store(
                original_text=text,
                compressed_text=filtered_text,
                compression_pct=result.compression_pct,
                source="cli_optimizer",
                command_hint=command_type,
            )
            if tee_id:
                result.metadata["tee_id"] = tee_id

        return result

    def detect_command(self, text: str) -> str:
        """Detect the type of CLI output from its content.

        Returns a command-type string that maps to a strategy in
        :data:`STRATEGY_MAP`, or ``"unknown"`` when no pattern matches.
        """
        if "diff --git" in text:
            return "git_diff"
        if _PYTEST_SUMMARY_RE.search(text[-400:]):
            return "test_output"
        if any(p in text for p in ["modified:", "new file:", "deleted:", "Untracked files:"]):
            return "git_status"
        if (
            "CONTAINER" in text or "IMAGE" in text or "REPOSITORY" in text
        ) and _DETECT_DOCKER_RE.search(text):
            return "docker_output"
        if ("PASSED" in text or "FAILED" in text) and _DETECT_TEST_PAIR_RE.search(text):
            return "test_output"
        if (
            (not text.isascii() or "passed" in text.lower() or "failed" in text.lower())
            and _DETECT_TEST_COUNT_RE.search(text)
            and _DETECT_TEST_SUMMARY_RE.search(text)
        ):
            return "test_output"
        if any(p in text for p in ["added", "packages in", "Successfully installed", "up to date"]):
            return "install_output"
        # Lint comes before tree and JSON, because "file:line:col: CODE" lines can match those.
        if ":" in text and _DETECT_LINT_RE.search(text):
            return "lint_output"
        # Logs come before JSON, because repeated log lines may start with "[".
        lines = text.splitlines()
        if len(lines) > 10 and len(set(lines)) < len(lines) * 0.7:
            return "log_output"
        if text.lstrip().startswith(("{", "[")):
            return "json_output"
        if "\x1b[" in text:
            return "ansi_output"
        if (
            "%" in text or "\r" in text or "⠋" in text or "⠙" in text or "⠹" in text
        ) and _DETECT_PROGRESS_RE.search(text):
            return "progress_output"
        if any(c in text for c in ["├──", "└──"]) or (
            text.count("/") > 3 and text.count("/") > text.count("\n") * 0.8
        ):
            return "tree_output"
        return "unknown"

    def _strip_ansi(self, text: str) -> str:
        """Remove ANSI escape codes and carriage returns from *text*."""
        text = _ANSI_RE.sub("", text)
        text = text.replace("\r", "")
        return text

    def _git_diff_stats(self, text: str) -> str:
        """Summarize a ``git diff`` as a preview of the changes per file."""
        files: list[dict] = []
        current_file: dict | None = None
        insertions = 0
        deletions = 0

        for line in text.splitlines():
            if line.startswith("diff --git "):
                parts = line.split(" b/", 1)
                current_file = {
                    "name": parts[1].strip() if len(parts) == 2 else "?",
                    "adds": 0,
                    "dels": 0,
                    "lines": [],
                }
                files.append(current_file)
            elif line.startswith("rename from ") and current_file:
                current_file["rename_from"] = line[len("rename from ") :]
            elif line.startswith("+") and not line.startswith("+++"):
                insertions += 1
                if current_file:
                    current_file["adds"] += 1
                    if len(current_file["lines"]) < 3:
                        current_file["lines"].append(line)
            elif line.startswith("-") and not line.startswith("---"):
                deletions += 1
                if current_file:
                    current_file["dels"] += 1
                    if len(current_file["lines"]) < 3:
                        current_file["lines"].append(line)

        file_count = len(files)
        noun = "file" if file_count == 1 else "files"
        output_parts: list[str] = []

        for f in files:
            rename = f" (renamed from {f['rename_from']})" if "rename_from" in f else ""
            header = f"[{f['name']}] (+{f['adds']} -{f['dels']}){rename}"
            output_parts.append(header)
            for ln in f["lines"]:
                output_parts.append(f"  {ln}")
            extra = (f["adds"] + f["dels"]) - len(f["lines"])
            if extra > 0:
                output_parts.append(f"  ... +{extra} more changes")

        output_parts.append(
            f"{file_count} {noun} changed, +{insertions} insertions, -{deletions} deletions"
        )
        return "\n".join(output_parts)

    def _git_status_compact(self, text: str) -> str:
        """Group ``git status`` output by modification type."""
        groups: dict[str, list[str]] = {
            "Modified": [],
            "New": [],
            "Deleted": [],
            "Renamed": [],
        }

        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("modified:"):
                path = stripped[len("modified:") :].strip()
                groups["Modified"].append(path)
            elif stripped.startswith("new file:"):
                path = stripped[len("new file:") :].strip()
                groups["New"].append(path)
            elif stripped.startswith("deleted:"):
                path = stripped[len("deleted:") :].strip()
                groups["Deleted"].append(path)
            elif stripped.startswith("renamed:"):
                path = stripped[len("renamed:") :].strip()
                groups["Renamed"].append(path)

        output_lines: list[str] = []
        for label, paths in groups.items():
            if paths:
                names = ", ".join(paths)
                output_lines.append(f"{label} ({len(paths)}): {names}")
        return "\n".join(output_lines) if output_lines else text

    def _test_failure_focus(self, text: str) -> str:
        """Keep the failures and the summary of test output.

        For pytest, the failures come from the ``FAILURES`` section: the test name and the
        assertion lines (``E`` and ``>``). At most 5 failures are listed.
        """
        lines = text.splitlines()

        in_failures = False
        failures: list[dict] = []
        current_failure: dict | None = None
        summary_line: Optional[str] = None

        for line in lines:
            stripped = line.strip()
            if _TEST_FAILURES_HEADER_RE.match(stripped):
                in_failures = True
                continue
            if in_failures and _TEST_FAILURES_END_RE.match(stripped):
                in_failures = False
                continue
            if _TEST_BANNER_SUMMARY_RE.search(stripped):
                summary_line = line
                continue
            if _DETECT_TEST_COUNT_RE.search(stripped):
                summary_line = line
                continue

            if in_failures:
                m = _TEST_NAME_DELIM_RE.match(stripped)
                if m:
                    current_failure = {"name": m.group(1), "assertions": []}
                    failures.append(current_failure)
                    continue
                if current_failure is not None:
                    if stripped.startswith("E ") or stripped.startswith("> "):
                        if len(current_failure["assertions"]) < 5:
                            current_failure["assertions"].append(stripped)

        if failures:
            result_parts: list[str] = []
            shown = failures[:5]
            for f in shown:
                result_parts.append(f"FAILED {f['name']}")
                for a in f["assertions"]:
                    result_parts.append(f"  {a}")
            if len(failures) > 5:
                result_parts.append(f"... +{len(failures) - 5} more failures")
            if summary_line:
                result_parts.append(summary_line)
            return "\n".join(result_parts)

        # Other test runners: keep the lines that report a failure.
        failure_lines: list[str] = []
        is_pytest = any("PASSED" in ln or "FAILED" in ln for ln in lines)
        is_jest = any("✓" in ln or "✗" in ln for ln in lines)
        is_cargo = any(" ok" in ln or "FAILED" in ln for ln in lines)

        for line in lines:
            if is_pytest and "FAILED" in line:
                failure_lines.append(line)
            elif is_jest and "✗" in line:
                failure_lines.append(line)
            elif is_cargo and "FAILED" in line:
                failure_lines.append(line)

        result_parts = failure_lines[:5]
        if len(failure_lines) > 5:
            result_parts.append(f"... +{len(failure_lines) - 5} more failures")
        if summary_line:
            result_parts.append(summary_line)

        if not result_parts:
            return text

        return "\n".join(result_parts)

    def _install_summary(self, text: str) -> str:
        """Keep the warnings and the summary line of a package installation."""
        lines = text.splitlines()
        kept: list[str] = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            if any(p.search(stripped) for p in _INSTALL_SKIP_RES):
                continue
            if any(p.search(stripped) for p in _INSTALL_SUMMARY_RES):
                kept.append(line)
                continue
            if any(p.search(stripped) for p in _INSTALL_WARNING_RES):
                kept.append(line)
                continue

        return "\n".join(kept) if kept else text

    def _lint_group(self, text: str) -> str:
        """Group lint output by rule code, with counts per file.

        Accepts the JSON format of ruff and ESLint and ``file:line:col: CODE message`` lines.
        """
        try:
            data = json.loads(text)
            if isinstance(data, list) and data and all(isinstance(item, dict) for item in data):
                code_counts: Counter = Counter()
                file_counts: Counter = Counter()
                code_desc: dict[str, str] = {}
                fixable_count = 0
                issues: list[dict] = []
                for item in data:
                    if isinstance(item.get("messages"), list):  # ESLint groups by file.
                        path = item.get("filePath")
                        issues += [{"filePath": path, **message} for message in item["messages"]]
                    else:
                        issues.append(item)
                for item in issues:
                    code = item.get("code") or item.get("ruleId") or "unknown"
                    msg = item.get("message", "")
                    filename = item.get("filename") or item.get("filePath") or "?"
                    code_counts[code] += 1
                    file_counts[filename] += 1
                    if code not in code_desc:
                        code_desc[code] = msg[:80]
                    if item.get("fix") or item.get("fixable"):
                        fixable_count += 1

                output_lines: list[str] = []
                output_lines.append(f"Lint: {len(issues)} issues in {len(file_counts)} files")
                output_lines.append("")
                output_lines.append("By rule:")
                for code, count in code_counts.most_common():
                    output_lines.append(f"  {code} ({count}x): {code_desc.get(code, '')}")
                output_lines.append("")
                output_lines.append("By file:")
                for filename, count in file_counts.most_common(10):
                    output_lines.append(f"  {filename}: {count} issues")
                if len(file_counts) > 10:
                    output_lines.append(f"  ... +{len(file_counts) - 10} more files")
                if fixable_count:
                    output_lines.append(f"\n{fixable_count} auto-fixable (use --fix)")
                return "\n".join(output_lines)
        except (ValueError, TypeError, RecursionError):
            pass

        matches = _LINT_LINE_RE.findall(text)

        if not matches:
            return text

        code_counts = Counter()
        file_counts = Counter()
        code_desc = {}
        for filename, _line, _col, code, desc in matches:
            code_counts[code] += 1
            file_counts[filename] += 1
            if code not in code_desc:
                code_desc[code] = desc.strip()[:80]

        output_lines = []
        output_lines.append(f"Lint: {len(matches)} issues in {len(file_counts)} files")
        output_lines.append("")
        output_lines.append("By rule:")
        for code, count in code_counts.most_common():
            output_lines.append(f"  {code} ({count}x): {code_desc[code]}")
        output_lines.append("")
        output_lines.append("By file:")
        for filename, count in file_counts.most_common(10):
            output_lines.append(f"  {filename}: {count} issues")
        if len(file_counts) > 10:
            output_lines.append(f"  ... +{len(file_counts) - 10} more files")

        for line in text.splitlines():
            if not _LINT_LINE_RE.match(line) and line.strip():
                if not any(line.strip().startswith(p) for p in ["Found ", "All checks"]):
                    continue
                output_lines.append(line)

        return "\n".join(output_lines)

    def _log_dedup(self, text: str) -> str:
        """Collapse consecutive identical lines."""
        lines = text.splitlines()
        if not lines:
            return text

        output: list[str] = []
        current_line = lines[0]
        run_count = 1

        for line in lines[1:]:
            if line == current_line:
                run_count += 1
            else:
                if run_count > 1:
                    output.append(f"{current_line} (repeated {run_count} times)")
                else:
                    output.append(current_line)
                current_line = line
                run_count = 1

        if run_count > 1:
            output.append(f"{current_line} (repeated {run_count} times)")
        else:
            output.append(current_line)

        return "\n".join(output)

    def _docker_compact(self, text: str) -> str:
        """Compact the output of ``docker ps``, ``docker images`` and ``docker logs``.

        Containers are listed with name, image and status, images with tag and size.
        Repeated log lines are collapsed.
        """
        lines = text.splitlines()
        if not lines:
            return text

        header = lines[0]

        # docker ps: CONTAINER ID  IMAGE  COMMAND  CREATED  STATUS  PORTS  NAMES
        if "CONTAINER ID" in header and "IMAGE" in header:
            output_parts: list[str] = [f"Docker containers ({len(lines) - 1}):"]
            for row in lines[1:]:
                cols = row.split()
                if len(cols) >= 7:
                    name = cols[-1]
                    image = cols[1]
                    status_start = row.find("Up") if "Up" in row else row.find("Exited")
                    if status_start >= 0:
                        status_end = row.find("  ", status_start + 1)
                        status = row[status_start : status_end if status_end > 0 else None].strip()
                    else:
                        status = "?"
                    output_parts.append(f"  {name}: {image} [{status}]")
                elif row.strip():
                    output_parts.append(f"  {row.strip()}")
            return "\n".join(output_parts)

        # docker images: REPOSITORY  TAG  IMAGE ID  CREATED  SIZE
        if "REPOSITORY" in header and "TAG" in header:
            output_parts = [f"Docker images ({len(lines) - 1}):"]
            for row in lines[1:]:
                cols = row.split()
                if len(cols) >= 5:
                    repo = cols[0]
                    tag = cols[1]
                    size = cols[-1]
                    output_parts.append(f"  {repo}:{tag} ({size})")
                elif row.strip():
                    output_parts.append(f"  {row.strip()}")
            return "\n".join(output_parts)

        return self._log_dedup(text)

    def _json_structure(self, text: str) -> str:
        """Describe JSON by its keys and types.

        Arrays show the first item and the number of items.
        """
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            return text

        def _schema(obj: object, depth: int = 0, max_depth: int = 3) -> str:
            indent = "  " * depth
            if depth >= max_depth:
                return f"{indent}..."

            if isinstance(obj, list):
                total = len(obj)
                if total == 0:
                    return f"{indent}[] (empty)"
                first_schema = _schema(obj[0], depth + 1, max_depth)
                if total == 1:
                    return f"{indent}[1 item]:\n{first_schema}"
                return f"{indent}[{total} items, showing first]:\n{first_schema}\n{indent}... +{total - 1} more"

            if isinstance(obj, dict):
                if not obj:
                    return f"{indent}{{}} (empty)"
                lines: list[str] = []
                for key, value in obj.items():
                    if isinstance(value, str):
                        val_preview = value[:80] + ("..." if len(value) > 80 else "")
                        lines.append(f'{indent}{key}: "{val_preview}"')
                    elif isinstance(value, bool):
                        lines.append(f"{indent}{key}: {str(value).lower()}")
                    elif isinstance(value, (int, float)):
                        lines.append(f"{indent}{key}: {value}")
                    elif value is None:
                        lines.append(f"{indent}{key}: null")
                    elif isinstance(value, list):
                        if len(value) > 1:
                            lines.append(
                                f"{indent}{key}: [{len(value)} items, +{len(value) - 1} more]"
                            )
                        else:
                            lines.append(f"{indent}{key}: [{len(value)} items]")
                        if value and depth < max_depth - 1:
                            lines.append(_schema(value[0], depth + 2, max_depth))
                    elif isinstance(value, dict):
                        lines.append(f"{indent}{key}: {{{len(value)} keys}}")
                    else:
                        lines.append(f"{indent}{key}: <{type(value).__name__}>")
                return "\n".join(lines)

            if isinstance(obj, str):
                preview = obj[:80] + ("..." if len(obj) > 80 else "")
                return f'{indent}"{preview}"'
            return f"{indent}{obj}"

        return _schema(data)

    def _tree_compress(self, text: str) -> str:
        """Group the files of tree-like output by directory."""
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        clean_paths: list[str] = []
        for line in lines:
            path = line.lstrip("├─└│ \t")
            if path:
                clean_paths.append(path)

        if not clean_paths:
            return text

        dir_files: dict[str, list[str]] = {}
        for path in clean_paths:
            if "/" in path:
                parts = path.rsplit("/", 1)
                directory = parts[0] + "/"
                filename = parts[1]
            else:
                directory = "./"
                filename = path
            dir_files.setdefault(directory, []).append(filename)

        output_lines: list[str] = []
        for directory, files in sorted(dir_files.items()):
            if len(files) == 1:
                output_lines.append(f"{directory}{files[0]}")
            else:
                output_lines.append(f"{directory} ({len(files)} files): {', '.join(files)}")

        return "\n".join(output_lines)

    def _progress_strip(self, text: str) -> str:
        """Remove lines with carriage returns, percentages, spinners or only dots."""
        result_lines: list[str] = []
        for line in text.splitlines():
            if "\r" in line:
                continue
            stripped = line.strip()
            if _PROGRESS_PCT_LINE_RE.match(line):
                continue
            if stripped and all(c in _SPINNER_CHARS or c.isspace() for c in stripped):
                continue
            if stripped and stripped[0] in _SPINNER_CHARS:
                continue
            if _PROGRESS_DOTS_LINE_RE.match(line):
                continue
            result_lines.append(line)

        return "\n".join(result_lines)

    def _generic_conservative(self, text: str) -> str:
        """Filter output of unknown type with conservative rules.

        The rules run in this order:

            1. Drop lines that contain only progress.
            2. Collapse consecutive identical lines.
            3. Collapse runs of 5 or more lines that differ only in their timestamps to the
               first and last line, unless a line contains a distinct identifier.
            4. In blocks of more than 8 stack frames, keep the first 5 and the last 2.
            5. Collapse three or more consecutive blank lines into one.
            6. Drop lines that contain only a timestamp and a log level.

        Structured lines and lines of more than ``_MAX_COLLAPSE_LINE_CHARS`` characters are
        never collapsed. Carriage returns within a line stay, because they can separate
        fields.
        """
        lines = text.replace("\r\n", "\n").split("\n")
        if not lines:
            return text
        lines = _strip_progress_noise_lines(lines)
        lines = _collapse_exact_dup_runs(lines)
        lines = _collapse_masked_near_dup_runs(lines)
        lines = _elide_stack_frame_blocks(lines)
        lines = _collapse_blank_runs(lines)
        lines = _drop_timestamp_only_lines(lines)
        return "\n".join(lines)

    def _try_rtk(self, text: str) -> Optional[str]:
        """Filter *text* with the external ``rtk`` program.

        Returns ``None`` if the program is missing or fails, or if *text* is too short.
        """
        if len(text) <= _RTK_MIN_CHARS:
            return None
        try:
            rtk_path = _cached_which_rtk()
            if not rtk_path:
                return None
            proc = subprocess.run(
                [rtk_path, "--json"],
                input=text,
                capture_output=True,
                text=True,
                timeout=5,
            )
            if proc.returncode != 0:
                return None
            payload = json.loads(proc.stdout)
            return payload.get("filtered") or payload.get("output") or None
        except Exception:
            return None
