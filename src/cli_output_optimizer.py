"""Filter the output of command-line programs before it enters the context window.

The optimizer detects the type of the output and applies a strategy for it:

    git_diff        summary per file with insertions and deletions
    git_status      files grouped by type of change
    test_output     failures and the summary lines
    install_output  warnings, errors and the summary, without progress lines
    lint_output     issues grouped by rule code, with counts and locations
    json_output     keys and types, with a preview of arrays
    ansi_output     text without ANSI escape codes and carriage returns
    progress_output text without percentage, spinner and ellipsis lines
    tree_output     files grouped by directory
    log_output      consecutive identical lines collapsed into one
    docker_output   containers or images in compact form
    generic         conservative rules for output of unknown type, applied only
                    with ``filter(..., fallback_strategy="generic")``
    unknown         no change, unless ``fallback_strategy`` is set

The filters for tests, installations, Git, linters, Docker, trees and progress are in
``cli_output_filters``. They keep every line that reports a problem.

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
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .cli_generic_cleanup import (
    _char_savings_pct,
    _collapse_blank_runs,
    _collapse_exact_dup_runs,
    _collapse_masked_near_dup_runs,
    _drop_timestamp_only_lines,
    _elide_stack_frame_blocks,
    _strip_progress_noise_lines,
)
from .cli_output_filters import (
    PYTEST_PASSED_RE,
    filter_docker_tables,
    filter_git_diff,
    filter_git_status,
    filter_install_output,
    filter_lint_output,
    filter_progress,
    filter_test_output,
    filter_tree,
    is_path_list,
)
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
        compression_pct: Percentage of the characters that were removed. 0.0 for an empty text.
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
        self.compression_pct = _char_savings_pct(self.original_text, self.filtered_text)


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

# Colors and cursor movements, titles and links, character sets, and single-character codes
_ANSI_RE = re.compile(
    r"\x1b(?:\[[0-?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][0-9A-Za-z]|[=>78A-Z\\^_])"
)


_DETECT_DOCKER_RE = re.compile(r"CONTAINER\s+ID|IMAGE\s+COMMAND|REPOSITORY\s+TAG")
# The summary line of pytest, for example "=== 12 passed, 1 warning in 0.34s ==="
_PYTEST_SUMMARY_RE = re.compile(
    r"^=+ (?:\d+ [a-z]+, ){0,8}\d+ (?:passed|failed|errors?|skipped|deselected|xfailed|xpassed)\b"
    r"[^\n=]{0,200} =+\s*$",
    re.MULTILINE,
)
_DETECT_TEST_PAIR_RE = re.compile(r"\b(PASSED|FAILED)\b.*\b(PASSED|FAILED)\b")
_DETECT_TEST_COUNT_RE = re.compile(r"\d\s+(?:passed|failed)", re.IGNORECASE)
_DETECT_TEST_SUMMARY_RE = re.compile(r"(?:passed|failed).*(?:passed|failed)", re.IGNORECASE)
_DETECT_LINT_RE = re.compile(
    r"^(?:[A-Za-z]:)?[^\s:]+:\d+:\d+:(?:.*(?i:error|warning)|[ \t]+[A-Z]+\d+\b)", re.MULTILINE
)
_DETECT_GIT_STATUS_RE = re.compile(
    r"^Untracked files:|^Changes (?:to be committed|not staged for commit):|^Unmerged paths:"
    r"|^[ \t]+(?:modified|new file|deleted|renamed|both modified):[ \t]+\S",
    re.MULTILINE,
)
_DETECT_INSTALL_RE = re.compile(
    r"^added \d+ packages?\b|\bpackages? in \d|^Successfully installed |^up to date\b"
    r"|^Requirement already satisfied:",
    re.MULTILINE,
)
# JSON keys whose values are shown in full, up to the number of characters
_ERROR_KEY_RE = re.compile(r"error|exception|failure", re.IGNORECASE)
_MAX_ERROR_CHARS = 1000
_DETECT_PROGRESS_RE = re.compile(r"\d%|\r|⠋|⠙|⠹")

# Results of shutil.which("rtk") by search path, kept for a limited time
_RTK_WHICH_LOCK = threading.Lock()
_RTK_WHICH_CACHE: OrderedDict[tuple[str, str, int], tuple[object, str | None, float]] = (
    OrderedDict()
)
_RTK_WHICH_CACHE_MAX = 8
_RTK_WHICH_NEGATIVE_TTL_S = 60.0
_RTK_WHICH_POSITIVE_TTL_S = 300.0
_REAL_SHUTIL_WHICH = shutil.which


def _cached_which_rtk() -> str | None:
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


# If the log_output strategy saves less than this percentage of the characters, and the
# caller allows the generic fallback, the generic strategy is tried as well.
_LOG_FALLBACK_MAX_SAVINGS_PCT = 5.0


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
        tee_store: TeeStore | None = None,
        extractive_adapter: ExtractiveLoRAAdapter | None = None,
    ):
        self._tee_store = tee_store
        self._extractive_adapter = extractive_adapter
        self._rule_engine = self._load_rule_engine()

    @staticmethod
    def _load_rule_engine() -> FilterRuleEngine | None:
        """Load the project rules, or the global rules of the user if there are none."""
        engine = FilterRuleEngine()
        project = engine.load_project_rules(".")
        user = engine.load_user_rules()
        return engine if project.rules or user.rules else None

    def filter(
        self,
        text: str,
        command_hint: str | None = None,
        fallback_strategy: str | None = None,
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

        # A custom rule is applied to the result of the built-in strategy, not of the external program.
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
        if _PYTEST_SUMMARY_RE.search(text):
            return "test_output"
        if _DETECT_GIT_STATUS_RE.search(text):
            return "git_status"
        if (
            "CONTAINER" in text or "IMAGE" in text or "REPOSITORY" in text
        ) and _DETECT_DOCKER_RE.search(text):
            return "docker_output"
        if ("PASSED" in text or "FAILED" in text) and (
            _DETECT_TEST_PAIR_RE.search(text) or len(PYTEST_PASSED_RE.findall(text)) >= 3
        ):
            return "test_output"
        if (
            (not text.isascii() or "passed" in text.lower() or "failed" in text.lower())
            and _DETECT_TEST_COUNT_RE.search(text)
            and _DETECT_TEST_SUMMARY_RE.search(text)
        ):
            return "test_output"
        if _DETECT_INSTALL_RE.search(text):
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
        if "├─" in text or "└─" in text or is_path_list(text):
            return "tree_output"
        return "unknown"

    def _strip_ansi(self, text: str) -> str:
        """Remove ANSI escape codes, and replace carriage returns with line breaks."""
        return _ANSI_RE.sub("", text).replace("\r\n", "\n").replace("\r", "\n")

    _git_diff_stats = staticmethod(filter_git_diff)
    _git_status_compact = staticmethod(filter_git_status)
    _test_failure_focus = staticmethod(filter_test_output)
    _install_summary = staticmethod(filter_install_output)
    _lint_group = staticmethod(filter_lint_output)
    _tree_compress = staticmethod(filter_tree)
    _progress_strip = staticmethod(filter_progress)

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
        """Compact the output of ``docker ps`` and ``docker images``, and repeated log lines."""
        return filter_docker_tables(text) or self._log_dedup(text)

    def _json_structure(self, text: str) -> str:
        """Describe JSON by its keys and types.

        Arrays show the first item and the number of items. Errors are shown with their content.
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
                    if value and isinstance(value, (dict, list)) and _ERROR_KEY_RE.search(key):
                        content = json.dumps(value, ensure_ascii=False)
                        suffix = "..." if len(content) > _MAX_ERROR_CHARS else ""
                        lines.append(f"{indent}{key}: {content[:_MAX_ERROR_CHARS]}{suffix}")
                    elif isinstance(value, str):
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

    def _try_rtk(self, text: str) -> str | None:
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
                check=False,
            )
            if proc.returncode != 0:
                return None
            payload = json.loads(proc.stdout)
            return payload.get("filtered") or payload.get("output") or None
        except Exception:
            return None
