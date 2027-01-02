"""Find the lines of command output that report a problem.

The filters in ``cli_output_filters`` remove most lines. They use this module, so that a shortened
output never hides an error.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

_PROBLEM_RE = re.compile(
    r"\b(?:errors?|fatal|panic(?:ked)?|exceptions?|traceback|critical|conflicts?|incompatible"
    r"|denied|aborted|refused|killed|unhealthy|timed out|fail(?:ed|s|ures?)?|cannot|could not"
    r"|unable to|not found|undefined|unresolved|missing|invalid|destroy(?:ed|ing)?"
    r"|vulnerabilit(?:y|ies)|segmentation fault)\b"
    r"|npm ERR!|\bERR_\w|(?:^|\s)[✕✗✘✖×❌●]\s",
    re.IGNORECASE,
)
_ERROR_CLASS_RE = re.compile(r"[a-z](?:Error|Exception)\b")
# "0 errors" and similar phrases report success.
_NO_PROBLEM_RE = re.compile(
    r"\b(?:0|no|zero) (?:\w+ )?(?:errors?|fail(?:ed|ures?)|vulnerabilities|conflicts?)\b",
    re.IGNORECASE,
)
# Names of passed tests can contain words such as "error".
_PASSED_RE = re.compile(r"\b(?:PASSED|XFAIL|SKIPPED)\b|(?:^|\s)[✓✔√]\s|\.\.\. ok$|--- PASS:")

# Locations and compared values. They belong to a problem that is reported shortly before them.
_DETAIL_RE = re.compile(
    r"^\s*(?:-->|at \S|File \"|(?:left|right|expected|received|actual|got|want)\b.{0,20}:|[^\s:]+\.\w+:\d+)",
    re.IGNORECASE,
)
_DETAIL_DISTANCE = 6

MAX_PROBLEM_LINES = 50


def is_problem(line: str) -> bool:
    """Whether a line reports an error, a failure or a conflict."""
    if _PASSED_RE.search(line) and "FAILED" not in line:
        return False
    line = _NO_PROBLEM_RE.sub("", line)
    return bool(_PROBLEM_RE.search(line) or _ERROR_CLASS_RE.search(line))


def find_problems(lines: Iterable[str]) -> list[str]:
    """Return the lines that report a problem and the details that follow them."""
    found = []
    distance = _DETAIL_DISTANCE
    for line in lines:
        if is_problem(line):
            found.append(line.rstrip())
            distance = 0
        else:
            distance += 1
            if distance <= _DETAIL_DISTANCE and _DETAIL_RE.match(line):
                found.append(line.rstrip())
    return found


def missing_problems(lines: Iterable[str], result: Iterable[str]) -> list[str]:
    """Return the problems in ``lines`` that ``result`` does not contain.

    After ``MAX_PROBLEM_LINES`` lines, the last entry states how many are left out.
    """
    present = {line.strip() for line in result}
    missing = [line for line in dict.fromkeys(find_problems(lines)) if line.strip() not in present]
    return shorten(missing, "lines with problems")


def shorten(items: list[str], noun: str, limit: int = MAX_PROBLEM_LINES) -> list[str]:
    """Return the first items, and the number of the others as the last entry."""
    if len(items) <= limit:
        return items
    return [*items[:limit], f"... +{len(items) - limit} more {noun}"]
