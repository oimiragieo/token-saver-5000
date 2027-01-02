"""Filters for the output of test runners, package managers, linters, Git, Docker and ``tree``.

Each function receives the complete output and returns a shorter text. Lines that report a problem
are always kept (see ``cli_problem_lines``), also when they come from another command.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any

from .cli_generic_cleanup import _SPINNER_CHARS
from .cli_problem_lines import find_problems, is_problem, missing_problems, shorten

# Tests

# Failures that are shown with their assertions. Others are listed with their name and message.
_MAX_DETAILED_FAILURES = 5
_MAX_ASSERTION_LINES = 5

_PYTEST_DETAILS_RE = re.compile(r"^=+ (?:FAILURES|ERRORS) =+$")
_PYTEST_SECTION_RE = re.compile(r"^=+ .+ =+$")
# "____ test_name ____". The separator "_ _ _ _" between two frames has the same form.
_PYTEST_NAME_RE = re.compile(r"^_+ (.*[^_ ].*) _+$")
_PYTEST_LOCATION_RE = re.compile(r"^\S+:\d+: ")
_PYTEST_ENTRY_RE = re.compile(r"^(?:FAILED|ERROR) ([^\s:]+\.\w+(?:::.*?)?)(?: - .*)?$")
_PYTEST_VERBOSE_RE = re.compile(r"^(\S+::.+?) (?:FAILED|ERROR)\b")
PYTEST_PASSED_RE = re.compile(r"^(?:PASSED \S+::|\S+::.+? PASSED\b)", re.MULTILINE)
_TEST_COUNT_RE = re.compile(
    r"\d\s+(?:passed|failed)\b|^Ran \d+ tests?\b|^(?:ok|FAIL)\s+\S+\s+(?:\(cached\)|[\d.]+s)",
    re.IGNORECASE,
)


def filter_test_output(text: str) -> str:
    """Keep the failures, other reported problems and the summary lines of test output."""
    failures: list[dict[str, Any]] = []
    unnamed: list[str] = []  # Failures of pytest --tb=line
    entries: list[str] = []  # Lines of the short test summary of pytest
    other: list[str] = []
    in_details = False
    current: dict[str, Any] | None = None

    for line in text.splitlines():
        stripped = line.strip()
        if _PYTEST_DETAILS_RE.match(stripped):
            in_details = True
            current = None
        elif _PYTEST_SECTION_RE.match(stripped):
            in_details = False
            other.append(line)
        elif not in_details:
            (entries if _PYTEST_ENTRY_RE.match(line) else other).append(line)
        elif name := _PYTEST_NAME_RE.match(stripped):
            current = {"name": name.group(1), "lines": [], "location": None}
            failures.append(current)
        elif current is None:
            if _PYTEST_LOCATION_RE.match(line):
                unnamed.append(line)
        elif stripped.startswith(("E ", "> ")):
            if len(current["lines"]) < _MAX_ASSERTION_LINES:
                current["lines"].append(f"  {stripped}")
        elif _PYTEST_LOCATION_RE.match(line):
            current["location"] = f"  {stripped}"

    result: list[str] = []
    titles: list[str] = []
    for number, failure in enumerate(failures):
        title = _take_entry(entries, failure["name"])
        if number < _MAX_DETAILED_FAILURES:
            result += [title, *failure["lines"]]
            if failure["location"]:
                result.append(failure["location"])
        else:
            titles.append(title)
    result += shorten(titles + entries, "failures") + shorten(unnamed, "failures")

    shown = "\n".join(result)
    names = {failure["name"] for failure in failures}
    counts = [line for line in other if _TEST_COUNT_RE.search(line)]
    rest = []
    for line in other:
        verbose = _PYTEST_VERBOSE_RE.match(line)
        if verbose:
            node = verbose.group(1)
            if node in shown or node.partition("::")[2].replace("::", ".") in names:
                continue
        rest.append(line)
    # The counts are at the end and do not reduce the number of problems that are shown.
    counted = set(counts)
    result += missing_problems((line for line in rest if line not in counted), result)
    result += counts[-10:]
    if not counts and (passed := len(PYTEST_PASSED_RE.findall(text))):
        result.append(f"{passed} passed")
    return "\n".join(result) if result else text


def _take_entry(entries: list[str], name: str) -> str:
    """Remove and return the summary entry of a failure, or return a title without it.

    The summary contains the file and the message: ``FAILED tests/test_a.py::TestA::test_b - ...``.
    The title of the details is ``TestA.test_b``, ``ERROR at setup of TestA.test_b`` or
    ``ERROR collecting tests/test_a.py``.
    """
    wanted = re.sub(r"^ERROR (?:at \w+ of|collecting) ", "", name).replace("::", ".")
    for index, entry in enumerate(entries):
        match = _PYTEST_ENTRY_RE.match(entry)
        node = match.group(1) if match else ""
        if wanted in (node, node.partition("::")[2].replace("::", ".")):
            return entries.pop(index)
    return name if name.startswith("ERROR ") else f"FAILED {name}"


# Package managers

_INSTALL_KEPT_RE = re.compile(
    r"\badded\s+\d+\s+(?:\w+\s+)?packages?\b|Successfully installed|\bup to date\b"
    r"|already satisfied|vulnerabilit|\bwarn(?:ing)?\b|\bdeprecated\b",
    re.IGNORECASE,
)
_INSTALL_PROGRESS_RE = re.compile(r"⸨|^\s*⠋|^npm timing|idealTree", re.IGNORECASE)


def filter_install_output(text: str) -> str:
    """Keep the warnings, the errors and the summary of a package installation."""
    lines = [
        line
        for line in text.splitlines()
        if is_problem(line) or not _INSTALL_PROGRESS_RE.search(line)
    ]
    problems = set(find_problems(lines))
    result = [line for line in lines if line.rstrip() in problems or _INSTALL_KEPT_RE.search(line)]
    return "\n".join(result) if result else text


# Linters

LINT_LINE_RE = re.compile(
    r"^((?:[A-Za-z]:)?[^\s:]+):(\d+):\d+:\s+([A-Z]+\d+|invalid-syntax|SyntaxError):?\s+(.*)"
)
_MAX_LOCATIONS = 5
_MAX_MESSAGES = 10  # For each rule
_NUMBER_RE = re.compile(r"\b\d+\b")


def filter_lint_output(text: str) -> str:
    """Group lint output by rule, with the number of issues per file.

    Accepts the JSON format of ruff and ESLint and ``file:line:col: CODE message`` lines. Other
    lines are kept.
    """
    issues = _json_lint_issues(text)
    other: list[str] = []
    if issues is None:
        issues = []
        for line in text.splitlines():
            if match := LINT_LINE_RE.match(line):
                path, row, code, message = match.groups()
                issues.append({"path": path, "line": row, "code": code, "message": message})
            elif line.strip():
                other.append(line)
    if not issues:
        return text

    rules: dict[str, list[dict[str, Any]]] = {}
    for issue in issues:
        rules.setdefault(issue["code"], []).append(issue)
    files = Counter(issue["path"] for issue in issues)

    result = [f"Lint: {len(issues)} issues in {len(files)} files", "", "By rule:"]
    for code, found in sorted(rules.items(), key=lambda item: -len(item[1])):
        # Messages that differ only in a number, such as the length of a line, belong together.
        messages: dict[str, list[dict[str, Any]]] = {}
        for issue in found:
            messages.setdefault(_NUMBER_RE.sub("#", issue["message"]), []).append(issue)
        title = f"  {code} ({len(found)}x):"
        if len(messages) == 1:
            result.append(f"{title} {found[0]['message'].strip()[:80]}")
            result += [f"    {places}" for places in _list_places(found)]
            continue
        result.append(title)
        lines = [
            ": ".join([same[0]["message"].strip()[:80], *_list_places(same)])
            for same in messages.values()
        ]
        result += [f"    {line}" for line in shorten(lines, "messages", _MAX_MESSAGES)]
    result += ["", "By file:"]
    result += [f"  {path}: {count} issues" for path, count in files.most_common(10)]
    if len(files) > 10:
        result.append(f"  ... +{len(files) - 10} more files")
    fixable = sum(1 for issue in issues if issue.get("fixable"))
    if fixable:
        result.append(f"\n{fixable} auto-fixable (use --fix)")
    return "\n".join(result + shorten(other, "other lines"))


def _list_places(issues: list[dict[str, Any]]) -> list[str]:
    """Return one text with the first locations of the issues, or no text if none has a line."""
    places = [f"{issue['path']}:{issue['line']}" for issue in issues if issue["line"]]
    if not places:
        return []
    more = len(places) - _MAX_LOCATIONS
    return [", ".join(places[:_MAX_LOCATIONS]) + (f", +{more} more" if more > 0 else "")]


def _json_lint_issues(text: str) -> list[dict[str, Any]] | None:
    """Return the issues of a JSON report, or None if the text is not one."""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError):
        return None
    if not isinstance(data, list) or not all(isinstance(item, dict) for item in data):
        return None
    issues = []
    for item in data:
        # ESLint groups the messages by file.
        messages = item["messages"] if isinstance(item.get("messages"), list) else [item]
        for message in messages:
            if not isinstance(message, dict):
                return None
            location = message.get("location")
            issues.append(
                {
                    "path": item.get("filename") or item.get("filePath") or "?",
                    "line": (
                        location.get("row") if isinstance(location, dict) else message.get("line")
                    ),
                    "code": str(message.get("code") or message.get("ruleId") or "unknown"),
                    "message": str(message.get("message") or ""),
                    "fixable": bool(message.get("fix") or message.get("fixable")),
                }
            )
    return issues


# Git

_HUNK_RE = re.compile(r"^@@ -\d+(?:,(\d+))? \+\d+(?:,(\d+))? @@")
_DIFF_NOTE_RE = re.compile(
    r"(new|deleted) file mode|rename from (.+)|new (mode \d+)|Binary files? .* differ"
    r"|GIT binary patch"
)
_DIFF_HEADER_RE = re.compile(
    r"index |--- |\+\+\+ |old mode |similarity index |dissimilarity index |rename to "
    r"|copy from |copy to |\\ No newline"
)
_BINARY_DATA_RE = re.compile(r"^(?:(?:literal|delta) \d+|\S{6,})$")
_PREVIEW_LINES = 3


def filter_git_diff(text: str) -> str:
    """Summarize a diff: the files, the number of changed lines and the first changes of each file.

    Lines outside the diff, such as the message of a commit, are kept.
    """
    result: list[str | dict[str, Any]] = []
    current: dict[str, Any] | None = None
    old_lines = new_lines = 0  # Lines that are left in the current hunk

    for line in text.splitlines():
        if old_lines > 0 or new_lines > 0:
            marker = line[:1]
            if marker in ("+", "-") and current is not None:
                current["adds" if marker == "+" else "dels"] += 1
                if len(current["lines"]) < _PREVIEW_LINES:
                    current["lines"].append(f"  {line}")
            if marker in ("+", "-", "\\", " ", ""):
                old_lines -= marker in ("-", " ", "")
                new_lines -= marker in ("+", " ", "")
                continue
            old_lines = new_lines = 0  # The hunk is shorter than its header states.
        if line.startswith("diff --git "):
            name = _diff_name(line.removeprefix("diff --git "))
            current = {"name": name, "adds": 0, "dels": 0, "lines": [], "notes": []}
            result.append(current)
        elif current is None:
            result.append(line)
        elif hunk := _HUNK_RE.match(line):
            old_lines, new_lines = (int(count) if count else 1 for count in hunk.groups())
        elif note := _DIFF_NOTE_RE.match(line):
            if note.group(1):
                current["notes"].append(f"{note.group(1)} file")
            elif note.group(2):
                current["notes"].append(f"renamed from {note.group(2)}")
            elif note.group(3):
                current["notes"].append(note.group(3))
            else:
                current["notes"].append("binary")
        elif "binary" in current["notes"] and _BINARY_DATA_RE.match(line):
            continue
        elif not _DIFF_HEADER_RE.match(line):
            result.append(line)

    files = [item for item in result if isinstance(item, dict)]
    adds = sum(file["adds"] for file in files)
    dels = sum(file["dels"] for file in files)
    noun = "file" if len(files) == 1 else "files"
    output: list[str] = []
    for item in result:
        if isinstance(item, dict):
            output += _describe_file(item)
        elif item.strip() or (output and output[-1].strip()):
            output.append(item)
    output.append(f"{len(files)} {noun} changed, +{adds} insertions, -{dels} deletions")
    return "\n".join(output)


def _describe_file(file: dict[str, Any]) -> list[str]:
    notes = f" ({', '.join(file['notes'])})" if file["notes"] else ""
    result = [f"[{file['name']}] (+{file['adds']} -{file['dels']}){notes}", *file["lines"]]
    extra = file["adds"] + file["dels"] - len(file["lines"])
    if extra > 0:
        result.append(f"  ... +{extra} more changes")
    return result


def _diff_name(names: str) -> str:
    """Return the new name of a file from ``a/old b/new``, with or without prefixes and quotes."""
    if names.endswith('"'):
        # Git quotes names with special characters and writes their bytes as octal numbers.
        new = names[:-1].rpartition(' "')[2] if ' "' in names else names.strip('"')
        quoted = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), new)
        quoted = quoted.replace('\\"', '"').replace("\\\\", "\\")
        new = quoted.encode("latin-1", "replace").decode("utf-8", "replace")
        return re.sub(r"^[a-z]/", "", new)
    middle = len(names) // 2
    if names[middle : middle + 1] == " ":
        old, new = names[:middle], names[middle + 1 :]
        if old == new:  # git diff --no-prefix
            return new
        if old[1:2] == "/" and old[2:] == new[2:]:
            return new[2:]
    parts = re.split(r" [a-z]/", names, maxsplit=1)
    return parts[1] if len(parts) == 2 else names


_STATUS_RE = re.compile(
    r"(modified|new file|deleted|renamed|copied|typechange|both modified|both added|both deleted"
    r"|(?:added|deleted) by (?:us|them)):\s+(\S.*)$"
)
_STATUS_LABELS = {"new file": "New"}
_MAX_STATUS_NAMES = 50


def filter_git_status(text: str) -> str:
    """Group the files of ``git status`` by their state. Other lines are kept, except the hints."""
    groups: dict[str, list[str]] = {}
    other: list[str] = []
    section = ""
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if not line[0].isspace():
            section = stripped
            if not stripped.endswith(":"):
                other.append(stripped.partition(" (use ")[0])
        elif stripped.startswith("("):
            continue
        elif match := _STATUS_RE.match(stripped):
            state, name = match.groups()
            label = _STATUS_LABELS.get(state, state.capitalize())
            if section == "Changes to be committed:":
                label = f"Staged {label.lower()}"
            elif section == "Unmerged paths:":
                label = f"Conflict, {label.lower()}"
            groups.setdefault(label, []).append(name)
        elif section in ("Untracked files:", "Ignored files:"):
            groups.setdefault(section.removesuffix(" files:"), []).append(stripped)
        else:
            other.append(line)
    if not groups:
        return text
    for label, names in groups.items():
        shown = ", ".join(shorten(names, "files", _MAX_STATUS_NAMES))
        other.append(f"{label} ({len(names)}): {shown}")
    return "\n".join(other)


# Docker

_CONTAINER_ROW_RE = re.compile(r"^[0-9a-f]{12,64}\s")
_IMAGE_ID_RE = re.compile(r"^(?:sha256:)?[0-9a-f]{12,64}$")


def filter_docker_tables(text: str) -> str | None:
    """List containers with name, image and status, and images with tag and size.

    Returns None if the text does not start with a table of ``docker ps`` or ``docker images``.
    Lines after the table are kept.
    """
    header, *rows = text.splitlines()
    if "CONTAINER ID" in header and "IMAGE" in header:
        columns = {name: header.find(name) for name in ("STATUS", "NAMES")}
        found = []
        other = []
        for row in rows:
            if _CONTAINER_ROW_RE.match(row) and len(row.split()) >= 3:
                status = "?"
                if 0 < columns["STATUS"] < len(row):
                    status = re.split(r"\s{2,}", row[columns["STATUS"] :])[0].strip()
                name = row.split()[-1] if columns["NAMES"] > 0 else row.split()[0]
                found.append(f"  {name}: {row.split()[1]} [{status}]")
            elif row.strip():
                other.append(row)
        return "\n".join([f"Docker containers ({len(found)}):", *found, *other])

    if "REPOSITORY" in header and "TAG" in header and "SIZE" in header:
        found = []
        other = []
        for row in rows:
            cells = re.split(r"\s{2,}", row.strip())
            if len(cells) >= 5 and _IMAGE_ID_RE.match(cells[2]):
                found.append(f"  {cells[0]}:{cells[1]} ({cells[-1]})")
            elif row.strip():
                other.append(row)
        return "\n".join([f"Docker images ({len(found)}):", *found, *other])
    return None


# Trees and lists of paths

_TREE_ENTRY_RE = re.compile(r"^([│|\s]*)(?:├|└)[─┬\s]*(.+)$")
_PATH_LINE_RE = re.compile(r"^[^\s:\"'<>|]+$")


def is_path_list(text: str) -> bool:
    """Whether nearly every line is a path, as in the output of ``find``."""
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    paths = sum(1 for line in lines if "/" in line and _PATH_LINE_RE.match(line))
    return len(lines) > 3 and paths >= 0.9 * len(lines)


def filter_tree(text: str) -> str:
    """Group the files of ``tree`` or of a list of paths by directory."""
    has_branches = "├" in text or "└" in text
    directories: dict[str, list[str]] = {}
    title: list[str] = []
    other: list[str] = []
    parents: list[tuple[int, str]] = []  # Column and path of the open directories
    entries: list[tuple[str, str]] = []
    for line in text.splitlines():
        if match := _TREE_ENTRY_RE.match(line):
            column = match.start(2)
            while parents and parents[-1][0] >= column:
                parents.pop()
            parent = parents[-1][1] if parents else "./"
            name = match.group(2).strip()
            entries.append((parent, name))
            prefix = "" if parent == "./" else parent
            parents.append((column, f"{prefix}{name.rstrip('/')}/"))
        elif not has_branches and _PATH_LINE_RE.match(line.strip()):
            directory, slash, name = line.strip().rstrip("/").rpartition("/")
            entries.append((f"{directory}/" if slash else "./", name))
        elif line.strip():
            (other if entries else title).append(line)
            parents.clear()

    opened = {parent for parent, _ in entries}
    for parent, name in entries:
        path = f"{name.rstrip('/')}/" if parent == "./" else f"{parent}{name.rstrip('/')}/"
        files = directories.setdefault(parent, [])
        if path not in opened and f"./{path}" not in opened:
            files.append(name)

    result = []
    for directory, files in directories.items():
        if len(files) == 1:
            result.append(f"{directory}{files[0]}")
        elif files:
            result.append(f"{directory} ({len(files)} files): {', '.join(files)}")
    return "\n".join([*title, *result, *other]) if result else text


# Progress

_PERCENT_LINE_RE = re.compile(r"^\s*\d+%\s*$")
_DOTS_LINE_RE = re.compile(r"^\s*[.·]+\s*$")


def filter_progress(text: str) -> str:
    """Remove lines that show a percentage, a spinner or only dots."""
    result = []
    for line in text.splitlines():
        stripped = line.strip()
        if _PERCENT_LINE_RE.match(line) or _DOTS_LINE_RE.match(line):
            continue
        if stripped and stripped[0] in _SPINNER_CHARS:
            message = stripped.lstrip("".join(_SPINNER_CHARS)).strip()
            if is_problem(message):
                result.append(message)
            continue
        result.append(line)
    return "\n".join(result)
