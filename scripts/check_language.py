"""Report wording that does not follow the writing standard of this repository.

The standard is described in docs/getting-started/CONTRIBUTING.md. The check reads documentation,
docstrings, comments and messages. It does not read sample data in tests, generated indexes or the
benchmark corpus.

Usage:
    python scripts/check_language.py [path ...]
"""

from __future__ import annotations

import ast
import io
import re
import subprocess
import sys
import tokenize
from pathlib import Path
from typing import NamedTuple
from collections.abc import Iterator

ROOT = Path(__file__).resolve().parents[1]

RULES: dict[str, re.Pattern[str]] = {
    "first person": re.compile(
        r"(?<![\w'\"./-])(?:[Ww]e|[Oo]ur|[Oo]urs|[Ll]et's|I'm|I've|I'll|[Ww]e'(?:re|ve|ll))(?![\w=(/])"
    ),
    "contraction": re.compile(
        r"\b(?:\w+n't|(?:it|that|there|here|what|who)'s|(?:you|they)'(?:re|ll|ve))\b", re.I
    ),
    "exclamation mark": re.compile(r"[A-Za-z]{2}!(?=\s|$)"),
    "emoji": re.compile("[\U0001f300-\U0001faff\u2600-\u26ff\u2705\u274c\u2b50]"),
    "informal word": re.compile(
        r"\b(?:stuff|kinda|gonna|wanna|awesome|cool|nuke[ds]?|blow(?:s|n)? up|hacky|crap|dumb|silly"
        r"|stupid|insane|crazy|sneaky|oops|magically|sweet spot|under the hood|out of the box"
        r"|bake[ds]? in|footgun|foot-gun|dogfood\w*|barf|slurp|choke[sd]?|kill switch|happy path"
        r"|basically|obviously|actually|really|simply|just|super|pretty much|a bunch of|a ton of"
        r"|bare bones|low-hanging|smoke out|play nice(?:ly)?|lie[sd]? about|garbage|junk|blessed)\b",
        re.I,
    ),
    "promotional word": re.compile(
        r"\b(?:seamless(?:ly)?|effortless(?:ly)?|blazing(?:ly)?|lightning[- ]fast|game[- ]chang\w+"
        r"|cutting[- ]edge|state[- ]of[- ]the[- ]art|revolutionary|world[- ]class|battle[- ]tested"
        r"|rock[- ]solid|best[- ]in[- ]class|supercharg\w+|unleash\w*|next[- ]gen\w*|powerful"
        r"|massive(?:ly)?|dramatic(?:ally)?|leverag(?:e|es|ed|ing)|enterprise[- ]grade)\b",
        re.I,
    ),
    "non-inclusive term": re.compile(
        r"\b(?:(?:black|white)[- ]?list\w*|sanity|dummy|dummies|slaves?|man[- ]hours?)\b", re.I
    ),
    "capitals for emphasis": re.compile(
        r"(?<![\w`\"'#:-])(?:NOT|NEVER|ALWAYS|ONLY|BEFORE|AFTER|EVERY|BOTH|SAME|VERY|REAL|WHY|MUST"
        r"|END|START)(?![\w`\"':-])"
    ),
    "work note": re.compile(
        r"\b(?:TODO|FIXME|XXX|HACK|WIP|NB)\b|\b(?:wave|sprint|phase) ?\d+\b", re.I
    ),
    "British spelling": re.compile(
        r"\b(?:behaviour|colour|neighbour|favour|honour|centre|catalogue|artefact|licence"
        r"|(?:normal|serial|organ|optim|initial|summar|recogn|token|custom|minim|maxim|prior"
        r"|util|synchron|categor|visual|memor|general|special|character|parallel|final|author)is"
        r"(?:e[ds]?|ing|ation)|analys(?:e[ds]?|ing)|cancelling|labelled|labelling|modelling)\w*\b",
        re.I,
    ),
}

# Words that carry a technical meaning in a file.
ALLOWED: dict[str, set[str]] = {}

# Files with sample dialogues. Their messages are data, so only docstrings and comments are read.
_SAMPLE_DATA = re.compile(
    r"^(?:tests|examples)/|^src/experience_synthesis\.py$|^scripts/benchmark_cuj"
)

_SKIPPED = re.compile(
    r"(?:^|/)claude\.md$|^benchmarks/corpus/|^tests/fixtures/|^LICENSE$|^NOTICE$"
    r"|^scripts/check_language\.py$|^tests/test_check_language\.py$"
)
_TEXT_SUFFIXES = {".md", ".yml", ".yaml", ".toml", ".sh", ".txt", ".example", ".in", ""}
_SEPARATOR = re.compile(r"^#\s*(?:noqa|type:|pragma|[-=]{5,})")


class Finding(NamedTuple):
    """One phrase that breaks a rule."""

    path: str
    line: int
    rule: str
    phrase: str

    def __str__(self) -> str:
        return f"{self.path}:{self.line}: {self.rule}: {self.phrase!r}"


def _is_message(value: str) -> bool:
    """Tell a sentence from an identifier, a regular expression or an SQL statement."""
    if "\\" in value or re.match(r"\s*(?:CREATE|SELECT|INSERT|DELETE|UPDATE|PRAGMA) ", value):
        return False
    return len(re.findall(r"\b[A-Za-z']{2,}\b", value)) >= 3


def python_prose(source: str, *, messages: bool = True) -> Iterator[tuple[int, str]]:
    """Yield the docstrings, comments and optionally messages of a Python file by line."""
    tree = ast.parse(source)
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            first = node.body[0] if node.body else None
            if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant):
                docstrings.add(id(first.value))
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if id(node) in docstrings or (messages and _is_message(node.value)):
                for offset, line in enumerate(node.value.split("\n")):
                    yield node.lineno + offset, line
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.COMMENT and not _SEPARATOR.match(token.string):
            yield token.start[0], token.string


def text_prose(source: str, *, comments_only: bool) -> Iterator[tuple[int, str]]:
    """Yield the text of a document without its code, or the comments of a configuration file."""
    fenced = False
    for number, line in enumerate(source.split("\n"), 1):
        if comments_only:
            found = re.search(r"(?:^|\s)#(?!!)\s?(.*)", line)
            if found:
                yield number, found.group(1)
            continue
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
        elif not fenced:
            yield number, re.sub(r"`[^`]*`|\]\([^)]*\)|https?://\S+", " ", line)


def check_file(path: str, source: str) -> list[Finding]:
    """Return the findings of one file. ``path`` is relative to the repository."""
    if path.endswith(".py"):
        prose = python_prose(source, messages=not _SAMPLE_DATA.search(path))
    else:
        prose = text_prose(source, comments_only=not path.endswith(".md"))
    allowed = ALLOWED.get(path, set())
    return [
        Finding(path, line, rule, match.group(0))
        for line, text in prose
        for rule, pattern in RULES.items()
        for match in pattern.finditer(re.sub(r"`[^`]*`", " ", text))
        if match.group(0).lower() not in allowed
    ]


def tracked_files() -> list[str]:
    """Return the files in version control that the standard covers."""
    listed = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [
        path
        for path in listed
        if (path.endswith(".py") or Path(path).suffix in _TEXT_SUFFIXES)
        and not _SKIPPED.search(path)
        and (ROOT / path).is_file()
    ]


def main(arguments: list[str]) -> int:
    """Check the given files and the tracked files in the given directories, or all tracked files."""
    findings = []
    paths = [argument for argument in arguments if not (ROOT / argument).is_dir()]
    directories = [
        f"{Path(argument).as_posix()}/" for argument in arguments if argument not in paths
    ]
    if directories or not arguments:
        paths += [
            path
            for path in tracked_files()
            if not arguments or "./" in directories or path.startswith(tuple(directories))
        ]
    for path in dict.fromkeys(paths):
        findings += check_file(path, (ROOT / path).read_text(encoding="utf-8"))
    for finding in findings:
        print(finding)
    print(f"{len(findings)} finding(s)", file=sys.stderr)
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
