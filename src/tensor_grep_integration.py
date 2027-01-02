"""Optional use of the tensor-grep command line tool (``tg``) for code search.

Without the tool, the functions return an empty result with ``available=False``. When the tool
fails, they return an empty result with ``available=True``, and :func:`code_search` also returns the
error. Version 1.8.0 or later is required.

These functions run the commands of the tool:

* :func:`get_repo_map`: ``tg map``
* :func:`code_search`: ``tg <pattern>``
* :func:`ast_search`: ``tg run``
* :func:`get_context_render`: ``tg context-render``
* :func:`scan_ruleset`: ``tg scan``
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from concurrent import futures
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

_TG_ARG_MAX_LEN = 512
_MAX_STREAM_BYTES = 10 * 1024 * 1024  # Largest output of the tool that is read, in bytes
_MAX_STREAM_MATCHES = 5000  # Largest number of matches that is returned
_MAX_ERROR_BYTES = 500  # Largest part of an error message of the tool that is returned


class TgInputError(ValueError):
    """An argument is not safe to pass to the tool."""


def sanitize_tg_positional(value: str | None, *, field_name: str = "argument") -> str:
    """Return a positional argument without surrounding spaces, or raise TgInputError.

    The tool would read a value with a leading dash as an option (argument injection, CWE-88).
    """
    if value is None:
        raise TgInputError(f"{field_name}: required")
    v = value.strip()
    if not v:
        raise TgInputError(f"{field_name}: must not be empty")
    if len(v) > _TG_ARG_MAX_LEN:
        raise TgInputError(f"{field_name}: too long ({len(v)} > {_TG_ARG_MAX_LEN} chars)")
    if "\x00" in v:
        raise TgInputError(f"{field_name}: null byte not allowed")
    if any(ord(ch) < 0x20 for ch in v):
        raise TgInputError(f"{field_name}: control characters not allowed")
    if v.startswith("-"):
        raise TgInputError(f"{field_name}: must not start with '-', to prevent argument injection")
    return v


@dataclass
class RepoMapResult:
    """Result from ``get_repo_map()``."""

    path: str = ""
    files: list[str] = field(default_factory=list)
    symbols: list[dict[str, Any]] = field(default_factory=list)
    raw_json: dict = field(default_factory=dict)
    available: bool = True


@dataclass
class CodeSearchResult:
    """Result from ``code_search()``. ``error`` is the reason why a search failed."""

    pattern: str = ""
    matches: list[dict[str, Any]] = field(default_factory=list)
    total_matches: int = 0
    available: bool = True
    overflow: bool = False
    error: str = ""


@dataclass
class ASTSearchResult:
    """Result from ``ast_search()``."""

    pattern: str = ""
    matches: list[dict[str, Any]] = field(default_factory=list)
    total_matches: int = 0
    available: bool = True
    overflow: bool = False


@dataclass
class ContextRenderResult:
    """Result from ``get_context_render()``.

    ``ranked_files`` contains one dictionary with ``path``, ``score`` and ``snippets`` per file.
    ``render`` is the text for a prompt, and ``raw_json`` the complete response of the tool.
    """

    query: str = ""
    ranked_files: list[dict[str, Any]] = field(default_factory=list)
    render: str = ""
    raw_json: dict = field(default_factory=dict)
    available: bool = True


@dataclass
class ScanFinding:
    """Single finding from ``tg scan``."""

    rule_id: str = ""
    severity: str = ""
    path: str = ""
    line: int = 0
    message: str = ""
    fingerprint: str = ""
    evidence: str = ""


@dataclass
class ScanResult:
    """Result from ``scan_ruleset()``."""

    path: str = ""
    ruleset: str = ""
    findings: list[ScanFinding] = field(default_factory=list)
    total_findings: int = 0
    available: bool = True


def is_available() -> bool:
    """Return whether the ``tg`` command is installed."""
    return shutil.which("tg") is not None


def get_repo_map(directory: str | Path, timeout: float = 30.0) -> RepoMapResult:
    """Return the files and symbols of a directory (``tg map --json``)."""
    if not is_available():
        return RepoMapResult(path=str(directory), available=False)

    try:
        result = subprocess.run(
            ["tg", "map", "--json", str(directory)],
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            return RepoMapResult(path=str(directory), available=True)

        data = json.loads(result.stdout)
        return RepoMapResult(
            path=str(directory),
            files=data.get("files", []),
            symbols=data.get("symbols", []),
            raw_json=data,
            available=True,
        )
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return RepoMapResult(path=str(directory), available=True)


def _read_search_matches(
    stream: IO[str], max_bytes: int, max_matches: int
) -> tuple[list[dict[str, Any]], bool]:
    """Read matches until a limit is reached, and return them with whether it was.

    A line of the output contains one match or a list of matches.
    """
    matches: list[dict[str, Any]] = []
    remaining = max_bytes
    while line := stream.readline(max(1, remaining + 1)):
        remaining -= len(line.encode("utf-8"))
        if remaining < 0:
            return matches, True
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        for match in obj if isinstance(obj, list) else [obj]:
            if not isinstance(match, dict):
                continue
            if len(matches) >= max_matches:
                return matches, True
            matches.append(match)
    return matches, False


def code_search(
    pattern: str,
    directory: str | Path,
    use_index: bool = True,
    timeout: float = 30.0,
    max_bytes: int = _MAX_STREAM_BYTES,
    max_matches: int = _MAX_STREAM_MATCHES,
) -> CodeSearchResult:
    """Search for *pattern* under *directory* (``tg <pattern> --ndjson``).

    A pattern of several words matches lines with any of them. The output is read while the
    tool runs, because a large output would otherwise block it. ``overflow`` is True when the
    search stopped at ``max_bytes`` or ``max_matches``.
    """
    if not is_available():
        return CodeSearchResult(pattern=pattern, available=False)

    try:
        sanitized_pattern = sanitize_tg_positional(pattern, field_name="pattern")
        sanitized_dir = sanitize_tg_positional(str(directory), field_name="directory")

        terms = sanitized_pattern.split()
        if len(terms) > 1:
            tg_pattern = "|".join(re.escape(t) for t in terms)
        else:
            tg_pattern = sanitized_pattern

        cmd = ["tg", tg_pattern, sanitized_dir, "--ndjson"]
        if use_index:
            cmd.append("--index")

        deadline = time.monotonic() + timeout
        with tempfile.TemporaryFile() as messages:
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=messages,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            result: futures.Future[tuple[list[dict[str, Any]], bool]] = futures.Future()

            def read_matches() -> None:
                # This thread closes the pipe. Closing it in the calling thread could block beyond
                # the timeout.
                try:
                    assert proc.stdout is not None
                    with proc.stdout as stream:
                        parsed = _read_search_matches(stream, max_bytes, max_matches)
                    result.set_result(parsed)
                except Exception as exc:
                    result.set_exception(exc)

            reader = threading.Thread(target=read_matches, daemon=True)
            try:
                reader.start()
                matches, overflow = result.result(timeout=max(0, deadline - time.monotonic()))
                if overflow:
                    proc.kill()
                proc.wait(timeout=max(0, deadline - time.monotonic()))
            except (futures.TimeoutError, subprocess.TimeoutExpired):
                proc.kill()
                proc.wait()
                error = f"The search did not finish within {timeout:g} seconds"
                return CodeSearchResult(pattern=pattern, error=error)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()
                if reader.ident is None and proc.stdout:
                    proc.stdout.close()
                elif reader.is_alive():
                    reader.join(timeout=0.2)

            if proc.returncode != 0 and not overflow:
                messages.seek(0)
                error = messages.read(_MAX_ERROR_BYTES).decode("utf-8", errors="replace").strip()
                # Like grep, the tool ends with 1 and without a message when nothing matches.
                if error or proc.returncode != 1:
                    error = error or f"tensor-grep failed with exit code {proc.returncode}"
                    return CodeSearchResult(pattern=pattern, error=error)

        return CodeSearchResult(
            pattern=pattern,
            matches=matches,
            total_matches=len(matches),
            available=True,
            overflow=overflow,
        )
    except (OSError, TgInputError) as exc:
        return CodeSearchResult(pattern=pattern, error=f"The search was not started: {exc}")


def ast_search(
    pattern: str,
    directory: str | Path,
    lang: str | None = None,
    timeout: float = 30.0,
    max_bytes: int = _MAX_STREAM_BYTES,
) -> ASTSearchResult:
    """Search for a syntax pattern (``tg run <pattern> <directory> --json``).

    ``overflow`` is True, and the matches are empty, when the output exceeds ``max_bytes``.
    """
    if not is_available():
        return ASTSearchResult(pattern=pattern, available=False)

    try:
        sanitized_pattern = sanitize_tg_positional(pattern, field_name="pattern")
        sanitized_dir = sanitize_tg_positional(str(directory), field_name="directory")

        cmd = ["tg", "run", sanitized_pattern, sanitized_dir, "--json"]
        if lang:
            sanitized_lang = sanitize_tg_positional(lang, field_name="lang")
            cmd.extend(["--lang", sanitized_lang])

        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if len(result.stdout.encode("utf-8", errors="replace")) > max_bytes:
            return ASTSearchResult(pattern=pattern, available=True, overflow=True)

        if result.returncode != 0:
            return ASTSearchResult(pattern=pattern, available=True)

        data = json.loads(result.stdout)
        matches = data.get("matches", [])
        return ASTSearchResult(
            pattern=pattern,
            matches=matches,
            total_matches=data.get("total_matches", len(matches)),
            available=True,
        )
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError, TgInputError):
        return ASTSearchResult(pattern=pattern, available=True)


def get_context_render(
    directory: str | Path,
    query: str,
    *,
    max_files: int = 20,
    max_sources: int | None = None,
    max_symbols_per_file: int | None = None,
    max_render_chars: int | None = None,
    max_tokens: int | None = None,
    render_profile: str = "llm",
    optimize_context: bool = True,
    timeout: float = 60.0,
) -> ContextRenderResult:
    """Return the most relevant files for a query and a text for a prompt.

    The function runs ``tg context-render --json``. The limits that are ``None`` are not passed, so
    the defaults of the tool apply.

    Args:
        directory: Root of the repository, or one of its directories.
        query: Search query.
        max_files: Maximum number of files.
        max_sources: Maximum number of source snippets per file.
        max_symbols_per_file: Maximum number of symbols per file.
        max_render_chars: Maximum number of characters in the text.
        max_tokens: Maximum number of tokens, as estimated by the tool.
        render_profile: ``"full"``, ``"compact"`` or ``"llm"``.
        optimize_context: Whether the tool shortens the context.
        timeout: Maximum run time in seconds.
    """
    if not is_available():
        return ContextRenderResult(query=query, available=False)

    cmd = [
        "tg",
        "context-render",
        "--json",
        "--query",
        query,
        "--max-files",
        str(max_files),
        "--render-profile",
        render_profile,
        str(directory),
    ]
    if max_sources is not None:
        cmd.extend(["--max-sources", str(max_sources)])
    if max_symbols_per_file is not None:
        cmd.extend(["--max-symbols-per-file", str(max_symbols_per_file)])
    if max_render_chars is not None:
        cmd.extend(["--max-render-chars", str(max_render_chars)])
    if max_tokens is not None:
        cmd.extend(["--max-tokens", str(max_tokens)])
    if not optimize_context:
        cmd.append("--no-optimize-context")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        if result.returncode != 0:
            return ContextRenderResult(query=query, available=True)

        data = json.loads(result.stdout)
        return ContextRenderResult(
            query=query,
            ranked_files=data.get("ranked_files", []),
            render=data.get("render", ""),
            raw_json=data,
            available=True,
        )
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return ContextRenderResult(query=query, available=True)


def scan_ruleset(
    path: str | Path,
    ruleset: str,
    *,
    language: str | None = None,
    include_evidence: bool = False,
    baseline: str | Path | None = None,
    timeout: float = 60.0,
) -> ScanResult:
    """Check files against a set of rules (``tg scan --json --ruleset <ruleset>``).

    Args:
        path: File or directory to scan.
        ruleset: Name of a built-in set such as ``"secrets"``, or path of a ``.toml`` file.
        language: Check only files in this language.
        include_evidence: Whether to include the code of each finding.
        baseline: File with known findings, which are left out of the result.
        timeout: Maximum run time in seconds.
    """
    if not is_available():
        return ScanResult(path=str(path), ruleset=ruleset, available=False)

    cmd = [
        "tg",
        "scan",
        "--json",
        "--ruleset",
        ruleset,
        "--path",
        str(path),
    ]
    if language:
        cmd.extend(["--language", language])
    if include_evidence:
        cmd.append("--include-evidence-snippets")
    if baseline is not None:
        cmd.extend(["--baseline", str(baseline)])

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            encoding="utf-8",
            errors="replace",
            check=False,
        )
        # The tool exits with 1 when it has findings.
        if result.returncode not in (0, 1):
            return ScanResult(path=str(path), ruleset=ruleset, available=True)

        data = json.loads(result.stdout)
        raw_findings = data.get("findings", [])
        findings = [
            ScanFinding(
                rule_id=f.get("rule_id", ""),
                severity=f.get("severity", ""),
                path=f.get("path", ""),
                line=int(f.get("line", 0)),
                message=f.get("message", ""),
                fingerprint=f.get("fingerprint", ""),
                evidence=f.get("evidence", ""),
            )
            for f in raw_findings
        ]
        return ScanResult(
            path=str(path),
            ruleset=ruleset,
            findings=findings,
            total_findings=data.get("total_findings", len(findings)),
            available=True,
        )
    except (subprocess.TimeoutExpired, json.JSONDecodeError, OSError):
        return ScanResult(path=str(path), ruleset=ruleset, available=True)
