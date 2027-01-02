"""Calls of the command tg of tensor-grep and parsing of its output.

The subprocess calls are replaced, so tensor-grep does not have to be installed.
"""

from __future__ import annotations

import io
import json
import subprocess
from unittest.mock import MagicMock, patch

import pytest

from src.tensor_grep_integration import (
    ASTSearchResult,
    CodeSearchResult,
    ContextRenderResult,
    RepoMapResult,
    ScanFinding,
    ScanResult,
    ast_search,
    code_search,
    get_context_render,
    get_repo_map,
    is_available,
    scan_ruleset,
)


def _make_completed_process(stdout: str, returncode: int = 0) -> MagicMock:
    cp = MagicMock()
    cp.stdout = stdout
    cp.returncode = returncode
    return cp


def _make_popen(lines: list[str], returncode: int = 0) -> MagicMock:
    """Return a mock of Popen with the given lines as its output."""
    proc = MagicMock()
    proc.stdout = io.StringIO("\n".join(lines) + ("\n" if lines else ""))
    proc.returncode = returncode
    proc.wait = MagicMock(return_value=returncode)
    proc.kill = MagicMock()
    return proc


class TestIsAvailable:
    def test_is_available_with_tg_installed(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"):
            assert is_available() is True

    def test_is_available_without_tg(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value=None):
            assert is_available() is False


class TestGetRepoMap:
    def test_repo_map_not_available(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value=None):
            result = get_repo_map("/some/dir")

        assert isinstance(result, RepoMapResult)
        assert result.available is False
        assert result.files == []
        assert result.symbols == []

    def test_repo_map_parses_json(self) -> None:
        sample = json.dumps(
            {
                "files": ["src/main.py", "src/utils.py"],
                "symbols": [{"name": "main", "file": "src/main.py"}],
            }
        )
        cp = _make_completed_process(sample)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = get_repo_map("/repo")

        assert result.available is True
        assert result.files == ["src/main.py", "src/utils.py"]
        assert len(result.symbols) == 1
        assert result.symbols[0]["name"] == "main"

    def test_repo_map_timeout_returns_graceful_result(self) -> None:
        """A timeout gives an empty result. ``available`` stays true because the command exists."""
        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch(
                "src.tensor_grep_integration.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="tg", timeout=30),
            ),
        ):
            result = get_repo_map("/repo")

        assert result.available is True
        assert result.files == []


class TestCodeSearch:
    def test_code_search_not_available(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value=None):
            result = code_search("def main", "/repo")

        assert isinstance(result, CodeSearchResult)
        assert result.available is False
        assert result.matches == []

    def test_code_search_uses_ndjson_flag(self) -> None:
        proc = _make_popen([json.dumps({"file": "src/main.py", "line": 10, "text": "def main():"})])

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc) as mock_popen,
        ):
            code_search("def main", "/repo")

        cmd = mock_popen.call_args[0][0]
        assert "--ndjson" in cmd
        assert "--json" not in cmd

    def test_code_search_parses_ndjson_matches(self) -> None:
        match_obj = {"file": "src/main.py", "line": 10, "text": "def main():"}
        proc = _make_popen([json.dumps(match_obj)])

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc),
        ):
            result = code_search("def main", "/repo")

        assert result.available is True
        assert len(result.matches) == 1
        assert result.matches[0]["file"] == "src/main.py"

    def test_code_search_parses_multiple_ndjson_lines(self) -> None:
        """The output contains one match per line."""
        lines = [
            json.dumps({"file": "a.py", "line": 1}),
            json.dumps({"file": "b.py", "line": 2}),
            json.dumps({"file": "c.py", "line": 3}),
        ]
        proc = _make_popen(lines)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc),
        ):
            result = code_search("pattern", "/repo")

        assert result.available is True
        assert len(result.matches) == 3

    def test_code_search_with_index_flag(self) -> None:
        proc = _make_popen([])

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc) as mock_popen,
        ):
            code_search("foo", "/repo", use_index=True)

        cmd = mock_popen.call_args[0][0]
        assert "--index" in cmd

    def test_code_search_without_index_flag(self) -> None:
        proc = _make_popen([])

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc) as mock_popen,
        ):
            code_search("foo", "/repo", use_index=False)

        cmd = mock_popen.call_args[0][0]
        assert "--index" not in cmd

    def test_code_search_returns_pattern(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value=None):
            result = code_search("my_pattern", "/repo")

        assert result.pattern == "my_pattern"

    def test_code_search_skips_invalid_json_lines(self) -> None:
        lines = [
            "not-json-at-all",
            json.dumps({"file": "ok.py", "line": 5}),
            "{broken",
        ]
        proc = _make_popen(lines)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc),
        ):
            result = code_search("pattern", "/repo")

        assert result.available is True
        assert len(result.matches) == 1
        assert result.matches[0]["file"] == "ok.py"

    def test_code_search_timeout_returns_graceful_result(self) -> None:
        """A timeout gives an empty result.

        ``proc.wait`` is called twice. The call with a timeout fails, and the call after
        ``proc.kill`` returns the exit code.
        """
        proc = _make_popen([])
        proc.wait.side_effect = [subprocess.TimeoutExpired(cmd="tg", timeout=30), 0]

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc),
        ):
            result = code_search("pattern", "/repo")

        assert result.available is True
        assert result.matches == []
        assert "30 seconds" in result.error
        proc.kill.assert_called_once()

    @pytest.mark.parametrize(
        "exit_code, message, error",
        [
            (0, "", ""),
            (0, "warning: a file was skipped", ""),
            (1, "", ""),  # Like grep, the tool ends with 1 when nothing matches.
            (1, "error: index is damaged", "index is damaged"),
            (2, "regex parse error: unclosed group", "unclosed group"),
            (2, "", "exit code 2"),
        ],
    )
    def test_code_search_reports_a_failure(self, exit_code, message, error) -> None:
        def start(*_, stderr, **__):
            stderr.write(message.encode())
            return _make_popen([], returncode=exit_code)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", side_effect=start),
        ):
            result = code_search("handle(", "/repo")
        assert result.available and result.matches == []
        assert bool(result.error) == bool(error) and error in result.error

    def test_code_search_reports_a_command_that_cannot_start(self) -> None:
        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", side_effect=OSError("no memory")),
        ):
            assert "no memory" in code_search("pattern", "/repo").error

    def test_code_search_bounds_a_stalled_stdout_read(self) -> None:
        """The time limit also applies while the function waits for the first line of output."""
        import threading

        killed = threading.Event()

        class StalledPipe(io.StringIO):
            def readline(self, size=-1):
                if not killed.wait(2):
                    raise AssertionError("stdout stalled past the search deadline")
                return ""

        proc = _make_popen([])
        proc.stdout = StalledPipe()
        proc.kill.side_effect = killed.set
        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc),
        ):
            result = code_search("pattern", "/repo", timeout=0.1)
        assert result.available and result.matches == []
        proc.kill.assert_called_once()
        assert proc.stdout.closed

    def test_code_search_caps_a_single_array_of_matches(self) -> None:
        proc = _make_popen([json.dumps([{"file": "a.py"}, {"file": "b.py"}])])
        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc),
        ):
            result = code_search("pattern", "/repo", max_matches=1)
        assert result.overflow and result.total_matches == 1
        assert result.matches == [{"file": "a.py"}]

    def test_code_search_rejects_argument_injection(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"):
            # The pattern looks like an option of the command.
            res = code_search("--pre=/bin/sh", "/repo")
            assert res.available is True
            assert res.matches == []
            assert "must not start with '-'" in res.error

            # The pattern contains a control character.
            res = code_search("pattern\x00inject", "/repo")
            assert res.available is True
            assert res.matches == []

            res = code_search("", "/repo")
            assert res.available is True
            assert res.matches == []

            # The directory looks like an option of the command.
            res = code_search("pattern", "-malicious-dir")
            assert res.available is True
            assert res.matches == []

    def test_code_search_caps_output_bytes(self) -> None:
        line = json.dumps({"file": "huge.py", "content": "x" * 500})
        proc = _make_popen([line, line, line])

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.Popen", return_value=proc),
        ):
            result = code_search("pattern", "/repo", max_bytes=600)

        assert result.available is True
        assert result.overflow is True
        proc.kill.assert_called()

    def test_ast_search_rejects_argument_injection(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"):
            res = ast_search("--rewrite=attack", "/repo")
            assert res.available is True
            assert res.matches == []

            res = ast_search("pattern", "/repo", lang="--bad-flag")
            assert res.available is True
            assert res.matches == []

    def test_ast_search_caps_output_bytes(self) -> None:
        huge_stdout = json.dumps({"matches": [{"file": "f.py"}] * 100})
        cp = _make_completed_process(huge_stdout)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = ast_search("pattern", "/repo", max_bytes=20)

        assert result.available is True
        assert result.overflow is True


class TestASTSearch:
    def test_ast_search_not_available(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value=None):
            result = ast_search("class Foo", "/repo")

        assert isinstance(result, ASTSearchResult)
        assert result.available is False

    def test_ast_search_parses_matches(self) -> None:
        sample = json.dumps(
            {
                "matches": [
                    {"file": "src/models.py", "node": "class Foo"},
                ],
                "total_matches": 1,
            }
        )
        cp = _make_completed_process(sample)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = ast_search("class Foo", "/repo")

        assert result.available is True
        assert result.total_matches == 1
        assert result.matches[0]["node"] == "class Foo"

    def test_ast_search_with_lang(self) -> None:
        cp = _make_completed_process(json.dumps({"matches": [], "total_matches": 0}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            ast_search("class Foo", "/repo", lang="python")

        cmd = mock_run.call_args[0][0]
        assert "--lang" in cmd
        assert "python" in cmd

    def test_ast_search_without_lang(self) -> None:
        cp = _make_completed_process(json.dumps({"matches": [], "total_matches": 0}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            ast_search("class Foo", "/repo")

        cmd = mock_run.call_args[0][0]
        assert "--lang" not in cmd


class TestGetContextRender:
    def test_context_render_not_available(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value=None):
            result = get_context_render("/repo", "how does auth work")

        assert isinstance(result, ContextRenderResult)
        assert result.available is False
        assert result.ranked_files == []
        assert result.render == ""

    def test_context_render_parses_json(self) -> None:
        payload = {
            "ranked_files": ["src/auth.py", "src/middleware.py"],
            "render": "## Auth\n\ndef verify_token(...):\n    ...",
            "query": "how does auth work",
        }
        cp = _make_completed_process(json.dumps(payload))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = get_context_render("/repo", "how does auth work")

        assert result.available is True
        assert result.ranked_files == ["src/auth.py", "src/middleware.py"]
        assert "verify_token" in result.render
        assert result.query == "how does auth work"

    def test_context_render_includes_query_in_command(self) -> None:
        cp = _make_completed_process(json.dumps({}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            get_context_render("/repo", "find the auth logic")

        cmd = mock_run.call_args[0][0]
        assert "context-render" in cmd
        assert "--query" in cmd
        assert "find the auth logic" in cmd

    def test_context_render_passes_render_profile(self) -> None:
        cp = _make_completed_process(json.dumps({}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            get_context_render("/repo", "query", render_profile="compact")

        cmd = mock_run.call_args[0][0]
        assert "--render-profile" in cmd
        assert "compact" in cmd

    def test_context_render_passes_max_files(self) -> None:
        cp = _make_completed_process(json.dumps({}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            get_context_render("/repo", "query", max_files=5)

        cmd = mock_run.call_args[0][0]
        assert "--max-files" in cmd
        assert "5" in cmd

    def test_context_render_no_optimize_context_flag(self) -> None:
        """The command shortens the context by default, and this option switches that off."""
        cp = _make_completed_process(json.dumps({}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            get_context_render("/repo", "query", optimize_context=False)

        cmd = mock_run.call_args[0][0]
        assert "--no-optimize-context" in cmd

    def test_context_render_timeout_returns_graceful_result(self) -> None:
        """A timeout gives an empty result."""
        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch(
                "src.tensor_grep_integration.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="tg", timeout=60),
            ),
        ):
            result = get_context_render("/repo", "query")

        assert result.available is True
        assert result.ranked_files == []
        assert result.render == ""

    def test_context_render_bad_json_returns_graceful_result(self) -> None:
        """Output that is not valid JSON gives an empty result."""
        cp = _make_completed_process("this is not json")

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = get_context_render("/repo", "query")

        assert result.available is True
        assert result.ranked_files == []


class TestScanRuleset:
    def test_scan_not_available(self) -> None:
        with patch("src.tensor_grep_integration.shutil.which", return_value=None):
            result = scan_ruleset("/repo", "secrets")

        assert isinstance(result, ScanResult)
        assert result.available is False
        assert result.findings == []

    def test_scan_rc0_clean(self) -> None:
        """Exit code 0 means that the scan found nothing."""
        payload = {"findings": [], "total_findings": 0}
        cp = _make_completed_process(json.dumps(payload), returncode=0)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = scan_ruleset("/repo", "secrets")

        assert result.available is True
        assert result.findings == []
        assert result.total_findings == 0

    def test_scan_rc1_findings_present(self) -> None:
        """Exit code 1 means that there are findings, not that the command failed."""
        finding = {
            "rule_id": "no-hardcoded-secrets",
            "severity": "high",
            "path": "config.py",
            "line": 12,
            "message": "Hardcoded API key detected",
            "fingerprint": "abc123",
            "evidence": None,
        }
        payload = {"findings": [finding], "total_findings": 1}
        cp = _make_completed_process(json.dumps(payload), returncode=1)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = scan_ruleset("/repo", "secrets")

        assert result.available is True
        assert result.total_findings == 1
        assert len(result.findings) == 1
        f = result.findings[0]
        assert isinstance(f, ScanFinding)
        assert f.rule_id == "no-hardcoded-secrets"
        assert f.severity == "high"
        assert f.path == "config.py"
        assert f.line == 12
        assert f.message == "Hardcoded API key detected"

    def test_scan_rc2_is_error(self) -> None:
        """Other exit codes are errors and give an empty result."""
        cp = _make_completed_process("tg: ruleset not found", returncode=2)

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp),
        ):
            result = scan_ruleset("/repo", "nonexistent-ruleset")

        assert result.available is True
        assert result.findings == []
        assert result.total_findings == 0

    def test_scan_passes_ruleset_flag(self) -> None:
        cp = _make_completed_process(json.dumps({"findings": [], "total_findings": 0}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            scan_ruleset("/repo", "owasp-top-10")

        cmd = mock_run.call_args[0][0]
        assert "scan" in cmd
        assert "--ruleset" in cmd
        assert "owasp-top-10" in cmd

    def test_scan_passes_language_flag(self) -> None:
        cp = _make_completed_process(json.dumps({"findings": [], "total_findings": 0}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            scan_ruleset("/repo", "secrets", language="python")

        cmd = mock_run.call_args[0][0]
        assert "--language" in cmd
        assert "python" in cmd

    def test_scan_without_language_flag(self) -> None:
        cp = _make_completed_process(json.dumps({"findings": [], "total_findings": 0}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            scan_ruleset("/repo", "secrets")

        cmd = mock_run.call_args[0][0]
        assert "--language" not in cmd

    def test_scan_include_evidence_flag(self) -> None:
        cp = _make_completed_process(json.dumps({"findings": [], "total_findings": 0}))

        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch("src.tensor_grep_integration.subprocess.run", return_value=cp) as mock_run,
        ):
            scan_ruleset("/repo", "secrets", include_evidence=True)

        cmd = mock_run.call_args[0][0]
        assert "--include-evidence-snippets" in cmd

    def test_scan_timeout_returns_graceful_result(self) -> None:
        """A timeout gives an empty result."""
        with (
            patch("src.tensor_grep_integration.shutil.which", return_value="/usr/bin/tg"),
            patch(
                "src.tensor_grep_integration.subprocess.run",
                side_effect=subprocess.TimeoutExpired(cmd="tg", timeout=60),
            ),
        ):
            result = scan_ruleset("/repo", "secrets")

        assert result.available is True
        assert result.findings == []
