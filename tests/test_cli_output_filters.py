"""The output filters keep every problem that a command reports."""

import json
import time

import pytest

from src.cli_output_optimizer import CLIOutputOptimizer
from src.cli_problem_lines import MAX_PROBLEM_LINES, is_problem, missing_problems


def _filter(text, hint=None):
    return CLIOutputOptimizer().filter(text, command_hint=hint)


PYTEST_DETAILS = """\
============================= test session starts ==============================
collected 5 items

tests/test_x.py::test_ok PASSED                                          [ 20%]
tests/test_x.py::test_error_is_shown PASSED                              [ 40%]
tests/test_x.py::test_total FAILED                                       [ 60%]
tests/test_x.py::TestCart::test_last FAILED                              [ 80%]
tests/test_x.py::test_save ERROR                                         [100%]

==================================== ERRORS ====================================
_________________________ ERROR at setup of test_save __________________________

    def db():
>       raise RuntimeError("db down")
E       RuntimeError: db down

tests/test_x.py:3: RuntimeError
=================================== FAILURES ===================================
__________________________________ test_total __________________________________

    def test_total():
>       check(7)

tests/test_x.py:9:
_ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _

    def check(v):
>       raise ValueError("bad value %s" % v)
E       ValueError: bad value 7

tests/helpers.py:2: ValueError
______________________________ TestCart.test_last ______________________________

>       assert 1 + 1 == 3
E       assert (1 + 1) == 3

tests/test_x.py:15: AssertionError
=========================== short test summary info ============================
FAILED tests/test_x.py::test_total - ValueError: bad value 7
FAILED tests/test_x.py::TestCart::test_last - assert (1 + 1) == 3
ERROR tests/test_x.py::test_save - RuntimeError: db down
==================== 2 failed, 2 passed, 1 error in 0.36s =====================
"""


def test_pytest_failures_and_errors_are_named():
    result = _filter(PYTEST_DETAILS)
    assert result.command_detected == "test_output"
    lines = result.filtered_text.splitlines()
    for title, location in [
        ("ERROR tests/test_x.py::test_save - RuntimeError: db down", "tests/test_x.py:3:"),
        ("FAILED tests/test_x.py::test_total - ValueError: bad value 7", "tests/helpers.py:2:"),
        (
            "FAILED tests/test_x.py::TestCart::test_last - assert (1 + 1) == 3",
            "tests/test_x.py:15:",
        ),
    ]:
        assert lines.count(title) == 1
        following = lines[lines.index(title) + 1 :]
        assert next(line for line in following if ".py:" in line).strip().startswith(location)
    assert "_ _ _" not in result.filtered_text
    assert "test_error_is_shown" not in result.filtered_text
    assert "2 failed, 2 passed, 1 error" in lines[-1]


def test_pytest_failures_without_a_summary_are_named():
    text = PYTEST_DETAILS.split("=========================== short")[0]
    text += "==== 2 failed, 2 passed, 1 error in 0.36s ====\n"
    lines = _filter(text).filtered_text.splitlines()
    assert "ERROR at setup of test_save" in lines
    assert "FAILED TestCart.test_last" in lines


def test_every_failure_of_a_long_run_is_listed():
    count = 30
    details = "".join(
        f"____ test_{n} ____\n\n>   assert {n} < 0\nE   assert {n} < 0\n\ntests/test_a.py:{n}: AssertionError\n"
        for n in range(count)
    )
    summary = "".join(f"FAILED tests/test_a.py::test_{n} - assert {n} < 0\n" for n in range(count))
    text = (
        f"==== FAILURES ====\n{details}==== short test summary info ====\n{summary}"
        f"==== {count} failed, 9 passed in 1.00s ====\n"
    )
    lines = _filter(text).filtered_text.splitlines()
    assert [line for line in lines if line.startswith("FAILED")] == summary.splitlines()


@pytest.mark.parametrize(
    "text, expected",
    [
        (
            "tests/test_m.py::test_a PASSED\n"
            "ERROR: Coverage failure: total of 50 is less than fail-under=90\n"
            "FAIL Required test coverage of 90% not reached. Total coverage: 50.00%\n"
            "==== 1 passed in 0.03s ====\n",
            ["FAIL Required test coverage of 90% not reached. Total coverage: 50.00%"],
        ),
        (
            "test tests::a ... ok\n"
            "test result: ok. 1 passed; 0 failed; 0 ignored; finished in 0.00s\n"
            "   Compiling app v0.1.0\n"
            "error[E0308]: mismatched types\n"
            "  --> src/main.rs:14:18\n"
            "   |\n"
            'error: could not compile `app` (bin "app") due to 1 previous error\n',
            ["error[E0308]: mismatched types", "--> src/main.rs:14:18", "could not compile"],
        ),
        (
            "test result: FAILED. 1 passed; 1 failed; 0 ignored\n"
            "test result: ok. 3 passed; 0 failed; 0 ignored\n",
            ["test result: FAILED. 1 passed; 1 failed", "test result: ok. 3 passed"],
        ),
        (
            "  ✓ adds items\n  ✕ applies the discount (5 ms)\n  ● Cart › applies the discount\n"
            "    Expected: 90\n    Received: 100\nTests:       1 failed, 5 passed, 6 total\n",
            ["✕ applies the discount", "Expected: 90", "Received: 100", "1 failed, 5 passed"],
        ),
        (
            "--- FAIL: TestDiv (0.00s)\n    math_test.go:21: Div(1,0) = 0, want error\n"
            "FAIL\nFAIL\texample.com/math\t0.003s\n2 passed, 1 failed\n",
            ["--- FAIL: TestDiv", "math_test.go:21", "FAIL\texample.com/math"],
        ),
    ],
    ids=["coverage", "build after tests", "two results", "jest", "go"],
)
def test_problems_outside_the_test_details_are_kept(text, expected):
    result = _filter(text, "test_output").filtered_text
    for line in expected:
        assert line in result
    assert "... ok" not in result and "✓" not in result


@pytest.mark.parametrize(
    "text, expected, hint",
    [
        (
            "Collecting requests\nERROR: pip's dependency resolver does not take into account all\n"
            "botocore 1.29.0 requires urllib3<1.27, but you have urllib3 2.2.1 which is incompatible.\n"
            "Successfully installed requests-2.31.0 urllib3-2.2.1\n",
            ["botocore 1.29.0 requires", "Successfully installed"],
            None,
        ),
        (
            "npm error code ERESOLVE\nnpm error While resolving: app@1.0.0\n"
            'npm error peer react@"^17.0.0" from react-beautiful-dnd@13.1.1\n',
            ["code ERESOLVE", "While resolving", "peer react@"],
            "install_output",
        ),
        (
            "added 412 packages, and audited 413 packages in 9s\n\n"
            "5 vulnerabilities (2 moderate, 3 high)\n",
            ["added 412 packages", "5 vulnerabilities (2 moderate, 3 high)"],
            None,
        ),
    ],
    ids=["pip", "npm error", "audit"],
)
def test_installation_problems_are_kept(text, expected, hint):
    result = _filter(text, hint)
    assert result.command_detected == "install_output"
    for line in expected:
        assert line in result.filtered_text


@pytest.mark.parametrize(
    "text",
    [
        "aws_db.main: Destroying... [id=prod]\nResources: 1 added, 1 changed, 1 destroyed.\n" * 2,
        "a1b2c3d Fix login redirect loop\nc3d4e5f added retry to uploader\nd4e5f6a Remove flag\n",
        "On branch main\nYour branch is up to date with 'origin/main'.\n\nnothing to commit\n",
    ],
    ids=["terraform", "git log", "clean status"],
)
def test_other_output_is_not_an_installation(text):
    assert _filter(text).filtered_text == text


def test_git_status_shows_conflicts_and_untracked_files():
    text = """\
On branch main
You have unmerged paths.
  (fix conflicts and run "git commit")

Changes to be committed:
	modified:   b.py

Unmerged paths:
  (use "git add <file>..." to mark resolution)
	both modified:   a.py
	deleted by us:   c.py

Changes not staged for commit:
  (use "git add <file>..." to update what will be committed)
	modified:   k.yaml

Untracked files:
  (use "git add <file>..." to include in what will be committed)
	.env.local
	new file.py
"""
    assert _filter(text).filtered_text.splitlines() == [
        "On branch main",
        "You have unmerged paths.",
        "Staged modified (1): b.py",
        "Conflict, both modified (1): a.py",
        "Conflict, deleted by us (1): c.py",
        "Modified (1): k.yaml",
        "Untracked (2): .env.local, new file.py",
    ]


GIT_SHOW = """\
commit 846a0e8
Author: n <a@b.c>

    Fix #12: remove legacy table

diff --git {a}a.py {b}a.py
old mode 100644
new mode 100755
diff --git {a}bin.dat {b}bin.dat
new file mode 100644
index 0000000..94f3610
Binary files /dev/null and {b}bin.dat differ
diff --git "{a}caf\\303\\251 1.txt" "{b}caf\\303\\251 1.txt"
index 45b983b..ce01362 100644
--- "{a}caf\\303\\251 1.txt"
+++ "{b}caf\\303\\251 1.txt"
@@ -1 +1 @@
-hi
+ho
\\ No newline at end of file
diff --git {a}m.sql {b}m.sql
index 9daeafb..e69de29 100644
--- {a}m.sql
+++ {b}m.sql
@@ -1,4 +1,2 @@
--- drop legacy table
 DROP TABLE legacy;
--- keep
 SELECT 1;
warning: CRLF will be replaced by LF in m.sql
"""


@pytest.mark.parametrize("a, b", [("a/", "b/"), ("i/", "w/"), ("", "")])
def test_git_diff_counts_every_change(a, b):
    result = _filter(GIT_SHOW.replace("{a}", a).replace("{b}", b)).filtered_text
    assert result.splitlines() == [
        "commit 846a0e8",
        "Author: n <a@b.c>",
        "",
        "    Fix #12: remove legacy table",
        "",
        "[a.py] (+0 -0) (mode 100755)",
        "[bin.dat] (+0 -0) (new file, binary)",
        "[café 1.txt] (+1 -1)",
        "  -hi",
        "  +ho",
        "[m.sql] (+0 -2)",
        "  --- drop legacy table",
        "  --- keep",
        "warning: CRLF will be replaced by LF in m.sql",
        "4 files changed, +1 insertions, -3 deletions",
    ]


def test_lint_output_keeps_all_rules_locations_and_other_lines():
    text = (
        "src/web/v.py:3:28: UP006 Use `list` instead of `List`\n"
        "src/web/v.py:3:5: PLR0913 Too many arguments\n"
        "src/web/v.py:3:39: ANN001 Missing type annotation\n"
        "src/core/bad.py:1:7: invalid-syntax: Expected a parameter\n"
        "Found 4 errors.\n"
        'src/core/t.py:2: error: Incompatible return value type (got "str", expected "int")\n'
    )
    result = _filter(text).filtered_text
    for part in (
        "Lint: 4 issues in 2 files",
        "UP006 (1x)",
        "PLR0913 (1x)",
        "ANN001 (1x)",
        "invalid-syntax (1x)",
        "src/core/bad.py:1",
        "Found 4 errors.",
        "src/core/t.py:2: error: Incompatible return value type",
    ):
        assert part in result


def test_lint_output_shows_each_message_of_a_rule():
    names = ["alpha", "beta", "gamma"]
    lines = [f"src/a.py:{i}:1: F821 Undefined name `{name}`" for i, name in enumerate(names, 1)]
    lines += [f"src/b.py:{i}:1: E501 Line too long ({100 + i} > 100)" for i in range(1, 9)]
    lines += [f"src/c.py:{i}:1: N801 Class name `C{i}x` is wrong" for i in range(1, 13)]
    result = _filter("\n".join(lines)).filtered_text

    assert "  F821 (3x):\n    Undefined name `alpha`: src/a.py:1\n" in result
    assert "    Undefined name `gamma`: src/a.py:3\n" in result
    # These messages differ only in a number.
    assert "  E501 (8x): Line too long (101 > 100)\n    src/b.py:1, src/b.py:2," in result
    assert "    Class name `C10x` is wrong: src/c.py:10\n    ... +2 more messages\n" in result


@pytest.mark.parametrize(
    "text",
    [
        "Traceback (most recent call last):\n"
        '  File "/srv/app/main.py", line 3, in <module>\n    run()\n'
        '  File "/srv/app/lib/run.py", line 9, in run\n    open("/etc/app/x")\n'
        "FileNotFoundError: [Errno 2] No such file or directory: '/etc/app/x'\n",
        'src/web/v.py:6: error: Unsupported operand types for + ("int" and "str")  [operator]\n'
        "src/core/t.py:2: error: Incompatible return value type  [return-value]\n"
        "Found 2 errors in 2 files (checked 2 source files)\n",
        '10.0.0.5 - - [02/Jan/2026:10:00:01 +0000] "GET /a/b HTTP/1.1" 200 2\n'
        '10.0.0.9 - - [02/Jan/2026:10:00:02 +0000] "POST /api/login HTTP/1.1" 500 120\n',
    ],
    ids=["traceback", "mypy", "access log"],
)
def test_text_with_slashes_is_not_a_tree(text):
    assert _filter(text).filtered_text == text


def test_tree_keeps_the_directories():
    text = """\
.
├── docs
│   └── guide.md
├── src
│   ├── api
│   │   ├── main.py
│   │   └── util.py
│   └── main.py
└── main.py

3 directories, 5 files
"""
    result = _filter(text)
    assert result.command_detected == "tree_output"
    assert result.filtered_text.splitlines() == [
        ".",
        "./main.py",
        "docs/guide.md",
        "src/main.py",
        "src/api/ (2 files): main.py, util.py",
        "3 directories, 5 files",
    ]


def test_docker_output_keeps_the_status_and_following_logs():
    text = """\
CONTAINER ID   IMAGE             COMMAND         CREATED       STATUS                         PORTS     NAMES
0a1b2c3d4e5f   acme/web:2.1      "gunicorn app"  2 hours ago   Up 2 hours (unhealthy)         80/tcp    web
1a1b2c3d4e5f   acme/worker:2.1   "celery -A"     2 hours ago   Restarting (1) 5 seconds ago             worker
2026-01-02T10:00:00Z ERROR could not connect to database server at db:5432
"""
    assert _filter(text).filtered_text.splitlines() == [
        "Docker containers (2):",
        "  web: acme/web:2.1 [Up 2 hours (unhealthy)]",
        "  worker: acme/worker:2.1 [Restarting (1) 5 seconds ago]",
        "2026-01-02T10:00:00Z ERROR could not connect to database server at db:5432",
    ]


def test_progress_keeps_errors_and_separates_overwritten_lines():
    text = "⠋ loading\n⠙ ERROR postinstall of esbuild failed\n 50%\nDone.\n"
    assert _filter(text, "progress_output").filtered_text.splitlines() == [
        "ERROR postinstall of esbuild failed",
        "Done.",
    ]
    text = "\x1b[1mModel\x1b[0m  10%\rModel  55%\rModel 100%\nError: checksum mismatch\n"
    assert "Model 100%\nError: checksum mismatch" in _filter(text).filtered_text


def test_json_shows_the_content_of_errors():
    data = {"items": [{"id": n} for n in range(300)], "error": {"code": 7, "detail": ["db down"]}}
    result = _filter(json.dumps(data))
    assert 'error: {"code": 7, "detail": ["db down"]}' in result.filtered_text
    # The text has one line, and the filter returns several.
    assert result.compression_pct > 90


def test_terminal_codes_are_removed():
    text = "\x1b]0;title\x07\x1b[?25l\x1b[38:5:1mred\x1b[0m \x1b]8;;http://x\x1b\\link\x1b]8;;\x1b\\\x1b(B"
    assert _filter(text, "ansi_output").filtered_text == "red link"


def test_problem_lines():
    assert is_problem("  ⨯ 2 errors") and is_problem("ValueError: x") and is_problem("FAILED a::b")
    for line in ("0 errors", "found 0 vulnerabilities", "test_error PASSED", "test a_error ... ok"):
        assert not is_problem(line)
    missing = missing_problems([f"error {n}" for n in range(MAX_PROBLEM_LINES + 9)], ["error 0"])
    assert missing[0] == "error 1"
    assert missing[-1] == "... +8 more lines with problems"


@pytest.mark.parametrize(
    "text",
    [
        ":".join(str(n % 100) for n in range(40_000)),
        "_" + " " * 20_000 + "x\n==== FAILURES ====\n1 failed, 2 passed\n",
        "_ " * 20_000 + "1 failed 2 passed",
        "a/" * 60_000 + " 1 failed 2 passed",
    ],
    ids=["numbers", "spaces", "separators", "path"],
)
def test_long_lines_are_processed_quickly(text):
    start = time.perf_counter()
    for hint in (None, "test_output", "lint_output", "tree_output", "git_status", "install_output"):
        _filter(text, hint)
    assert time.perf_counter() - start < 3


def test_passed_tests_without_a_summary_are_counted():
    text = "\n".join(f"PASSED tests/test_mod_{i}.py::test_ok" for i in range(40))
    result = CLIOutputOptimizer().filter(text, command_hint="pytest")
    assert (result.command_detected, result.filtered_text) == ("test_output", "40 passed")


def test_a_failure_with_details_is_listed_once():
    text = (
        "tests/test_a.py::TestA::test_one FAILED\ntests/test_a.py::test_two FAILED\n"
        "=== FAILURES ===\n___ TestA.test_one ___\nE   assert 2 == 1\n"
        "=== 2 failed in 0.23s ==="
    )
    result = CLIOutputOptimizer().filter(text, command_hint="test_output").filtered_text
    assert result.count("test_one") == 1
    assert "tests/test_a.py::test_two FAILED" in result
