"""Tests for the control-flow and data-flow summary of a function and the check of changes."""

from __future__ import annotations

import json
import timeit

import pytest

from src.code_flow_graph import extract_code_flow, verify_code_flow_delta
from src.handlers.mcp_core import route_tool_call, setup_mcp_tools

BASE_CODE = """
def validate_and_score(items, threshold=0.5):
    total = 0.0
    for item in items:
        if item > threshold:
            total += normalize(item)
    try:
        avg = total / len(items)
    except ZeroDivisionError:
        avg = 0.0
    if avg > 0:
        return avg
    return 0.0
"""


def _fastest_ms(function, *args) -> float:
    """Return the shortest of ten run times, because other processes can delay a single run."""
    return min(timeit.repeat(lambda: function(*args), number=1, repeat=10)) * 1000.0


def test_extract_code_flow_captures_cfg_dfg_and_latency():
    flow = extract_code_flow(BASE_CODE)
    assert _fastest_ms(extract_code_flow, BASE_CODE) < 5.0
    assert "validate_and_score" in flow
    fn = flow["validate_and_score"]
    assert fn.branches == 2
    assert fn.loops == 1
    assert fn.try_blocks == 1
    assert fn.returns == 2
    assert "normalize" in fn.calls
    assert "len" in fn.calls
    assert "items" in fn.defs
    assert "total" in fn.defs
    assert "threshold" in fn.uses
    assert fn.unreachable_lines == []


def test_verify_code_flow_delta_detects_missing_branch_removed_return_dropped_call():
    mutated = """
def validate_and_score(items, threshold=0.5):
    total = 0.0
    for item in items:
        total += item
    try:
        avg = total / len(items)
    except ZeroDivisionError:
        avg = 0.0
    if avg > 0:
        return avg
"""
    report = verify_code_flow_delta(BASE_CODE, mutated)
    assert "validate_and_score" in report.changed_functions
    assert "missing_branch:validate_and_score" in report.missing_expected_changes
    assert "removed_return:validate_and_score" in report.missing_expected_changes
    assert "dropped_call:validate_and_score:normalize" in report.missing_expected_changes
    assert report.summary_tokens > 0


def test_verify_code_flow_delta_detects_unreached_edits():
    mutated = """
def validate_and_score(items, threshold=0.5):
    total = 0.0
    for item in items:
        if item > threshold:
            total += normalize(item)
    try:
        avg = total / len(items)
    except ZeroDivisionError:
        avg = 0.0
    if avg > 0:
        return avg
        dead_var = avg * 2
    return 0.0
    after_final_return = 1
"""
    report = verify_code_flow_delta(BASE_CODE, mutated)
    assert len(report.unreached_edits) == 2
    assert any(entry.startswith("validate_and_score:L") for entry in report.unreached_edits)


def test_verify_code_flow_delta_with_expected_changes_and_syntax_error():
    report = verify_code_flow_delta(
        BASE_CODE,
        BASE_CODE,
        expected_changes={"validate_and_score": {"min_branches": 3, "required_calls": ["audit"]}},
    )
    assert "expected_branch:validate_and_score" in report.missing_expected_changes
    assert "expected_call:validate_and_score:audit" in report.missing_expected_changes

    with pytest.raises(ValueError, match="Invalid Python syntax"):
        extract_code_flow("def broken(:")


@pytest.mark.asyncio
async def test_mcp_verify_code_flow_delta_and_budget_tokens_wiring():
    tools = {t.name: t for t in setup_mcp_tools()}
    assert "verify_code_flow_delta" in tools
    assert tools["verify_code_flow_delta"].inputSchema.get("additionalProperties") is False
    assert "budget_tokens" in tools["compress_codebase"].inputSchema["properties"]

    raw_ok = await route_tool_call(
        "verify_code_flow_delta",
        {"before_code": BASE_CODE, "after_code": BASE_CODE},
        context={},
    )
    payload_ok = json.loads(raw_ok)
    assert payload_ok["status"] == "success"
    assert payload_ok["missing_expected_changes"] == []
    assert payload_ok["unreached_edits"] == []

    raw_bad = await route_tool_call(
        "verify_code_flow_delta",
        {"before_code": BASE_CODE, "after_code": BASE_CODE, "extra_key": 1},
        context={},
    )
    payload_bad = json.loads(raw_bad)
    assert payload_bad["status"] == "error"
    assert "Unknown argument" in payload_bad["error"]

    raw_bad_budget = await route_tool_call(
        "compress_codebase",
        {"directory": ".", "budget_tokens": 0},
        context={},
    )
    payload_bad_budget = json.loads(raw_bad_budget)
    assert payload_bad_budget["status"] == "error"
    assert "budget_tokens" in payload_bad_budget["error"]


def test_extract_code_flow_does_not_recurse_into_nested_scopes():
    code = """
def outer(x):
    def inner(y):
        if y > 0:
            return y + 1
        return y - 1
    class Helper:
        def method(self, z):
            if z:
                return z
            return 0
    return inner(x)
"""
    flow = extract_code_flow(code)
    assert "outer" in flow
    assert "outer.inner" in flow
    assert "outer.Helper.method" in flow
    assert flow["outer"].branches == 0
    assert flow["outer"].returns == 1
    assert flow["outer"].return_expressions == ["inner(x)"]
    assert flow["outer.inner"].branches == 1
    assert flow["outer.Helper.method"].branches == 1


def test_exhaustive_branch_termination_and_preexisting_unreachable_lines():
    code_with_exhaustive_dead = """
def check(x):
    if x > 0:
        return 1
    else:
        raise ValueError("bad")
    dead_after_if_else = 42
"""
    flow = extract_code_flow(code_with_exhaustive_dead)
    assert len(flow["check"].unreachable_lines) == 1

    # Dead code that is in both versions is not reported.
    same_report = verify_code_flow_delta(code_with_exhaustive_dead, code_with_exhaustive_dead)
    assert same_report.unreached_edits == []

    # An added unreachable line is reported.
    with_new_dead = code_with_exhaustive_dead + "\n    second_dead = 99\n"
    new_report = verify_code_flow_delta(code_with_exhaustive_dead, with_new_dead)
    assert len(new_report.unreached_edits) == 1
    assert new_report.unreached_edits[0].startswith("check:L")


def test_branch_swap_and_dfg_expression_swap_detected_within_latency_budget():
    before = """
def calc(a, b):
    if a > b:
        return a - b
    return b - a
"""
    swapped_cond = """
def calc(a, b):
    if a < b:
        return a - b
    return b - a
"""
    swapped_expr = """
def calc(a, b):
    if a > b:
        return b - a
    return a - b
"""
    rep_cond = verify_code_flow_delta(before, swapped_cond)
    assert _fastest_ms(verify_code_flow_delta, before, swapped_cond) < 5.0
    assert "calc" in rep_cond.changed_functions

    rep_expr = verify_code_flow_delta(before, swapped_expr)
    assert "calc" in rep_expr.changed_functions


def test_verify_code_flow_delta_strict_expected_changes_validation():
    bad_cases = [
        {"validate_and_score": {"min_branches": True}},
        {"validate_and_score": {"min_branches": -1}},
        {"validate_and_score": {"min_branches": "2"}},
        {"validate_and_score": {"required_calls": "normalize"}},
        {"validate_and_score": {"required_calls": [{}]}},
        {"validate_and_score": {"required_returns": [""]}},
        {"validate_and_score": {"required_defs": None}},
        "validate_and_score",
    ]
    for bad in bad_cases:
        with pytest.raises(ValueError):
            verify_code_flow_delta(BASE_CODE, BASE_CODE, expected_changes=bad)


def test_multiline_unreachable_edit_and_unknown_constraint_key():
    before = "def f(x):\n" "    return 0\n" "    dead = (\n" "        1\n" "    )\n"
    after = "def f(x):\n" "    return 0\n" "    dead = (\n" "        2\n" "    )\n"
    report = verify_code_flow_delta(before, after)
    assert "f" in report.changed_functions
    assert any(item.startswith("f:L") for item in report.unreached_edits)

    with pytest.raises(ValueError, match="Unknown constraint keys"):
        verify_code_flow_delta(before, before, expected_changes={"f": {"min_branch": 99}})


def test_functions_with_the_same_name_are_compared_separately():
    account = """
class Account:
    @property
    def balance(self):
        {getter}

    @balance.setter
    def balance(self, value):
        if value < 0:
            raise ValueError(value)
        self._balance = value
"""
    before = account.format(getter="return self._balance")
    after = account.format(getter="return 0")

    flow = extract_code_flow(before)
    assert set(flow) == {"Account.balance", "Account.balance.setter"}
    assert flow["Account.balance"].returns == 1
    assert flow["Account.balance.setter"].branches == 1
    assert verify_code_flow_delta(before, after).changed_functions == ["Account.balance"]
    setter_removed = verify_code_flow_delta(before, before.split("    @balance.setter")[0])
    assert setter_removed.removed_functions == ["Account.balance.setter"]

    overloaded = """
@overload
def parse(value: int) -> int: ...
@overload
def parse(value: str) -> str: ...
def parse(value):
    return value
"""
    flow = extract_code_flow(overloaded)
    # The last definition is the one that Python uses. It keeps the plain name.
    assert set(flow) == {"parse", "parse#1", "parse#2"}
    assert flow["parse"].returns == 1
    assert flow["parse#1"].name == "parse#1"


def test_functions_inside_compound_statements_are_compared():
    before = """
if FAST:
    def load(path):
        return check(path)
else:
    def load_slow(path):
        return path
try:
    import tomllib
except ImportError:
    def read_toml(path):
        return path
with registry:
    def register(name):
        return name
match MODE:
    case "a":
        def run():
            return 1
def outer():
    for item in items:
        def callback():
            return item
"""
    assert set(extract_code_flow(before)) == {
        "load",
        "load_slow",
        "read_toml",
        "register",
        "run",
        "outer",
        "outer.callback",
    }
    report = verify_code_flow_delta(before, before.replace("check(path)", "path"))
    assert report.changed_functions == ["load"]
    assert report.missing_expected_changes == ["dropped_call:load:check"]


def test_code_after_a_block_that_suppresses_exceptions_can_run():
    code = """
def read(path):
    with {manager}:
        return path.read_text()
    return ""
"""
    suppressed = extract_code_flow(code.format(manager="contextlib.suppress(OSError)"))
    assert suppressed["read"].unreachable_lines == []
    assert extract_code_flow(code.format(manager="lock"))["read"].unreachable_lines == [5]


def test_unreachable_code_is_found_in_every_exception_handler():
    code = """
def read(path):
    try:
        return path.read_text()
    except FileNotFoundError:
        log(path)
    except OSError:
        raise
        log(path)
"""
    assert extract_code_flow(code)["read"].unreachable_lines == [9]


@pytest.mark.parametrize("error", [RecursionError, MemoryError])
def test_code_that_is_nested_too_deeply_gives_no_server_error(monkeypatch, tmp_path, error):
    """The parser of Python raises these errors, depending on its version."""
    from src.code_budget_knapsack import compress_code_with_knapsack
    from src.dead_code_detector import detect_dead_files

    def parse(*_args, **_kwargs):
        raise error

    (tmp_path / "a.py").write_text("import b\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr("ast.parse", parse)

    with pytest.raises(ValueError, match="nested too deeply"):
        extract_code_flow("x = 1")
    assert compress_code_with_knapsack("x = 1\n", budget_tokens=100).reconstructed_code
    assert detect_dead_files(str(tmp_path)).total_files == 2


def test_cases_of_a_match_statement_are_branches():
    before = """
def reply(message):
    match message:
        case {"id": number} if number > 0:
            return number
        case str():
            return 0
        case _:
            raise ValueError
"""
    summary = extract_code_flow(before)["reply"]
    assert summary.branches == 3
    assert summary.branch_conditions == [
        "message matches {'id': number} if number > 0",
        "message matches str()",
        "message matches _",
    ]
    shorter = before.replace("        case str():\n            return 0\n", "")
    report = verify_code_flow_delta(before, shorter)
    assert report.changed_functions == ["reply"]
    assert "missing_branch:reply" in report.missing_expected_changes


@pytest.mark.parametrize(
    ("last_case", "unreachable"), [("_", [5, 8]), ("other", [5, 8]), ("2", [5]), ("_ if x", [5])]
)
def test_unreachable_code_in_and_after_a_match_statement(last_case, unreachable):
    code = f"""def reply(x):
    match x:
        case 1:
            return 1
            x = 2
        case {last_case}:
            return 2
    x = 3
"""
    assert extract_code_flow(code)["reply"].unreachable_lines == unreachable


@pytest.mark.parametrize(
    "code",
    [
        "def f(x):\n    return " + " + ".join(["x"] * 3000),
        "def f(x):\n    return x" + ".a()" * 3000,
        "def f(x):\n    if x:\n        pass\n" + "    elif x:\n        pass\n" * 3000,
    ],
    ids=["sum", "calls", "elif"],
)
def test_code_with_very_long_expressions_gives_a_clear_error(code):
    with pytest.raises(ValueError, match="too deeply, or an expression is too long"):
        extract_code_flow(code)
