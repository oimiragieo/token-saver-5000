"""Summarize the control flow and data flow of Python functions, and compare two versions of code.

The summaries contain counts, names and expressions. Changes that do not appear in them, such as
another constant in an assignment, and changes outside functions are not reported.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
import json
from typing import Any
from collections.abc import Iterable, Iterator, Sequence

from .code_budget_knapsack import estimate_code_tokens
from .text_files import without_byte_order_mark

_TRY_TYPES: tuple[type, ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)
_TERMINAL_TYPES: tuple[type, ...] = (ast.Return, ast.Raise, ast.Break, ast.Continue)
# Context managers that handle an exception of their block.
_SUPPRESSING_MANAGERS = frozenset({"suppress", "raises", "assertRaises", "assertRaisesRegex"})
_PROPERTY_METHODS = frozenset({"getter", "setter", "deleter"})


@dataclass(frozen=True)
class FunctionFlowSummary:
    """Control flow and data flow of one Python function or method.

    An entry ``a->b`` in ``def_use_edges`` means that ``a`` is used in an assignment to ``b``, and
    ``a-><return>`` that it is used in a return value.
    """

    name: str
    branches: int
    loops: int
    try_blocks: int
    calls: list[str]
    returns: int
    defs: list[str]
    uses: list[str]
    unreachable_lines: list[int]
    branch_conditions: list[str] = field(default_factory=list)
    call_expressions: list[str] = field(default_factory=list)
    return_expressions: list[str] = field(default_factory=list)
    def_use_edges: list[str] = field(default_factory=list)
    unreachable_stmts: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class FlowDeltaReport:
    """Differences between two versions of the code.

    ``missing_expected_changes`` lists unmet expectations. It also lists removed branches, returns
    and calls of a function, which can indicate an unintended change. ``unreached_edits`` lists new
    statements that cannot run.
    """

    added_functions: list[str]
    removed_functions: list[str]
    changed_functions: list[str]
    missing_expected_changes: list[str]
    unreached_edits: list[str]
    summary_tokens: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _call_name(node: ast.Call) -> str:
    func = node.func
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        parts = [func.attr]
        cur = func.value
        while isinstance(cur, ast.Attribute):
            parts.append(cur.attr)
            cur = cur.value
        if isinstance(cur, ast.Name):
            parts.append(cur.id)
        return ".".join(reversed(parts))
    return "<call>"


_NESTED_SCOPE_TYPES: tuple[type, ...] = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def _iter_enclosing_nodes(root: ast.AST) -> Iterable[ast.AST]:
    """Yield the nodes below ``root``, except for nested functions and classes."""
    stack: list[ast.AST] = [root]
    while stack:
        node = stack.pop()
        yield node
        for child in reversed(list(ast.iter_child_nodes(node))):
            if isinstance(child, _NESTED_SCOPE_TYPES):
                continue
            stack.append(child)


def _collect_expr_names(expr: ast.AST | None, ctx_type: type) -> list[str]:
    if expr is None:
        return []
    return [
        sub.id
        for sub in _iter_enclosing_nodes(expr)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ctx_type)
    ]


def _suppresses_exceptions(stmt: ast.With | ast.AsyncWith) -> bool:
    """Return whether the code after the block can run although the block returns or raises."""
    return any(
        isinstance(item.context_expr, ast.Call)
        and _call_name(item.context_expr).rpartition(".")[2] in _SUPPRESSING_MANAGERS
        for item in stmt.items
    )


def _matches_every_value(case: ast.match_case) -> bool:
    """Return whether a case is ``case _:`` or ``case name:`` without a condition."""
    return case.guard is None and isinstance(case.pattern, ast.MatchAs) and not case.pattern.pattern


def _find_unreachable_in_stmts(stmts: Sequence[ast.stmt], out: dict[int, str]) -> bool:
    """Collect unreachable statements by line. Return whether the end of ``stmts`` is unreachable."""
    terminated = False
    for stmt in stmts:
        if terminated:
            out[stmt.lineno] = ast.unparse(stmt)
            continue
        if isinstance(stmt, _TERMINAL_TYPES):
            terminated = True
            continue
        if isinstance(stmt, ast.If):
            body_term = _find_unreachable_in_stmts(stmt.body, out)
            else_term = bool(stmt.orelse) and _find_unreachable_in_stmts(stmt.orelse, out)
            if body_term and else_term:
                terminated = True
        elif isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
            _find_unreachable_in_stmts(stmt.body, out)
            _find_unreachable_in_stmts(stmt.orelse, out)
        elif isinstance(stmt, _TRY_TYPES):
            assert isinstance(stmt, ast.Try)
            body_term = _find_unreachable_in_stmts(stmt.body, out)
            # A list, because every handler must be searched.
            handlers_term = all([_find_unreachable_in_stmts(h.body, out) for h in stmt.handlers])
            else_term = (not stmt.orelse) or _find_unreachable_in_stmts(stmt.orelse, out)
            final_term = bool(stmt.finalbody) and _find_unreachable_in_stmts(stmt.finalbody, out)
            if final_term or (body_term and handlers_term and else_term):
                terminated = True
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            body_term = _find_unreachable_in_stmts(stmt.body, out)
            if body_term and not _suppresses_exceptions(stmt):
                terminated = True
        elif isinstance(stmt, ast.Match):
            # A list, because every case must be searched.
            cases_term = all([_find_unreachable_in_stmts(case.body, out) for case in stmt.cases])
            if cases_term and _matches_every_value(stmt.cases[-1]):
                terminated = True
    return terminated


def _case_conditions(node: ast.Match) -> list[str]:
    subject = ast.unparse(node.subject)
    return [
        f"{subject} matches {ast.unparse(case.pattern)}"
        + (f" if {ast.unparse(case.guard)}" if case.guard else "")
        for case in node.cases
    ]


def _summarize_function(
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
) -> FunctionFlowSummary:
    branches = 0
    loops = 0
    try_blocks = 0
    returns = 0
    calls: set[str] = set()
    defs: set[str] = set()
    uses: set[str] = set()
    branch_conditions: list[str] = []
    call_expressions: list[str] = []
    return_expressions: list[str] = []
    def_use_edges: list[str] = []

    for arg in (
        list(fn_node.args.posonlyargs) + list(fn_node.args.args) + list(fn_node.args.kwonlyargs)
    ):
        defs.add(arg.arg)
    if fn_node.args.vararg:
        defs.add(fn_node.args.vararg.arg)
    if fn_node.args.kwarg:
        defs.add(fn_node.args.kwarg.arg)

    for node in _iter_enclosing_nodes(fn_node):
        if isinstance(node, (ast.If, ast.IfExp)):
            branches += 1
            branch_conditions.append(ast.unparse(node.test))
        elif isinstance(node, ast.Match):
            branches += len(node.cases)
            branch_conditions += _case_conditions(node)
        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            loops += 1
        elif isinstance(node, _TRY_TYPES):
            try_blocks += 1
        elif isinstance(node, ast.Return):
            returns += 1
            return_expressions.append(ast.unparse(node.value) if node.value is not None else "None")
            for u in _collect_expr_names(node.value, ast.Load):
                def_use_edges.append(f"{u}-><return>")
        elif isinstance(node, ast.Call):
            calls.add(_call_name(node))
            call_expressions.append(ast.unparse(node))
        elif isinstance(node, ast.Assign):
            targets = [t for tgt in node.targets for t in _collect_expr_names(tgt, ast.Store)]
            loaded = _collect_expr_names(node.value, ast.Load)
            for tgt_name in targets:
                for src_name in loaded:
                    def_use_edges.append(f"{src_name}->{tgt_name}")
        elif isinstance(node, ast.AugAssign):
            targets = _collect_expr_names(node.target, ast.Store)
            loaded = _collect_expr_names(node.value, ast.Load)
            for tgt_name in targets:
                def_use_edges.append(f"{tgt_name}->{tgt_name}")
                for src_name in loaded:
                    def_use_edges.append(f"{src_name}->{tgt_name}")
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = _collect_expr_names(node.target, ast.Store)
            loaded = _collect_expr_names(node.value, ast.Load)
            for tgt_name in targets:
                for src_name in loaded:
                    def_use_edges.append(f"{src_name}->{tgt_name}")
        elif isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Store):
                defs.add(node.id)
            elif isinstance(node.ctx, ast.Load):
                uses.add(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            defs.add(node.name)

    unreachable: dict[int, str] = {}
    _find_unreachable_in_stmts(fn_node.body, unreachable)
    sorted_unreach = sorted(unreachable)

    return FunctionFlowSummary(
        name=qualname,
        branches=branches,
        loops=loops,
        try_blocks=try_blocks,
        calls=sorted(calls),
        returns=returns,
        defs=sorted(defs),
        uses=sorted(uses),
        unreachable_lines=sorted_unreach,
        branch_conditions=branch_conditions,
        call_expressions=call_expressions,
        return_expressions=return_expressions,
        def_use_edges=def_use_edges,
        unreachable_stmts=[unreachable[ln] for ln in sorted_unreach],
    )


def _property_method(fn_node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Return ``.setter`` for a function with the decorator ``@name.setter``, or an empty text."""
    for decorator in fn_node.decorator_list:
        if isinstance(decorator, ast.Attribute) and decorator.attr in _PROPERTY_METHODS:
            return f".{decorator.attr}"
    return ""


def _nested_statements(stmt: ast.stmt) -> Iterator[Sequence[ast.stmt]]:
    """Yield the blocks of a compound statement, such as both branches of an ``if``."""
    for block in ("body", "orelse", "finalbody"):
        yield getattr(stmt, block, ())
    for part in (*getattr(stmt, "handlers", ()), *getattr(stmt, "cases", ())):
        yield part.body


def _walk_functions(
    stmts: Sequence[ast.stmt],
    prefix: str,
    out: dict[str, FunctionFlowSummary],
) -> None:
    for stmt in stmts:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            qual = (f"{prefix}.{stmt.name}" if prefix else stmt.name) + _property_method(stmt)
            if qual in out:
                number = 1
                while f"{qual}#{number}" in out:
                    number += 1
                earlier = f"{qual}#{number}"
                out[earlier] = replace(out[qual], name=earlier)
            out[qual] = _summarize_function(stmt, qual)
            _walk_functions(stmt.body, qual, out)
        elif isinstance(stmt, ast.ClassDef):
            qual = f"{prefix}.{stmt.name}" if prefix else stmt.name
            _walk_functions(stmt.body, qual, out)
        else:
            for block in _nested_statements(stmt):
                _walk_functions(block, prefix, out)


def extract_code_flow(source_code: str) -> dict[str, FunctionFlowSummary]:
    """Return the summary of every function in Python code by its qualified name.

    The name of a property setter ends with ``.setter``. If a name is defined several times, the
    last definition keeps the name, and the earlier ones are ``name#1``, ``name#2`` and so on.

    Raises:
        ValueError: If the code cannot be parsed
    """
    source_code = without_byte_order_mark(source_code or "")
    if not source_code.strip():
        return {}
    summaries: dict[str, FunctionFlowSummary] = {}
    try:
        _walk_functions(ast.parse(source_code).body, "", summaries)
    except SyntaxError as exc:
        raise ValueError(f"Invalid Python syntax: {exc}") from exc
    except (RecursionError, MemoryError) as exc:
        raise ValueError("The code is nested too deeply, or an expression is too long") from exc
    return summaries


def _validate_non_negative_int(value: Any, field_name: str, fn_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(
            f"{field_name} for '{fn_name}' must be a non-negative integer, got {value!r}"
        )
    return value


def _validate_str_collection(value: Any, field_name: str, fn_name: str) -> list[str]:
    if not isinstance(value, (list, tuple, set)):
        raise ValueError(f"{field_name} for '{fn_name}' must be a list of non-empty strings")
    validated: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{field_name} entries for '{fn_name}' must be non-empty strings, got {item!r}"
            )
        validated.append(item)
    return validated


_ALLOWED_CONSTRAINT_KEYS = frozenset(
    {"min_branches", "min_returns", "required_calls", "required_returns", "required_defs"}
)


def _validate_expected_changes(
    expected_changes: Sequence[str] | dict[str, Any] | None,
) -> None:
    if expected_changes is None:
        return
    if isinstance(expected_changes, dict):
        for fn_name, spec in expected_changes.items():
            if not isinstance(fn_name, str) or not fn_name.strip():
                raise ValueError(
                    f"expected_changes keys must be non-empty strings, got {fn_name!r}"
                )
            if isinstance(spec, dict):
                unknown = sorted(set(spec.keys()) - _ALLOWED_CONSTRAINT_KEYS)
                if unknown:
                    raise ValueError(f"Unknown constraint keys for '{fn_name}': {unknown}")
                if "min_branches" in spec:
                    _validate_non_negative_int(spec["min_branches"], "min_branches", fn_name)
                if "min_returns" in spec:
                    _validate_non_negative_int(spec["min_returns"], "min_returns", fn_name)
                for key in ("required_calls", "required_returns", "required_defs"):
                    if key in spec:
                        _validate_str_collection(spec[key], key, fn_name)
            elif not isinstance(spec, bool):
                raise ValueError(
                    f"expected_changes['{fn_name}'] must be an object with constraints or a "
                    f"boolean, got {type(spec).__name__}"
                )
        return
    if isinstance(expected_changes, (str, bytes)) or not isinstance(
        expected_changes, (list, tuple, set)
    ):
        raise ValueError(
            "expected_changes must be a list of function names or an object with function names as keys"
        )
    for item in expected_changes:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"expected_changes entries must be non-empty strings, got {item!r}")


def _lost_elements(
    name: str,
    before_flow: dict[str, FunctionFlowSummary],
    after_flow: dict[str, FunctionFlowSummary],
) -> Iterator[str]:
    """Yield the branches, return statements and calls that the new version no longer has."""
    before, after = before_flow[name], after_flow[name]
    if after.branches < before.branches:
        yield f"missing_branch:{name}"
    if after.returns < before.returns:
        yield f"removed_return:{name}"
    for call in sorted(set(before.calls) - set(after.calls)):
        yield f"dropped_call:{name}:{call}"


def _unmet_expectations(
    expected_changes: Sequence[str] | dict[str, Any] | None,
    after_flow: dict[str, FunctionFlowSummary],
    touched: set[str],
) -> Iterator[str]:
    """Yield the expected changes that the new version does not contain."""
    if not isinstance(expected_changes, dict):
        for name in expected_changes or ():
            if name not in touched:
                yield f"expected_change:{name}"
        return
    for name, spec in expected_changes.items():
        if name not in after_flow:
            yield f"expected_function:{name}"
        elif isinstance(spec, dict):
            yield from _unmet_constraints(name, spec, after_flow[name])
        elif spec is False:
            if name in touched:
                yield f"unexpected_change:{name}"
        elif name not in touched:
            yield f"expected_change:{name}"


def _unmet_constraints(
    name: str, spec: dict[str, Any], summary: FunctionFlowSummary
) -> Iterator[str]:
    if "min_branches" in spec and summary.branches < spec["min_branches"]:
        yield f"expected_branch:{name}"
    if "min_returns" in spec and summary.returns < spec["min_returns"]:
        yield f"expected_return:{name}"
    for constraint, label, present in (
        ("required_calls", "expected_call", summary.calls),
        ("required_returns", "expected_return_expr", summary.return_expressions),
        ("required_defs", "expected_def", summary.defs),
    ):
        for item in spec.get(constraint, ()):
            if item not in present:
                yield f"{label}:{name}:{item}"


def _new_unreachable_lines(
    before: FunctionFlowSummary | None, after: FunctionFlowSummary
) -> Iterator[int]:
    """Yield the unreachable lines whose statement was not already unreachable."""
    known = Counter(before.unreachable_stmts if before is not None else ())
    for line, statement in zip(after.unreachable_lines, after.unreachable_stmts, strict=True):
        if known[statement] > 0:
            known[statement] -= 1
        else:
            yield line


def verify_code_flow_delta(
    before_code: str,
    after_code: str,
    expected_changes: Sequence[str] | dict[str, Any] | None = None,
) -> FlowDeltaReport:
    """Compare the functions of two versions of Python code.

    Args:
        before_code: Code before the change
        after_code: Code after the change
        expected_changes: Names of functions that must be new or changed, or a dictionary with
            constraints by function name. The constraints are ``min_branches``, ``min_returns``,
            ``required_calls``, ``required_returns`` and ``required_defs``. The value False means
            that the function must not change.

    Raises:
        ValueError: If the code cannot be parsed or ``expected_changes`` is invalid
    """
    _validate_expected_changes(expected_changes)
    before_flow = extract_code_flow(before_code)
    after_flow = extract_code_flow(after_code)

    before_names = set(before_flow)
    after_names = set(after_flow)

    added = sorted(after_names - before_names)
    removed = sorted(before_names - after_names)
    common = sorted(before_names & after_names)
    changed = [name for name in common if before_flow[name] != after_flow[name]]

    missing_expected = [
        finding for name in common for finding in _lost_elements(name, before_flow, after_flow)
    ]
    missing_expected += _unmet_expectations(
        expected_changes, after_flow, touched={*added, *changed}
    )
    unreached_edits = [
        f"{name}:L{line}"
        for name in sorted(after_flow)
        for line in _new_unreachable_lines(before_flow.get(name), after_flow[name])
    ]

    compact_payload = json.dumps(
        {
            "added": added,
            "removed": removed,
            "changed": changed,
            "missing": missing_expected,
            "unreached": unreached_edits,
        },
        separators=(",", ":"),
    )
    summary_tokens = estimate_code_tokens(compact_payload)

    return FlowDeltaReport(
        added_functions=added,
        removed_functions=removed,
        changed_functions=changed,
        missing_expected_changes=missing_expected,
        unreached_edits=unreached_edits,
        summary_tokens=summary_tokens,
    )
