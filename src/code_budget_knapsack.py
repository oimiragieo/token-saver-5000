"""Select the parts of a source file that are worth the most within a token budget.

The code is split into blocks along its syntax tree, and an exact 0/1 knapsack solver selects the
blocks. LongCodeZip describes the method.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import re
from collections.abc import Sequence

import numpy as np

from .token_estimation import TokenEstimator
from .text_files import without_byte_order_mark

_TOKEN_ESTIMATOR: TokenEstimator | None = None
_IDENT_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]*")
_MAX_DP_CELLS = 16_000_000

_ROLE_WEIGHTS: dict[str, float] = {
    "import": 0.35,
    "signature": 0.55,
    "return": 0.50,
    "branch": 0.45,
    "try": 0.45,
    "loop": 0.40,
    "statement": 0.25,
    "block": 0.30,
}

_TRY_TYPES: tuple[type, ...] = tuple(
    t for t in (ast.Try, getattr(ast, "TryStar", None)) if t is not None
)


def _get_estimator() -> TokenEstimator:
    global _TOKEN_ESTIMATOR
    if _TOKEN_ESTIMATOR is None:
        _TOKEN_ESTIMATOR = TokenEstimator()
    return _TOKEN_ESTIMATOR


def estimate_code_tokens(code: str) -> int:
    """Return the number of tokens of a code block, which is 0 only for blank code."""
    if not code or not code.strip():
        return 0
    return max(1, _get_estimator().count_tokens(code))


_DEFAULT_ESTIMATE_CODE_TOKENS = estimate_code_tokens
_DEFAULT_TOKEN_ESTIMATOR_COUNT_TOKENS = TokenEstimator.count_tokens


@dataclass(frozen=True)
class CodeBlockItem:
    """A block of code with its token count and its score."""

    block_id: str
    kind: str
    name: str
    start_line: int
    end_line: int
    code: str
    token_cost: int
    importance_score: float


class KnapsackTooLargeError(ValueError):
    """The table for an exact selection would need too much memory."""


@dataclass(frozen=True)
class KnapsackResult:
    """Selected blocks in source order and the code that they form."""

    selected_blocks: list[CodeBlockItem]
    total_tokens: int
    total_value: float
    budget_tokens: int
    reconstructed_code: str


def solve_knapsack_exact(items: Sequence[CodeBlockItem], budget_tokens: int) -> KnapsackResult:
    """Return the blocks with the highest total score that fit into the token budget.

    Blocks without a positive score are never selected. A negative budget selects nothing.

    Raises:
        ValueError: If a token cost is negative
        KnapsackTooLargeError: If the number of blocks multiplied by the budget exceeds
            ``_MAX_DP_CELLS``
    """
    if budget_tokens < 0 or not items:
        return KnapsackResult(
            selected_blocks=[],
            total_tokens=0,
            total_value=0.0,
            budget_tokens=budget_tokens,
            reconstructed_code="",
        )

    for item in items:
        if item.token_cost < 0:
            raise ValueError(f"token_cost must be non-negative, got {item.token_cost}")

    free_items: list[CodeBlockItem] = []
    pos_items: list[CodeBlockItem] = []
    for item in items:
        if item.importance_score <= 0:
            continue
        if item.token_cost == 0:
            free_items.append(item)
        elif item.token_cost <= budget_tokens:
            pos_items.append(item)

    chosen_pos: list[CodeBlockItem] = []
    if budget_tokens > 0 and pos_items:
        total_pos_cost = sum(item.token_cost for item in pos_items)
        if total_pos_cost <= budget_tokens:
            chosen_pos = list(pos_items)
        else:
            n_pos = len(pos_items)
            dp_cells = n_pos * (budget_tokens + 1)
            if dp_cells > _MAX_DP_CELLS:
                raise KnapsackTooLargeError(
                    f"{n_pos} blocks with a budget of {budget_tokens + 1} tokens exceed the limit "
                    f"of {_MAX_DP_CELLS} table cells. Reduce budget_tokens."
                )
            dp = np.zeros(budget_tokens + 1, dtype=np.float64)
            take = np.zeros((n_pos, budget_tokens + 1), dtype=np.bool_)
            for idx, item in enumerate(pos_items):
                cost = item.token_cost
                val = float(item.importance_score)
                cand = dp[: budget_tokens + 1 - cost] + val
                dest = dp[cost:]
                improved = cand > dest
                if np.any(improved):
                    dest[improved] = cand[improved]
                    take[idx, cost:] = improved
            w = budget_tokens
            for idx in range(n_pos - 1, -1, -1):
                if take[idx, w]:
                    chosen_pos.append(pos_items[idx])
                    w -= pos_items[idx].token_cost
            chosen_pos.reverse()

    selected = sorted(
        free_items + chosen_pos,
        key=lambda b: (b.start_line, b.end_line, b.block_id),
    )
    reconstructed_code = "\n".join(b.code for b in selected)
    total_tokens = sum(b.token_cost for b in selected)
    total_value = sum(float(b.importance_score) for b in selected)
    return KnapsackResult(
        selected_blocks=selected,
        total_tokens=total_tokens,
        total_value=total_value,
        budget_tokens=budget_tokens,
        reconstructed_code=reconstructed_code,
    )


def _select_by_density(items: Sequence[CodeBlockItem], budget_tokens: int) -> KnapsackResult:
    """Select the blocks with the highest score for each token until the budget is used."""
    selected: list[CodeBlockItem] = []
    remaining = budget_tokens
    for item in sorted(items, key=lambda b: -b.importance_score / max(1, b.token_cost)):
        if item.token_cost <= remaining:
            selected.append(item)
            remaining -= item.token_cost
    # All selected blocks fit, so this only puts them into the order of the source.
    return solve_knapsack_exact(selected, budget_tokens)


def _classify_stmt(node: ast.AST) -> str:
    if isinstance(node, (ast.Import, ast.ImportFrom)):
        return "import"
    if isinstance(node, ast.If):
        return "branch"
    if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
        return "loop"
    if isinstance(node, _TRY_TYPES):
        return "try"
    if isinstance(node, (ast.Return, ast.Raise, ast.Yield, ast.YieldFrom)):
        return "return"
    if isinstance(node, ast.Expr) and isinstance(node.value, (ast.Yield, ast.YieldFrom)):
        return "return"
    return "statement"


def _tokenize_terms(text: str) -> set[str]:
    raw = _IDENT_RE.findall(text)
    terms: set[str] = set()
    for tok in raw:
        lower = tok.lower()
        terms.add(lower)
        for part in lower.split("_"):
            if part:
                terms.add(part)
    return terms


def _score_block(
    code: str,
    name: str,
    kind: str,
    node: ast.AST | None,
    query_terms: set[str],
) -> float:
    role_score = _ROLE_WEIGHTS.get(kind, 0.30)

    if node is not None:
        id_count = sum(
            1 for sub in ast.walk(node) if isinstance(sub, (ast.Name, ast.Attribute, ast.arg))
        )
    else:
        id_count = len(_IDENT_RE.findall(code))

    line_count = max(1, len(code.splitlines()))
    id_density = min(1.0, id_count / (line_count * 4.0)) * 0.25

    query_overlap = 0.0
    if query_terms:
        block_terms = _tokenize_terms(f"{name} {code}")
        overlap = len(query_terms & block_terms)
        query_overlap = (overlap / len(query_terms)) * 0.80

    return round(role_score + id_density + query_overlap, 6)


def _slice_lines(lines: list[str], start_line: int, end_line: int) -> str:
    start_idx = max(0, start_line - 1)
    end_idx = min(len(lines), end_line)
    return "\n".join(lines[start_idx:end_idx])


def _collect_block(
    pending: list[tuple[str, str, int, int, str, ast.AST | None]],
    lines: list[str],
    kind: str,
    name: str,
    start_line: int,
    end_line: int,
    node: ast.AST | None,
) -> None:
    if pending and start_line <= pending[-1][3]:
        # Two statements on one line, such as "a = 1; b = 2", belong to one block.
        kind, name, start_line, previous_end, _, node = pending.pop()
        end_line = max(previous_end, end_line)
    code = _slice_lines(lines, start_line, end_line)
    if not code.strip():
        return
    pending.append((kind, name, start_line, end_line, code, node))


def _finalize_blocks(
    pending: list[tuple[str, str, int, int, str, ast.AST | None]],
    query_terms: set[str],
) -> list[CodeBlockItem]:
    if not pending:
        return []

    codes = [item[4] for item in pending]
    estimator = _get_estimator()
    count_fn = getattr(estimator, "count_tokens", None)
    count_func = getattr(count_fn, "__func__", None)
    use_direct_encode = (
        estimate_code_tokens is _DEFAULT_ESTIMATE_CODE_TOKENS
        and count_func is _DEFAULT_TOKEN_ESTIMATOR_COUNT_TOKENS
        and TokenEstimator.count_tokens is _DEFAULT_TOKEN_ESTIMATOR_COUNT_TOKENS
    )
    enc = getattr(estimator, "_encoder", None) if use_direct_encode else None
    token_costs: list[int] | None = None
    encode = getattr(enc, "encode", None) if enc is not None else None
    if encode is not None:
        try:
            token_costs = [max(1, len(encode(code))) for code in codes]
        except Exception:
            token_costs = None
    if token_costs is None:
        token_costs = [estimate_code_tokens(c) for c in codes]

    blocks: list[CodeBlockItem] = []
    for idx, ((kind, name, start_line, end_line, code, node), token_cost) in enumerate(
        zip(pending, token_costs, strict=True)
    ):
        blocks.append(
            CodeBlockItem(
                block_id=f"{kind}:{name}:{start_line}-{end_line}:{idx}",
                kind=kind,
                name=name,
                start_line=start_line,
                end_line=end_line,
                code=code,
                token_cost=token_cost,
                importance_score=_score_block(code, name, kind, node, query_terms),
            )
        )
    return blocks


def _first_line(node: ast.stmt) -> int:
    """Return the first line of a statement including its decorators."""
    decorators = getattr(node, "decorator_list", [])
    return min([node.lineno, *(decorator.lineno for decorator in decorators)])


def _collect_signature(
    pending: list[tuple[str, str, int, int, str, ast.AST | None]],
    lines: list[str],
    node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef,
    qualname: str,
) -> bool:
    """Add the decorators and the signature, and return whether the body starts on a later line.

    If the body starts on the last line of the signature, the block contains the whole definition.
    """
    body_start = _first_line(node.body[0])
    body_is_separate = body_start > node.lineno and not _shares_line_with_signature(lines, node)
    end = body_start - 1 if body_is_separate else node.end_lineno or node.lineno
    _collect_block(pending, lines, "signature", qualname, _first_line(node), end, None)
    return body_is_separate


def _shares_line_with_signature(
    lines: list[str], node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef
) -> bool:
    """Return whether code of the signature stands before the first statement of the body."""
    first = node.body[0]
    line = lines[_first_line(first) - 1].encode("utf-8")
    return _first_line(first) == first.lineno and bool(line[: first.col_offset].strip())


def _partition_body(
    pending: list[tuple[str, str, int, int, str, ast.AST | None]],
    lines: list[str],
    body: list[ast.stmt],
    qualname: str,
) -> None:
    """Add the functions and the other statements of a function or class, without docstrings."""
    for stmt in body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _partition_function(pending, lines, stmt, f"{qualname}.{stmt.name}")
        elif not _is_docstring(stmt):
            end_line = stmt.end_lineno or stmt.lineno
            kind = _classify_stmt(stmt)
            _collect_block(pending, lines, kind, qualname, _first_line(stmt), end_line, stmt)


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


def _partition_function(
    pending: list[tuple[str, str, int, int, str, ast.AST | None]],
    lines: list[str],
    fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
    qualname: str,
) -> None:
    if _collect_signature(pending, lines, fn_node, qualname):
        _partition_body(pending, lines, fn_node.body, qualname)


def partition_ast_blocks(source_code: str, query: str = "") -> list[CodeBlockItem]:
    """Split Python code into blocks and score them.

    A block is the first lines of a function or class up to its body, or one statement. Statements
    get a higher score if they contain words of the query. Docstrings and comments between statements
    are left out. Code that cannot be parsed is split into blocks of 10 lines.
    """
    source_code = without_byte_order_mark(source_code or "")
    if not source_code.strip():
        return []

    # Only these line breaks count in the syntax tree. str.splitlines() also splits at form feeds.
    lines = re.split(r"\r\n|\r|\n", source_code)
    query_terms = _tokenize_terms(query) if query else set()
    pending: list[tuple[str, str, int, int, str, ast.AST | None]] = []

    try:
        tree = ast.parse(source_code)
    except (SyntaxError, RecursionError, MemoryError, ValueError):
        chunk_size = 10
        for start in range(1, len(lines) + 1, chunk_size):
            end = min(len(lines), start + chunk_size - 1)
            _collect_block(pending, lines, "block", f"lines_{start}_{end}", start, end, None)
        return _finalize_blocks(pending, query_terms)

    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _partition_function(pending, lines, stmt, stmt.name)
        elif isinstance(stmt, ast.ClassDef):
            if _collect_signature(pending, lines, stmt, stmt.name):
                _partition_body(pending, lines, stmt.body, stmt.name)
        elif not _is_docstring(stmt):
            kind = _classify_stmt(stmt)
            s_line = stmt.lineno
            e_line = stmt.end_lineno or s_line
            _collect_block(pending, lines, kind, kind, s_line, e_line, stmt)

    return _finalize_blocks(pending, query_terms)


def compress_code_with_knapsack(
    source_code: str,
    budget_tokens: int,
    query: str = "",
) -> KnapsackResult:
    """Return the most valuable blocks of Python code within a token budget.

    If the code has too many blocks for an exact selection, the blocks with the highest score for
    each token are selected.

    Line breaks between blocks can add tokens. Blocks with the lowest score are then removed until
    the joined code fits.
    """
    blocks = partition_ast_blocks(source_code, query=query)
    try:
        result = solve_knapsack_exact(blocks, budget_tokens)
    except KnapsackTooLargeError:
        result = _select_by_density(blocks, budget_tokens)
    selected = list(result.selected_blocks)
    estimator = _get_estimator()
    reconstructed_code = result.reconstructed_code
    actual_tokens = estimator.count_tokens(reconstructed_code) if reconstructed_code else 0
    while selected and actual_tokens > budget_tokens:
        drop_idx = min(
            range(len(selected)),
            key=lambda i: (
                float(selected[i].importance_score),
                -selected[i].token_cost,
                -i,
            ),
        )
        selected.pop(drop_idx)
        reconstructed_code = "\n".join(b.code for b in selected)
        actual_tokens = estimator.count_tokens(reconstructed_code) if reconstructed_code else 0
    return KnapsackResult(
        selected_blocks=selected,
        total_tokens=actual_tokens,
        total_value=sum(float(b.importance_score) for b in selected),
        budget_tokens=budget_tokens,
        reconstructed_code=reconstructed_code,
    )
