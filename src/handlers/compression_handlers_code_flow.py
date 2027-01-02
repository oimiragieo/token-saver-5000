"""Handlers that select and compress the files of a code base and compare two code versions."""

import asyncio
import glob
from pathlib import Path as _Path
from typing import Any

from ..word_split import split_words
from .compression_handlers_common import HandlerContext, json, logger

_SOURCE_PATTERNS = ("*.py", "*.js", "*.ts")


def _count_query_words(
    path: str, directory: str, query_words: set[str], path_validator: Any
) -> int:
    """Return how many words of the query occur in the path or the text of a file.

    The text of a link to a file outside the allowed directories is not read.
    """
    text = str(_Path(path).relative_to(directory))
    try:
        text += "\n" + _Path(path_validator.validate(path)).read_text(
            encoding="utf-8", errors="replace"
        )
    except (ValueError, OSError):
        pass
    text = text.lower()
    return sum(word in text for word in query_words)


def _select_source_files(
    directory: str, query: str | None, max_files: int, path_validator: Any
) -> dict[str, Any]:
    """Select source files without tensor-grep.

    Files with the most words of the query come first. Without a query or a match, the files are
    selected in alphabetical order.
    """
    files = sorted(
        {
            path
            for pattern in _SOURCE_PATTERNS
            for path in glob.glob(str(_Path(directory) / "**" / pattern), recursive=True)
        }
    )
    result: dict[str, Any] = {"files_found": len(files), "selected_files": files[:max_files]}
    query_words = set(split_words(query or ""))
    if query_words:
        counts = {
            path: _count_query_words(path, directory, query_words, path_validator) for path in files
        }
        matched = sorted((path for path in files if counts[path]), key=lambda path: -counts[path])
        result["query_matched_files"] = len(matched)
        if matched:
            result["selected_files"] = matched[:max_files]
    return result


def _apply_codebase_budget(
    *,
    result: dict[str, Any],
    directory: str,
    query: str | None,
    budget_tokens: int,
    path_validator: Any,
) -> None:
    """Compress the selected files to a total token budget and store the code in ``result``.

    Each file receives an equal share of the budget. If the sum is still too large, the files with
    the lowest value are left out. Files that are unreadable or outside the allowed directories are
    skipped.
    """
    from ..code_budget_knapsack import compress_code_with_knapsack
    from ..token_estimation import TokenEstimator

    estimator = TokenEstimator()
    dir_root = _Path(directory)
    selected_files = result.get("selected_files", [])
    readable_entries: list[dict[str, Any]] = []

    per_file_budget = max(1, budget_tokens // max(1, len(selected_files)))
    for raw_file in selected_files:
        candidate = _Path(raw_file)
        if not candidate.is_absolute():
            candidate = dir_root / candidate
        try:
            validated_file = _Path(path_validator.validate(str(candidate)))
        except ValueError:
            continue
        if not validated_file.is_file():
            continue
        try:
            source_text = validated_file.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        try:
            rel_label = str(validated_file.relative_to(dir_root)).replace("\\", "/")
        except ValueError:
            rel_label = validated_file.name

        knapsack_res = compress_code_with_knapsack(
            source_text,
            budget_tokens=per_file_budget,
            query=query or "",
        )
        if knapsack_res.reconstructed_code.strip():
            readable_entries.append(
                {
                    "file": rel_label,
                    "code": knapsack_res.reconstructed_code,
                    "value": knapsack_res.total_value,
                    "tokens": knapsack_res.total_tokens,
                }
            )

    def _render_entries(items: list[dict[str, Any]]) -> str:
        return "\n\n".join(f"# {item['file']}\n{item['code']}" for item in items)

    compressed_code = _render_entries(readable_entries)
    actual_tokens = estimator.count_tokens(compressed_code) if compressed_code else 0
    while readable_entries and actual_tokens > budget_tokens:
        if len(readable_entries) > 1:
            drop_idx = min(
                range(len(readable_entries)),
                key=lambda i: (
                    readable_entries[i]["value"],
                    -readable_entries[i]["tokens"],
                    -i,
                ),
            )
            readable_entries.pop(drop_idx)
            compressed_code = _render_entries(readable_entries)
            actual_tokens = estimator.count_tokens(compressed_code) if compressed_code else 0
        else:
            only_entry = readable_entries[0]
            trimmed = compress_code_with_knapsack(
                only_entry["code"],
                budget_tokens=budget_tokens,
                query=query or "",
            )
            compressed_code = trimmed.reconstructed_code
            actual_tokens = estimator.count_tokens(compressed_code) if compressed_code else 0
            if actual_tokens > budget_tokens:
                readable_entries.clear()
                compressed_code = ""
                actual_tokens = 0
            else:
                only_entry["code"] = compressed_code
                only_entry["tokens"] = actual_tokens
            break

    result["budget_tokens"] = budget_tokens
    result["compressed_tokens"] = actual_tokens
    result["compressed_code"] = compressed_code
    result["compressed_files"] = [
        {"file": item["file"], "tokens": item["tokens"]} for item in readable_entries
    ]
    result["selected_files"] = [item["file"] for item in readable_entries]


async def handle_compress_codebase(context: HandlerContext, args: dict[str, Any]) -> str:
    """Select source files of a directory and optionally compress them to a token budget.

    With tensor-grep, the files that match the query are selected, or the first files of the
    repository map if there is no query or no match. ``_select_source_files`` describes the
    selection without it.
    """
    from ..tensor_grep_integration import code_search, get_repo_map, is_available

    directory = args.get("directory", ".")
    query = args.get("query")
    raw_max_files = args.get("max_files", 50)
    if (
        isinstance(raw_max_files, bool)
        or not isinstance(raw_max_files, int)
        or not (1 <= raw_max_files <= 100)
    ):
        return json.dumps(
            {
                "status": "error",
                "error": "max_files must be an integer between 1 and 100",
            }
        )
    max_files = raw_max_files
    max_budget_tokens = 200_000
    budget_tokens = args.get("budget_tokens")
    if budget_tokens is not None:
        if (
            isinstance(budget_tokens, bool)
            or not isinstance(budget_tokens, int)
            or budget_tokens < 1
        ):
            return json.dumps(
                {
                    "status": "error",
                    "error": "budget_tokens must be a positive integer",
                }
            )
        if budget_tokens > max_budget_tokens:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"budget_tokens must not exceed {max_budget_tokens}",
                }
            )

    path_validator = context.get("path_validator")
    if path_validator is None:
        logger.error(
            "path_validator missing from server context. The directory was not read (CWE-22)."
        )
        return json.dumps(
            {
                "status": "error",
                "error": "path_validator missing from server context",
                "message": "The directory cannot be checked without a path validator, "
                "so the request was refused.",
            }
        )
    try:
        directory = path_validator.validate(directory)
    except ValueError as e:
        return json.dumps(
            {
                "status": "error",
                "error": f"Invalid directory path: {e}",
                "message": "The directory must be within the allowed directories.",
            }
        )

    tg_available = is_available()
    result: dict[str, Any] = {
        "status": "success",
        "tensor_grep_available": tg_available,
        "directory": directory,
    }

    if tg_available:
        repo_map = await asyncio.to_thread(get_repo_map, directory)
        result["files_found"] = len(repo_map.files)
        result["symbols_found"] = len(repo_map.symbols)
        files = repo_map.files[:max_files]
        if query:
            search = await asyncio.to_thread(code_search, query, directory)
            # The order of the matches decides which files are within max_files.
            matched_files = list(dict.fromkeys(m.get("file", "") for m in search.matches))
            result["query_matched_files"] = len(matched_files)
            files = matched_files[:max_files] if matched_files else files
        result["selected_files"] = files
    else:
        # Reading many files takes time. A worker thread keeps the event loop responsive.
        result.update(
            await asyncio.to_thread(
                _select_source_files, directory, query, max_files, path_validator
            )
        )

    if budget_tokens is not None:
        await asyncio.to_thread(
            _apply_codebase_budget,
            result=result,
            directory=directory,
            query=query,
            budget_tokens=budget_tokens,
            path_validator=path_validator,
        )

    result["message"] = (
        f"Selected {len(result['selected_files'])} of {result['files_found']} files. "
        "Use ingest_context on individual files to compress them."
    )
    if result.get("query_matched_files") == 0:
        result["message"] += " No file matches the query, so it did not select the files."
    return json.dumps(result, default=str)


async def handle_verify_code_flow_delta(context: HandlerContext, args: dict[str, Any]) -> str:
    """Compare the control flow and the data flow of two versions of a source text."""
    from ..code_flow_graph import verify_code_flow_delta
    from .mcp_core._constants import SCOPE_PROPERTIES

    if not isinstance(args, dict):
        return json.dumps({"status": "error", "error": "Arguments must be an object"})

    allowed_keys = {"before_code", "after_code", "expected_changes"} | set(SCOPE_PROPERTIES.keys())
    unknown_keys = sorted(set(args.keys()) - allowed_keys)
    if unknown_keys:
        return json.dumps(
            {
                "status": "error",
                "error": f"Unknown argument(s) for verify_code_flow_delta: {', '.join(unknown_keys)}",
            }
        )

    before_code = args.get("before_code")
    after_code = args.get("after_code")
    if not isinstance(before_code, str) or not isinstance(after_code, str):
        return json.dumps(
            {
                "status": "error",
                "error": "before_code and after_code must be strings",
            }
        )

    expected_changes = args.get("expected_changes")
    if expected_changes is not None and not isinstance(expected_changes, (list, dict)):
        return json.dumps(
            {
                "status": "error",
                "error": "expected_changes must be a list or an object",
            }
        )

    try:
        report = verify_code_flow_delta(
            before_code,
            after_code,
            expected_changes=expected_changes,
        )
    except ValueError as exc:
        return json.dumps({"status": "error", "error": str(exc)})

    return json.dumps({"status": "success", **report.to_dict()})
