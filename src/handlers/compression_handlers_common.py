"""Helpers, response templates and argument checks shared by the compression tool handlers."""

from copy import copy
import math
import asyncio
import json
import logging
from typing import Any, cast
from collections.abc import Callable
import hashlib
import inspect
import re

from ..types import HandlerContext
from ..semantic_compressor import FidelityLevel, compute_adaptive_ratio
from ..fidelity_advisor import FidelityAdvisor, UseCase
from ..error_helpers import SmartError
from ..compression_advisor import CompressionAdvisor
from ..rate_limiter import RATE_LIMITERS
from ..error_types import RateLimitExceededError
from ..metrics import compute_cost_savings, get_metrics
from ..constants import MAX_TEXT_LENGTH_BYTES, SEARCH_RANKING
from ..url_fetcher import URLFetchError, fetch_url
from ..identity_scope import (
    compose_scoped_file_id,
    display_file_id,
    parse_scoped_file_id,
    scope_matches,
)
from ..node_identity import collect_file_ids, extract_file_id_from_node
from ..temporal_graph import coerce_timestamp, format_timestamp
from ..compression_pipeline import run_read_skeleton_pipeline

logger = logging.getLogger("semantic-modulator")

_HEADING_RE = re.compile(r"^#{1,3} ", re.MULTILINE)
_LIST_ITEM_RE = re.compile(r"^(\d+\.|- )", re.MULTILINE)


# Relative errors up to which an estimated compression ratio is graded "excellent" or "good".
_ESTIMATE_EXCELLENT_MAX_RELATIVE_ERROR = 0.15
_ESTIMATE_GOOD_MAX_RELATIVE_ERROR = 0.40
# Tolerance for rounding errors, so that a value exactly on a limit gets the better grade.
_ESTIMATE_BAND_EPSILON = 1e-9


def chunks_for_file(chunks: dict, scoped_file_id: str) -> list:
    """Return the chunks of a document in the order of its text.

    A prefix test is not enough to find them, because "doc-large_n0" also starts with "doc".
    The heading heuristic needs the first chunk of the document first.
    """
    from src.semantic_compressor import _node_belongs_to_file

    def position(item: tuple) -> tuple[int, str]:
        value = item[1].metadata.get("position")
        return (value if isinstance(value, int) else 0, item[0])

    return sorted(
        (item for item in chunks.items() if _node_belongs_to_file(item[0], scoped_file_id)),
        key=position,
    )


def resolve_anchored_node_ids(chunks: dict, scoped_file_id: str, keywords: list) -> set:
    """Return the IDs of the nodes of a document that contain one of the keywords."""
    keywords_lower = [kw.lower() for kw in keywords if kw]
    if not keywords_lower:
        return set()
    return {
        node_id
        for node_id, node in chunks_for_file(chunks, scoped_file_id)
        if any(kw in node.text.lower() for kw in keywords_lower)
    }


def classify_estimate_accuracy(*, actual: float, estimated: float) -> str:
    """Grade an estimated compression ratio by its relative error.

    The grade is "excellent", "good" or "fair". Invalid input is graded "fair" instead of raising
    an error, because the grade must not make an ingest fail.
    """
    try:
        if not math.isfinite(actual) or not math.isfinite(estimated) or actual <= 0:
            return "fair"
        relative_error = abs(actual - estimated) / actual
    except (TypeError, ValueError, OverflowError, ZeroDivisionError):
        # math.isfinite raises OverflowError for an integer that does not fit into a float.
        return "fair"

    if relative_error <= _ESTIMATE_EXCELLENT_MAX_RELATIVE_ERROR + _ESTIMATE_BAND_EPSILON:
        return "excellent"
    if relative_error <= _ESTIMATE_GOOD_MAX_RELATIVE_ERROR + _ESTIMATE_BAND_EPSILON:
        return "good"
    return "fair"


def _is_structured_markdown(text: str) -> bool:
    """Return True if text has at least three headings (H1 to H3) and three list items."""
    headings = len(_HEADING_RE.findall(text))
    list_items = len(_LIST_ITEM_RE.findall(text))
    return headings >= 3 and list_items >= 3


def _resolve_chunking_strategy(args: dict[str, Any], text: str) -> tuple[str, str]:
    """Return the chunking strategy to use and a label for the response.

    "auto" becomes "fixed" for structured Markdown, so that the text is split at its headings.
    Otherwise, the strategy stays unchanged.
    """
    raw = args.get("chunking_strategy", "auto")
    if raw == "auto" and _is_structured_markdown(text):
        return "fixed", "auto-detected: fixed"
    return raw, raw


def _scope_kwargs(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "workspace_id": args.get("workspace_id"),
        "user_id": args.get("user_id"),
        "agent_id": args.get("agent_id"),
        "session_id": args.get("session_id"),
    }


def analysis_tool(context: HandlerContext, name: str) -> Any:
    """Return an object of the context that analyzes the documents of ``context["compressor"]``.

    A program can give each account its own compressor and share the other objects. A shared object
    still refers to the compressor it was created with, so the result is a copy for the compressor
    of the context.
    """
    tool = cast(dict[str, Any], context)[name]
    compressor = context["compressor"]
    if vars(tool).get("compressor", compressor) is compressor:
        return tool
    tool = copy(tool)
    tool.compressor = compressor
    return tool


def _scoped_file_id(file_id: str, args: dict[str, Any]) -> str:
    return compose_scoped_file_id(file_id, **_scope_kwargs(args))


def _scope_filtered_results(
    search_results: list[tuple[str, float]], args: dict[str, Any]
) -> list[tuple[str, float]]:
    scope_kwargs = _scope_kwargs(args)
    return [
        (node_id, similarity)
        for node_id, similarity in search_results
        if scope_matches(extract_file_id_from_node(node_id), **scope_kwargs)
    ]


def _scope_filtered_file_ids(file_ids: list[str], args: dict[str, Any]) -> list[str]:
    scope_kwargs = _scope_kwargs(args)
    return [file_id for file_id in file_ids if scope_matches(file_id, **scope_kwargs)]


def _scope_file_filter(args: dict[str, Any]) -> Callable[[str], bool]:
    """Return a test for the documents the caller may see.

    Apply it before the result limit. Otherwise documents of other scopes use up the limit.
    """
    scope_kwargs = _scope_kwargs(args)
    return lambda file_id: scope_matches(file_id, **scope_kwargs)


def _has_scope_args(args: dict[str, Any]) -> bool:
    return any(_scope_kwargs(args).values())


def _scope_filtered_duplicates(
    duplicates: list[dict[str, Any]], args: dict[str, Any]
) -> list[dict[str, Any]]:
    """Keep the pairs whose nodes both belong to the scope of the caller.

    The pair that reports a timeout ("__timeout__") names no document and is always kept.
    """
    scope_kwargs = _scope_kwargs(args)
    filtered = []
    for pair in duplicates:
        node_a = pair["node_a"]
        node_b = pair["node_b"]
        if node_a == "__timeout__" or node_b == "__timeout__":
            filtered.append(pair)
            continue
        if scope_matches(extract_file_id_from_node(node_a), **scope_kwargs) and scope_matches(
            extract_file_id_from_node(node_b), **scope_kwargs
        ):
            filtered.append(pair)
    return filtered


def _compressor_temporal_graph(compressor: Any) -> Any:
    sentinel = object()
    static_attr = inspect.getattr_static(compressor, "_temporal_graph", sentinel)
    if static_attr is sentinel:
        return None
    return getattr(compressor, "_temporal_graph", None)


def _temporal_graph(context: HandlerContext) -> Any:
    return _compressor_temporal_graph(context["compressor"])


def _temporal_excluded_node_ids(
    context: HandlerContext, args: dict[str, Any], scoped_file_id: str | None = None
) -> set[str]:
    temporal_graph = _temporal_graph(context)
    if temporal_graph is None or args.get("include_invalidated", False):
        return set()

    as_of = args.get("as_of")
    if scoped_file_id is not None:
        return temporal_graph.get_invalidated_fact_ids(scoped_file_id, as_of=as_of)

    excluded: set[str] = set()
    for file_id in _scope_filtered_file_ids(list(context["compressor"].graphs.keys()), args):
        excluded.update(temporal_graph.get_invalidated_fact_ids(file_id, as_of=as_of))
    return excluded


def _temporal_filter_search_results(
    context: HandlerContext, search_results: list[tuple[str, float]], args: dict[str, Any]
) -> list[tuple[str, float]]:
    temporal_graph = _temporal_graph(context)
    if temporal_graph is None or args.get("include_invalidated", False):
        return search_results

    as_of = args.get("as_of")
    return [
        (node_id, similarity)
        for node_id, similarity in search_results
        if temporal_graph.is_fact_active(node_id, as_of=as_of)
    ]


def _scoped_global_stats(context: HandlerContext, args: dict[str, Any]) -> dict[str, Any]:
    scoped_file_ids = _scope_filtered_file_ids(list(context["compressor"].graphs.keys()), args)
    if not scoped_file_ids:
        return {"total_files": 0, "total_documents": 0, "total_nodes": 0, "files": []}

    return {
        "total_files": len(scoped_file_ids),
        "total_documents": len(scoped_file_ids),
        "total_nodes": sum(
            extract_file_id_from_node(node_id) == file_id
            for file_id in scoped_file_ids
            for node_id in context["compressor"].graphs[file_id].nodes()
        ),
        "files": [display_file_id(file_id) for file_id in scoped_file_ids],
    }


def _scope_label(scoped_or_raw_file_id: str) -> str | None:
    parsed = parse_scoped_file_id(scoped_or_raw_file_id)
    labels = []
    for field, display_name in (
        ("workspace_id", "workspace"),
        ("user_id", "user"),
        ("agent_id", "agent"),
        ("session_id", "session"),
    ):
        value = parsed.get(field)
        if value is not None:
            labels.append(f"{display_name}={value}")
    return ", ".join(labels) if labels else None


async def _resolve_awaitable(result: Any) -> Any:
    """Await the result if it is awaitable, otherwise return it unchanged."""
    if inspect.isawaitable(result):
        return await result
    return result


async def _call_explicit_optional_method(
    obj: Any, attr_name: str, method_name: str, *args: Any, **kwargs: Any
) -> Any:
    """Call a method if the object defines it, and await the result if necessary.

    inspect.getattr_static() is used because mock objects create missing attributes on access.
    """
    sentinel = object()
    static_attr = inspect.getattr_static(obj, attr_name, sentinel)
    if static_attr is sentinel:
        return None

    target = getattr(obj, attr_name, None)
    if target is None:
        return None

    method = getattr(target, method_name, None)
    if method is None:
        return None

    return await _resolve_awaitable(method(*args, **kwargs))


def _generate_skeleton_with_optional_filters(
    compressor: Any,
    file_id: str,
    *,
    query: str | None = None,
    anchor_node_ids: set[str] | None = None,
    exclude_node_ids: set[str] | None = None,
) -> Any:
    kwargs: dict[str, Any] = {}
    if query is not None:
        kwargs["query"] = query
    if anchor_node_ids is not None:
        kwargs["anchor_node_ids"] = anchor_node_ids

    try:
        params = set(inspect.signature(compressor._generate_skeleton).parameters)
    except (TypeError, ValueError):
        params = set()

    if exclude_node_ids and "exclude_node_ids" in params:
        kwargs["exclude_node_ids"] = exclude_node_ids

    return compressor._generate_skeleton(file_id, **kwargs)


def _flatten_output_fields(schema: dict[str, Any], prefix: str = "") -> list[str]:
    """Return the keys of a nested response as paths such as ``results[].node_id``."""
    fields: list[str] = []
    for key, value in schema.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            if value:
                fields.extend(_flatten_output_fields(value, prefix=full_key))
            else:
                fields.append(full_key)
        elif isinstance(value, list) and value and isinstance(value[0], dict):
            list_prefix = f"{full_key}[]"
            fields.extend(_flatten_output_fields(value[0], prefix=list_prefix))
        else:
            fields.append(full_key)
    return fields


SEARCH_SEMANTIC_RESPONSE_TEMPLATE: dict[str, Any] = {
    "query": "",
    "file_id": "",
    "evidence_aware": False,
    "total_results": 0,
    "results": [
        {
            "node_id": "",
            "similarity": 0.0,
            "importance": 0.0,
            "summary": "",
            "tokens": 0,
        }
    ],
    "tip": "",
    "score_explanation": {
        "similarity": "",
        "importance": "",
    },
    "temporal_filters": {
        "as_of": "",
        "include_invalidated": False,
    },
    "evidence": {
        "sufficient": True,
        "best_score": 0.0,
        "threshold": 0.0,
        "used_expanded_search": False,
        "message": "",
    },
}


def get_search_semantic_output_fields() -> list[str]:
    """Return the field paths of the search_semantic response for the help tool."""
    return _flatten_output_fields(SEARCH_SEMANTIC_RESPONSE_TEMPLATE)


READ_SKELETON_RESPONSE_TEMPLATE: dict[str, Any] = {
    "file_id": "",
    "total_nodes": 0,
    "total_tokens": 0,
    "skeleton_tokens": 0,
    "compression_ratio": 0.0,
    "skeleton_text": "",
    # Only if the argument cache_stable_prefix is true: skeleton text that does not depend on the
    # query, so that a client can use it as a stable prompt prefix. None means that no such text is
    # available. In that case skeleton_text can depend on the query and is not a stable prefix either.
    "cache_stable_prefix": "",
    # Only if the argument node_map is true.
    "node_map": {},
    "selection_mode": "baseline",
    "query": "",
    "temporal_filters": {
        "as_of": "",
        "include_invalidated": False,
    },
    "evidence": {
        "sufficient": True,
        "best_score": 0.0,
        "threshold": 0.0,
        "used_expanded_search": False,
        "message": "",
        "node_ids": [],
    },
    "staleness_warning": {
        "is_stale": False,
        "reason": "",
        "cached_time": 0,
        "current_time": 0,
        "recommendation": "",
    },
    "pipeline": {
        "final_stage": "baseline",
        "stage_count": 0,
        "stages": [
            {
                "name": "baseline",
                "query": "",
                "anchor_node_count": 0,
                "evidence_used": False,
                "total_nodes": 0,
                "skeleton_tokens": 0,
                "compression_ratio": 0.0,
            }
        ],
    },
}


def get_read_skeleton_output_fields() -> list[str]:
    """Return the field paths of the read_skeleton response for the help tool."""
    return _flatten_output_fields(READ_SKELETON_RESPONSE_TEMPLATE)


# Documents below this size can grow, because the headers and node IDs of a skeleton need tokens
# too. The ingest response then contains a note.
_SMALL_INPUT_TOKEN_THRESHOLD = 1000


INGEST_CONTEXT_RESPONSE_TEMPLATE: dict[str, Any] = {
    "status": "success",
    "file_id": "",
    "total_nodes": 0,
    "total_tokens": 0,
    "skeleton_tokens": 0,
    "compression_ratio": 0.0,
    "token_savings": 0,
    "token_savings_percent": 0.0,
    "estimate": {
        "estimated_ratio": 0.0,
        "estimated_compressed": 0,
        "confidence": "",
        "reasoning": "",
        "accuracy": "",
    },
    "note": None,
    "chunking_strategy_used": "",
    "query_skeleton": None,
    "message": "",
    "file_sync_enabled": False,
    "file_path": "",
    "version": 0,
}


def get_ingest_context_output_fields() -> list[str]:
    """Return the field paths of the ingest_context response for the help tool."""
    return _flatten_output_fields(INGEST_CONTEXT_RESPONSE_TEMPLATE)


RECOMMEND_FIDELITY_RESPONSE_TEMPLATE: dict[str, Any] = {
    "recommended_level": "",
    "confidence": 0.0,
    "reasoning": "",
    "token_estimate": 0,
    "alternatives": [],
    "usage_tip": "",
}


def get_recommend_fidelity_output_fields() -> list[str]:
    """Return the field paths of the recommend_fidelity response for the help tool."""
    return _flatten_output_fields(RECOMMEND_FIDELITY_RESPONSE_TEMPLATE)


def validate_file_id(
    file_id: str,
    context: HandlerContext,
    must_exist: bool = True,
    args: dict[str, Any] | None = None,
) -> None:
    """Check that file_id is set and names a document in the scope of the caller.

    Args:
        file_id: Internal document identifier, including its scope
        context: Server context with the compressor
        must_exist: Whether the document must exist
        args: Tool arguments with the scope fields. Without them, the scope in ``file_id`` is used.

    Raises:
        ValueError: If the check fails. The message suggests similar identifiers.
    """
    if not file_id:
        raise SmartError.missing_required_field("file_id", "function call")

    if must_exist:
        if args is not None:
            scope_kw = _scope_kwargs(args)
        else:
            parsed = parse_scoped_file_id(file_id)
            scope_kw = {
                "workspace_id": parsed["workspace_id"],
                "user_id": parsed["user_id"],
                "agent_id": parsed["agent_id"],
                "session_id": parsed["session_id"],
            }

        if file_id not in context["compressor"].graphs or not scope_matches(file_id, **scope_kw):
            available = [
                display_file_id(doc_id)
                for doc_id in context["compressor"].graphs.keys()
                if scope_matches(doc_id, **scope_kw)
            ]
            visible_id = display_file_id(file_id)
            if not available:
                raise ValueError(
                    f"Document '{visible_id}' not found. No documents ingested yet.\n"
                    "Add a document with ingest_context() first."
                )
            raise SmartError.file_id_not_found(visible_id, available)


def validate_node_ids(
    node_ids: list[str],
    context: HandlerContext,
    args: dict[str, Any] | None = None,
) -> None:
    """Check that all node IDs exist in the scope of the caller.

    Args:
        node_ids: Node IDs to check
        context: Server context with the compressor
        args: Tool arguments with the scope fields. Without them, only the existence is checked.

    Raises:
        ValueError: If the check fails. The message suggests similar node IDs.
    """
    if not node_ids:
        raise SmartError.missing_required_field("node_ids", "function call")

    scope_kw = _scope_kwargs(args) if args is not None else _scope_kwargs({})
    if args is not None:
        for nid in node_ids:
            if not scope_matches(extract_file_id_from_node(nid), **scope_kw):
                raise ValueError(
                    f"Node ID '{nid}' not found.\n" "Use read_skeleton() to see the valid node IDs."
                )

    invalid_nodes = [nid for nid in node_ids if nid not in context["compressor"].chunks]
    if invalid_nodes:
        file_id = extract_file_id_from_node(node_ids[0])
        valid_nodes = [
            nid
            for nid in context["compressor"].chunks.keys()
            if extract_file_id_from_node(nid) == file_id
            and scope_matches(extract_file_id_from_node(nid), **scope_kw)
        ]

        if not valid_nodes:
            raise ValueError(
                f"Invalid node IDs: {invalid_nodes[:3]}\n"
                f"No nodes found for '{display_file_id(file_id)}'. The document may not be ingested.\n"
                f"Add it with ingest_context() first."
            )

        raise SmartError.node_id_not_found(invalid_nodes[0], valid_nodes, display_file_id(file_id))


def validate_token_count(available_tokens: int, max_tokens: int | None = None) -> None:
    """Raise ValueError if ``available_tokens`` is not positive or exceeds ``max_tokens``."""
    if available_tokens < 0:
        raise ValueError(f"available_tokens must be non-negative, got {available_tokens}")

    if available_tokens == 0:
        raise ValueError(
            "available_tokens is 0, so there is no space for content.\n"
            "Provide a positive number, for example 10000."
        )

    if max_tokens is not None and available_tokens > max_tokens:
        raise ValueError(
            f"available_tokens ({available_tokens}) exceeds max_tokens ({max_tokens})\n"
            "Lower available_tokens or raise max_tokens."
        )
