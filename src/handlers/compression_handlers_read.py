"""Handlers that read, expand and search documents."""

import asyncio
import json
from typing import Any

from .compression_handlers_common import (
    FidelityLevel,
    HandlerContext,
    analysis_tool,
    chunks_for_file,
    coerce_timestamp,
    display_file_id,
    extract_file_id_from_node,
    format_timestamp,
    logger,
    resolve_anchored_node_ids,
    run_read_skeleton_pipeline,
    scope_matches,
    validate_file_id,
    validate_node_ids,
    validate_token_count,
    _call_explicit_optional_method,
    _compressor_temporal_graph,
    _scope_file_filter,
    _scope_filtered_results,
    _scope_kwargs,
    _scoped_file_id,
    _temporal_excluded_node_ids,
    _temporal_filter_search_results,
)
from .token_optimization_handlers import selected_profile
from .ingest_state import (
    save_refreshed_documents,
)


def _search_ranking() -> str:
    from ..constants import SEARCH_RANKING

    return SEARCH_RANKING


async def _stable_prefix(
    compressor: Any, scoped_file_id: str, excluded_node_ids: set[str]
) -> str | None:
    """Return the skeleton that does not depend on the query, for use as a cached prompt prefix.

    Nodes with facts that are not valid are left out. This skeleton is not kept, because other calls
    can ask for another time.

    If the skeleton from the ingestion is missing, for example after a restart, it is generated
    again. If that fails, the result is None instead of a text that depends on the query.
    """
    cache = getattr(compressor, "_baseline_skeleton_cache", None)
    if not isinstance(cache, dict):
        return None
    if excluded_node_ids:
        cache = {}
    if scoped_file_id not in cache:
        try:
            options = {"exclude_node_ids": excluded_node_ids} if excluded_node_ids else {}
            baseline = await asyncio.to_thread(
                compressor._generate_skeleton, scoped_file_id, **options
            )
        except Exception as exc:
            logger.warning(f"The stable prefix could not be generated: {exc}", exc_info=True)
            return None
        cache[scoped_file_id] = baseline.skeleton_text
    return cache[scoped_file_id]


def _staleness_warning(
    context: HandlerContext, scoped_file_id: str, file_id: str
) -> dict[str, Any] | None:
    """Return a warning if the source file of a document changed after it was ingested.

    Without a source file on this machine there is no warning, because the document cannot be
    updated from it. This is the case when a remote client sends the path of its own file.
    """
    if scoped_file_id not in context["sync_manager"].file_metadata:
        return None
    status = context["sync_manager"].check_file_sync(scoped_file_id)
    if status["in_sync"] or not status.get("has_source_file", False):
        return None

    recommendation = "Ingest the file again with ingest_context."
    if "refresh_document" in context.get("enabled_tool_names", ["refresh_document"]):
        recommendation = (
            f"Update the document with refresh_document('{file_id}'), or ingest the file again "
            "with ingest_context."
        )
    return {
        "is_stale": True,
        "reason": status["reason"],
        "cached_time": status.get("cached_mtime"),
        "current_time": status.get("current_mtime"),
        "recommendation": recommendation,
    }


async def handle_read_skeleton(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return the skeleton of a document.

    Args:
        context: Server context
        args: Tool argument ``file_id``, and optionally ``selection_mode``, ``query``, ``top_k``,
            ``min_similarity``, ``anchored_keywords``, ``as_of`` and ``include_invalidated``

    Returns:
        JSON string with the skeleton, its statistics, and a warning if the source file changed

    Raises:
        ValueError: If an argument is invalid or the document does not exist
        RuntimeError: If the skeleton cannot be generated
    """
    file_id = args["file_id"]
    scoped_file_id = _scoped_file_id(file_id, args)
    selection_mode = args.get("selection_mode", "auto")
    query = args.get("query")
    top_k = args.get("top_k", 5)
    min_similarity = args.get("min_similarity")
    excluded_node_ids = _temporal_excluded_node_ids(context, args, scoped_file_id)

    valid_modes = {"baseline", "query_guided", "evidence_aware", "auto"}
    if selection_mode not in valid_modes:
        raise ValueError(
            f"Invalid selection_mode: '{selection_mode}'\n"
            f"Tip: Valid modes: {sorted(valid_modes)}"
        )
    # "auto" derives a query from the document structure when none is given.
    if selection_mode in {"query_guided", "evidence_aware"} and not query:
        raise ValueError(
            f"query is required when selection_mode='{selection_mode}'\n"
            "Tip: Provide the question that the skeleton must answer."
        )

    validate_file_id(scoped_file_id, context, must_exist=True, args=args)

    logger.info(f"Reading skeleton: {scoped_file_id}")

    staleness_warning = _staleness_warning(context, scoped_file_id, file_id)

    try:
        compressor = context["compressor"]
        anchored_keywords = args.get("anchored_keywords", [])
        anchored_node_ids = (
            resolve_anchored_node_ids(compressor.chunks, scoped_file_id, anchored_keywords)
            if anchored_keywords
            else set()
        )

        # Joining the chunks restores enough of the document structure for the heuristics of
        # "auto". Their order is approximate, because node IDs are sorted as text (n10 before n2).
        raw_text_for_auto: str | None = None
        if selection_mode == "auto":
            try:
                file_chunks = chunks_for_file(compressor.chunks, scoped_file_id)
                raw_text_for_auto = "\n\n".join(node.text for _, node in file_chunks)
            except (AttributeError, TypeError):
                raw_text_for_auto = None

        # The pipeline is CPU-bound. A worker thread keeps the event loop responsive.
        pipeline = await asyncio.to_thread(
            run_read_skeleton_pipeline,
            compressor=compressor,
            file_id=scoped_file_id,
            selection_mode=selection_mode,
            query=query,
            top_k=top_k,
            min_similarity=min_similarity,
            anchor_node_ids=anchored_node_ids,
            excluded_node_ids=excluded_node_ids,
            raw_text=raw_text_for_auto,
        )
        skeleton_response = pipeline["final_skeleton"]
        await save_refreshed_documents(context)

        try:
            await _call_explicit_optional_method(
                compressor,
                "_access_tracker",
                "record_access",
                scoped_file_id,
                access_type="read_skeleton",
            )
            temporal_graph = _compressor_temporal_graph(compressor)
            if temporal_graph is not None:
                temporal_graph.record_access(
                    scoped_file_id,
                    access_type="read_skeleton",
                    metadata={"query": query, "selection_mode": selection_mode},
                )
        except Exception as exc:
            logger.warning(f"Access tracking failed for '{file_id}': {exc}")

        response = {
            "file_id": file_id,
            "total_nodes": skeleton_response.total_nodes,
            "total_tokens": skeleton_response.total_tokens,
            "skeleton_tokens": skeleton_response.skeleton_tokens,
            "compression_ratio": skeleton_response.compression_ratio,
            "skeleton_text": skeleton_response.skeleton_text,
            "selection_mode": args.get("selection_mode", "auto"),
            "selection_mode_resolved": pipeline.get(
                "selection_mode_resolved", pipeline["final_stage"]
            ),
            "temporal_filters": {
                "as_of": (
                    format_timestamp(coerce_timestamp(args["as_of"])) if args.get("as_of") else None
                ),
                "include_invalidated": args.get("include_invalidated", False),
            },
            "pipeline": {
                "final_stage": pipeline["final_stage"],
                "stage_count": pipeline["stage_count"],
                "stages": pipeline["stages"],
            },
        }

        # These two fields repeat most of the skeleton, so they are returned only on request.
        if args.get("cache_stable_prefix"):
            response["cache_stable_prefix"] = (
                skeleton_response.skeleton_text
                if selection_mode == "baseline"
                else await _stable_prefix(compressor, scoped_file_id, excluded_node_ids)
            )
        if args.get("node_map"):
            response["node_map"] = skeleton_response.node_map
        if anchored_keywords:
            response["anchored_nodes"] = sorted(anchored_node_ids)
        if query:
            response["query"] = query
        evidence_info = pipeline["evidence"]
        if evidence_info:
            evidence_info["node_ids"] = [
                node_id for node_id in evidence_info["node_ids"] if node_id not in excluded_node_ids
            ]
            response["evidence"] = evidence_info

        if staleness_warning:
            response["staleness_warning"] = staleness_warning

        result = json.dumps(response, indent=2)
        try:
            from .token_optimization_handlers import _get_tracker, _token_estimator

            _sid = args.get("session_id") or "default"
            _model = args.get("model") or None
            _get_tracker(_sid, _model).record(
                tool_name="read_skeleton",
                original_tokens=skeleton_response.total_tokens,
                compressed_tokens=_token_estimator.count_tokens(result),
                model=_model,
                file_id=file_id,
            )
        except Exception as exc:
            logger.warning(f"SavingsTracker.record failed for read_skeleton '{file_id}': {exc}")

        return result
    except Exception as e:
        raise RuntimeError(
            f"Failed to read skeleton for '{file_id}': {str(e)}\n"
            f"Tip: Use get_stats() to check that the document was ingested."
        ) from e


async def handle_modulate_region(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return the content of nodes at a fidelity level.

    Args:
        context: Server context
        args: Tool arguments ``node_ids`` or ``node_id``, and optionally ``fidelity_level``

    Returns:
        The content, preceded by a warning if the source file changed

    Raises:
        ValueError: If an argument is invalid or a node does not exist
        RuntimeError: If the content cannot be generated
    """
    # `node_id` is a convenience for one region. `node_ids` takes precedence.
    if "node_ids" in args:
        node_ids = args["node_ids"]
    elif "node_id" in args:
        node_ids = [args["node_id"]]
    else:
        raise ValueError(
            "modulate_region requires 'node_ids' (list) or 'node_id' (string)\n"
            'Tip: Use node_id="<id>" for one node or node_ids=["<id1>", "<id2>"] for several nodes.'
        )
    profile = selected_profile(context, args)
    fidelity_str = args.get("fidelity_level") or (profile.fidelity if profile else "RAW")

    # Check the tenant scope before existence, so that the error does not reveal
    # identifiers of other tenants.
    scope_kw = _scope_kwargs(args)
    for nid in node_ids:
        nid_file_id = extract_file_id_from_node(nid)
        if not scope_matches(nid_file_id, **scope_kw):
            raise ValueError(
                f"Node ID '{nid}' not found.\n"
                "Tip: Use read_skeleton() to see the valid node IDs."
            )

    validate_node_ids(node_ids, context)

    file_id = extract_file_id_from_node(node_ids[0]) if node_ids else None
    warning = ""
    if file_id:
        visible_id = display_file_id(file_id)
        if stale := _staleness_warning(context, file_id, visible_id):
            warning = f"""
Warning: The cached version of '{visible_id}' may be stale.

{stale['reason']}

Tip: {stale['recommendation']}

The cached version is used.
---
"""

    try:
        fidelity = FidelityLevel[fidelity_str]
    except KeyError as error:
        valid_levels = [level.name for level in FidelityLevel]
        raise ValueError(
            f"Invalid fidelity_level: '{fidelity_str}'\n"
            f"Tip: Valid levels: {valid_levels}\n"
            f"   ABSTRACT: ~10 tokens (summary only)\n"
            f"   OUTLINE: ~30 tokens (summary, position and two key terms)\n"
            f"   STRUCTURE: ~50 tokens (summary, entities, token count and importance)\n"
            f"   DETAILED: ~100 tokens (summary, entities and the first sentences)\n"
            f"   RAW: original text"
        ) from error

    logger.info(f"Modulating {len(node_ids)} nodes at {fidelity_str} fidelity")

    # Blind spot detection reads this history.
    for node_id in node_ids:
        file_id = extract_file_id_from_node(node_id)
        if not scope_matches(file_id, **scope_kw):
            raise ValueError(
                f"Node ID '{node_id}' not found.\n"
                "Tip: Use read_skeleton() to see the valid node IDs."
            )
        if file_id not in context["retrieval_history"]:
            context["retrieval_history"][file_id] = []
        if node_id not in context["retrieval_history"][file_id]:
            context["retrieval_history"][file_id].append(node_id)

    try:
        result = context["compressor"].modulate_region(node_ids, fidelity)
        try:
            from ..token_estimation import TokenEstimator
            from .token_optimization_handlers import _get_tracker

            _sid = args.get("session_id") or "default"
            _model_for_savings = args.get("model") or None
            _expanded_tokens = TokenEstimator().count_tokens(result) if result else 0
            if _expanded_tokens > 0:
                _get_tracker(_sid, _model_for_savings).record_expansion_debit(
                    tool_name="modulate_region",
                    expanded_tokens=_expanded_tokens,
                    reason=f"fidelity={fidelity_str}",
                    model=_model_for_savings,
                )
        except Exception as exc:
            logger.warning(f"SavingsTracker.record_expansion_debit failed: {exc}")
        return warning + result
    except Exception as e:
        raise RuntimeError(
            f"Failed to modulate region: {str(e)}\n"
            f"Tip: Use read_skeleton() to see the valid node IDs."
        ) from e


async def handle_search_semantic(context: HandlerContext, args: dict[str, Any]) -> str:
    """Search one document or all documents in the scope of the caller for a query.

    Each result has two scores:
    - similarity: how well the node matches the query
    - importance: how central the node is in the document graph (PageRank)

    Args:
        context: Server context
        args: Tool argument ``query``, and optionally ``file_id``, ``top_k``, ``evidence_aware``,
            ``min_similarity``, ``as_of`` and ``include_invalidated``

    Returns:
        JSON string with the results and the type of their similarity score
    """
    query = args["query"]
    file_id = args.get("file_id")
    scoped_file_id = _scoped_file_id(file_id, args) if file_id else None
    top_k = args.get("top_k", 5)
    evidence_aware = args.get("evidence_aware", False)
    min_similarity = args.get("min_similarity")
    file_filter = _scope_file_filter(args)

    logger.info(
        "Semantic search: %d characters in %s", len(query), scoped_file_id or "scoped files"
    )

    # The retrieval is CPU-bound. A worker thread keeps the event loop responsive.
    compressor = context["compressor"]
    # Label for a compressor that does not report a score type. The ranking "hybrid" always uses
    # reciprocal rank fusion (RRF).
    _fallback_score_type = "rrf" if _search_ranking() == "hybrid" else "cosine"

    def _valid_score_type(candidate: object) -> str:
        # Accept only known labels, because a compressor can return any object here.
        return candidate if candidate in ("cosine", "rrf") else _fallback_score_type

    if evidence_aware:
        evidence = await asyncio.to_thread(
            compressor.retrieve_evidence,
            query=query,
            file_id=scoped_file_id,
            top_k=top_k,
            min_similarity=min_similarity,
            file_filter=file_filter,
        )
        search_results = _scope_filtered_results(evidence.scores, args)
        _ranker_score_type = _valid_score_type(getattr(evidence, "score_type", None))
    else:
        evidence = None
        # The ranking "auto" decides for each query whether to fuse the rankings, so the method that
        # reports the score type together with the results is preferred.
        typed_fn = getattr(compressor, "search_semantic_with_scores_typed", None)
        raw_results = None
        _ranker_score_type = _fallback_score_type
        if callable(typed_fn):
            typed_out = await asyncio.to_thread(
                typed_fn, query, scoped_file_id, top_k, file_filter=file_filter
            )
            if (
                isinstance(typed_out, tuple)
                and len(typed_out) == 2
                and typed_out[1] in ("cosine", "rrf")
            ):
                raw_results, _ranker_score_type = typed_out
        if raw_results is None:
            raw_results = await asyncio.to_thread(
                compressor.search_semantic_with_scores,
                query,
                scoped_file_id,
                top_k,
                file_filter=file_filter,
            )
            _ranker_score_type = _fallback_score_type
        search_results = _scope_filtered_results(raw_results, args)

    search_results = _temporal_filter_search_results(context, search_results, args)[:top_k]
    await save_refreshed_documents(context)

    # An RRF score is not a cosine similarity. The label tells callers which one they receive.
    _score_type = _ranker_score_type

    results = []
    for node_id, similarity_score in search_results:
        node = context["compressor"].chunks.get(node_id)
        if node is None:
            # The document was replaced or deleted during the search.
            continue
        summary = context["compressor"]._generate_summary(node.text, max_length=100)
        results.append(
            {
                "node_id": node_id,
                "similarity": round(similarity_score, 3),
                "score_type": _score_type,
                "importance": round(node.importance, 3),
                "summary": summary,
                "tokens": node.metadata.get("tokens", 0),
            }
        )

    response = {
        "query": query,
        "file_id": file_id,
        "evidence_aware": evidence_aware,
        "score_type": _score_type,
        "total_results": len(results),
        "results": results,
        "tip": "Use modulate_region() with node_ids to retrieve the full content.",
        "score_explanation": {
            "similarity": (
                "Reciprocal rank fusion score, not a cosine similarity. "
                "A higher value means a better match."
                if _score_type == "rrf"
                else "Cosine similarity to the query. A higher value means a better match."
            ),
            "importance": "Centrality in the document graph (PageRank). "
            "A higher value means a more central node.",
        },
        "temporal_filters": {
            "as_of": (
                format_timestamp(coerce_timestamp(args["as_of"])) if args.get("as_of") else None
            ),
            "include_invalidated": args.get("include_invalidated", False),
        },
    }
    if evidence is not None:
        response["evidence"] = {
            "sufficient": evidence.sufficient,
            "best_score": round(evidence.best_score, 3),
            "threshold": evidence.threshold,
            "used_expanded_search": evidence.used_expanded_search,
            "message": evidence.message,
        }

    try:
        compressor = context["compressor"]
        if hasattr(compressor, "_access_tracker"):
            accessed_files = set()
            for r in results:
                fid = extract_file_id_from_node(r["node_id"])
                if fid:
                    accessed_files.add(fid)
            for fid in accessed_files:
                await _call_explicit_optional_method(
                    compressor,
                    "_access_tracker",
                    "record_access",
                    fid,
                    access_type="search_semantic",
                )
                temporal_graph = _compressor_temporal_graph(compressor)
                if temporal_graph is not None:
                    temporal_graph.record_access(
                        fid,
                        access_type="search_semantic",
                        metadata={"query": query},
                    )
    except Exception as exc:
        logger.warning(f"Access tracking failed during semantic search: {exc}")

    return json.dumps(response, indent=2)


async def handle_adapt_to_context_window(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return a skeleton that fits the free part of the context window.

    Args:
        context: Server context
        args: Tool arguments ``file_id`` and ``available_tokens``, and optionally ``max_tokens``
            (default: 100000) and ``query_priority`` (0.0 to 1.0, default: 0.5)

    Raises:
        ValueError: If an argument is invalid or the document does not exist
        RuntimeError: If the skeleton cannot be generated
    """
    file_id = args["file_id"]
    scoped_file_id = _scoped_file_id(file_id, args)
    available_tokens = args["available_tokens"]
    max_tokens = args.get("max_tokens", 100000)
    query_priority = args.get("query_priority", 0.5)

    validate_file_id(scoped_file_id, context, must_exist=True, args=args)
    validate_token_count(available_tokens, max_tokens)

    if not 0.0 <= query_priority <= 1.0:
        raise ValueError(
            f"query_priority must be between 0.0 and 1.0, got {query_priority}\n"
            "Tip: 0.0 is a low priority, 0.5 a medium priority and 1.0 a high priority."
        )

    logger.info(
        f"Adapting skeleton for {file_id}: {available_tokens}/{max_tokens} tokens available"
    )

    try:
        result = analysis_tool(context, "context_window_adapter").adapt_to_context_window(
            file_id=scoped_file_id,
            available_tokens=available_tokens,
            max_tokens=max_tokens,
            query_priority=query_priority,
        )
        return result
    except Exception as e:
        raise RuntimeError(
            f"Failed to adapt to context window: {str(e)}\n"
            "Tip: Check that the document exists and the token counts are valid."
        ) from e


async def handle_multilevel_encode(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return a skeleton that adds less important nodes while enough tokens remain.

    Args:
        context: Server context
        args: Tool arguments ``file_id`` and ``available_tokens``

    Raises:
        ValueError: If an argument is invalid or the document does not exist
        RuntimeError: If the skeleton cannot be generated
    """
    file_id = args["file_id"]
    scoped_file_id = _scoped_file_id(file_id, args)
    available_tokens = args["available_tokens"]

    validate_file_id(scoped_file_id, context, must_exist=True, args=args)
    validate_token_count(available_tokens)

    logger.info(
        f"Generating multi-level encoding for {file_id}: {available_tokens} tokens available"
    )

    try:
        result = analysis_tool(context, "multilevel_encoder").generate_adaptive_skeleton(
            scoped_file_id, available_tokens
        )
        return result
    except Exception as e:
        raise RuntimeError(
            f"Failed to generate multi-level encoding: {str(e)}\n"
            "Tip: Check that the document exists and the token counts are valid."
        ) from e
