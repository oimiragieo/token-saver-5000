"""Handlers that ingest, read, search and delete documents."""

from .. import constants
from ..account_registry import account_scope
from ..structured_bundles import HandoffBundleRegistry
from .compression_handlers_common import (
    chunks_for_file,
    classify_estimate_accuracy,
    resolve_anchored_node_ids,
    run_read_skeleton_pipeline,
    _call_explicit_optional_method,
    _compressor_temporal_graph,
    _generate_skeleton_with_optional_filters,
    _has_scope_args,
    _is_structured_markdown,
    _resolve_awaitable,
    _resolve_chunking_strategy,
    _scoped_file_id,
    _scoped_global_stats,
    _scope_file_filter,
    _scope_filtered_file_ids,
    _scope_filtered_results,
    _scope_kwargs,
    _scope_label,
    _SMALL_INPUT_TOKEN_THRESHOLD,
    _temporal_excluded_node_ids,
    _temporal_filter_search_results,
    _temporal_graph,
)
from .compression_handlers_common import *  # noqa: F403, F401
from .compression_handlers_fidelity import handle_recommend_fidelity as handle_recommend_fidelity
from .token_optimization_handlers import selected_profile
from .ingest_state import (
    _defines,
    commit_capacity,
    record_source,
    release_capacity,
    reserve_capacity,
    save_document,
    save_refreshed_documents,
    save_sync_metadata,
)


def _search_ranking() -> str:
    from ..constants import SEARCH_RANKING

    return SEARCH_RANKING


async def handle_ingest(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle ingest_context tool call.

    Args:
        context: Server context dict with compressor, persistence, resource_manager, etc.
        args: Tool arguments containing file_id, either text or file_url, and optional file_path
            and metadata

    Returns:
        JSON string with ingestion results including compression stats

    Raises:
        ValueError: If validation fails or the rate limit is exceeded
        RuntimeError: If ingestion fails
    """
    try:
        await RATE_LIMITERS["ingest"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError("Rate limit exceeded for document ingestion. Please retry in a moment.")

    text_arg: str | None = args.get("text")
    file_url: str | None = args.get("file_url")
    source_url: str | None = None

    if text_arg is not None and file_url is not None:
        raise ValueError(
            "'text' and 'file_url' are mutually exclusive. Provide only one.\n"
            "Tip: Use 'text' for inline content or 'file_url' to fetch from a remote HTTPS URL."
        )

    if file_url is not None:
        try:
            text_arg = await fetch_url(file_url)
            source_url = file_url
            logger.info(f"Fetched {len(text_arg):,} chars from {file_url}")
        except URLFetchError as exc:
            raise ValueError(
                f"Failed to fetch file_url '{file_url}': {exc}\n" f"Error code: {exc.code}"
            ) from exc

    if text_arg is None:
        raise ValueError(
            "Either 'text' or 'file_url' is required.\n"
            "Tip: Provide inline document content via 'text', "
            "or a remote HTTPS URL via 'file_url'."
        )

    text: str = text_arg

    file_id = args["file_id"]
    file_path = args.get("file_path")
    metadata = args.get("metadata")
    scoped_file_id = _scoped_file_id(file_id, args)

    skeleton_ratio_arg = args.get("skeleton_ratio")
    if skeleton_ratio_arg is not None and skeleton_ratio_arg != "auto":
        _is_number = isinstance(skeleton_ratio_arg, (int, float)) and not isinstance(
            skeleton_ratio_arg, bool
        )
        if not _is_number or not (0.0 < skeleton_ratio_arg <= 1.0):
            raise ValueError(
                f"Invalid skeleton_ratio: {skeleton_ratio_arg!r}\n"
                "Tip: skeleton_ratio must be a number in (0.0, 1.0], or the string 'auto'."
            )

    profile = selected_profile(context, args)
    if skeleton_ratio_arg is None and profile is not None:
        skeleton_ratio_arg = profile.skeleton_ratio

    text_bytes = len(text.encode("utf-8"))
    if text_bytes > MAX_TEXT_LENGTH_BYTES:
        raise ValueError(
            f"Text content too large: {text_bytes:,} bytes (max: {MAX_TEXT_LENGTH_BYTES:,})\n"
            "Tip: Split large documents into smaller chunks before ingestion."
        )

    # An unchecked path would allow access outside the allowed directories (CWE-22).
    if file_path:
        try:
            file_path = context["path_validator"].validate(file_path)
            logger.info(f"File path validated: {file_path}")
        except ValueError as e:
            raise ValueError(
                f"Invalid file_path: {str(e)}\n"
                "Tip: File paths must be within the allowed directories."
            ) from e

    if not text or len(text.strip()) == 0:
        raise ValueError(
            "text cannot be empty\n"
            "Tip: Provide document content to ingest (minimum ~20 characters recommended)"
        )

    if len(text) < 20:
        raise ValueError(
            f"text is too short ({len(text)} chars)\n"
            "Tip: Provide at least 20 characters for meaningful semantic analysis"
        )

    validate_file_id(scoped_file_id, context, must_exist=False)

    logger.info(
        f"Ingesting document: {scoped_file_id} ({len(text)} chars, {text_bytes / 1024:.1f}KB)"
    )

    advisor = CompressionAdvisor()
    # Estimate with the ratio that the engine will use.
    _estimate_ratio = skeleton_ratio_arg
    if _estimate_ratio is None or _estimate_ratio == "auto":
        _estimate_ratio = compute_adaptive_ratio(len(text.split()))
    estimate = advisor.estimate_compression(text, skeleton_ratio=_estimate_ratio)
    logger.info(
        f"Compression estimate: {estimate.compression_ratio:.1f}× "
        f"({estimate.original_tokens} → ~{estimate.estimated_compressed} tokens)"
    )

    # Reserve capacity before the ingestion, so that parallel calls cannot exceed the limits.
    reservation_token = await reserve_capacity(context, scoped_file_id, text)
    try:
        chunking_strategy, chunking_strategy_used = _resolve_chunking_strategy(args, text)
        # ingest_file_async also generates the baseline skeleton for cache_stable_prefix,
        # so the ratio of this document must be set first.
        context["compressor"].set_file_skeleton_ratio(scoped_file_id, skeleton_ratio_arg)
        skeleton = await context["compressor"].ingest_file_async(
            text, scoped_file_id, metadata, chunking_strategy=chunking_strategy
        )
        await commit_capacity(context, reservation_token, scoped_file_id, text)
    except BaseException as e:
        await release_capacity(context, reservation_token)
        if not isinstance(e, Exception):  # a cancelled request is not a failed ingest
            raise
        raise RuntimeError(
            f"Failed to ingest document: {str(e)}\n"
            "Tip: Check that text is valid and file_id contains only alphanumeric and underscores"
        ) from e

    doc_persisted = await save_document(context, scoped_file_id)
    await record_source(
        context, scoped_file_id, text, skeleton, file_path=file_path, metadata=metadata
    )
    sync_persisted = await save_sync_metadata(context)

    context["retrieval_history"][scoped_file_id] = []

    actual_ratio = skeleton.compression_ratio
    estimate_accuracy = classify_estimate_accuracy(
        actual=actual_ratio, estimated=estimate.compression_ratio
    )

    token_savings_percent = (
        round((1 - skeleton.skeleton_tokens / skeleton.total_tokens) * 100, 1)
        if skeleton.total_tokens > 0
        else 0.0
    )

    # The type checks keep the response serializable when the advisor omits a field.
    estimate_out: Dict[str, Any] = {
        "estimated_ratio": estimate.compression_ratio,
        "accuracy": estimate_accuracy,
    }
    if isinstance(getattr(estimate, "estimated_compressed", None), int):
        estimate_out["estimated_compressed"] = estimate.estimated_compressed
    if isinstance(getattr(estimate, "confidence", None), str):
        estimate_out["confidence"] = estimate.confidence
    if isinstance(getattr(estimate, "reasoning", None), str):
        estimate_out["reasoning"] = estimate.reasoning

    note = None
    if token_savings_percent <= 0.0 and 0 < skeleton.total_tokens < _SMALL_INPUT_TOKEN_THRESHOLD:
        note = (
            f"The input is too small to compress: at {skeleton.total_tokens} tokens the "
            "skeleton structure adds more tokens than it removes."
        )

    response = {
        "status": "success",
        "file_id": file_id,
        "total_nodes": skeleton.total_nodes,
        "total_tokens": skeleton.total_tokens,
        "skeleton_tokens": skeleton.skeleton_tokens,
        "compression_ratio": skeleton.compression_ratio,
        "token_savings": skeleton.total_tokens - skeleton.skeleton_tokens,
        "token_savings_percent": token_savings_percent,
        "estimate": estimate_out,
        "note": note,
        "persisted": doc_persisted,
        "sync_persisted": sync_persisted,
        "chunking_strategy_used": chunking_strategy_used,
        "message": f"Document ingested successfully with {skeleton.total_nodes} semantic nodes",
    }
    if not doc_persisted:
        response["persistence_warning"] = (
            "Document was ingested in memory, but persistent storage save was not confirmed; "
            "state may be lost on restart."
        )
    if not sync_persisted:
        response["sync_warning"] = (
            "Document was ingested, but file sync metadata persistence was not confirmed."
        )

    try:
        response["cost_savings"] = compute_cost_savings(
            original_tokens=skeleton.total_tokens,
            compressed_tokens=skeleton.skeleton_tokens,
        ).to_dict()
    except Exception as exc:
        logger.warning(f"Cost savings calculation failed for '{file_id}': {exc}")
        response["cost_savings"] = None

    try:
        from .token_optimization_handlers import _get_tracker

        _sid = args.get("session_id") or "default"
        _model_for_savings = args.get("model") or None
        _get_tracker(_sid, _model_for_savings).record(
            tool_name="ingest_context",
            original_tokens=skeleton.total_tokens,
            compressed_tokens=skeleton.skeleton_tokens,
            model=_model_for_savings,
            file_id=file_id,
        )
    except Exception as exc:
        logger.warning(f"SavingsTracker.record failed for '{file_id}': {exc}")

    try:
        metrics = get_metrics()
        fidelity_label = args.get("fidelity_level", "BALANCED")
        metrics.record_compression_ratio(skeleton.compression_ratio, fidelity_label)
        metrics.increment_documents_processed("ingest", fidelity_label, "success")
    except Exception as exc:
        logger.warning(f"Metrics recording failed for '{file_id}': {exc}")

    try:
        compressor = context["compressor"]
        content_type = args.get("content_type", "general")
        await _call_explicit_optional_method(
            compressor, "_access_tracker", "record_access", scoped_file_id
        )
        replay_hook = inspect.getattr_static(compressor, "_compression_replay", None)
        if replay_hook is not None:
            from ..fidelity_scoring import compute_fidelity_score

            fidelity = 0.0
            try:
                original_text = text
                if original_text and skeleton.skeleton_text:
                    emb_mgr = compressor.model
                    fidelity = await asyncio.to_thread(
                        compute_fidelity_score,
                        original_text,
                        skeleton.skeleton_text,
                        emb_mgr.encode,
                    )
            except Exception as exc:
                logger.warning(f"Fidelity scoring failed for '{file_id}': {exc}")
            with account_scope(context):
                await _call_explicit_optional_method(
                    compressor,
                    "_compression_replay",
                    "record",
                    doc_id=scoped_file_id,
                    content_type=content_type,
                    input_tokens=skeleton.total_tokens,
                    output_tokens=skeleton.skeleton_tokens,
                    ratio=skeleton.compression_ratio,
                    fidelity_score=fidelity,
                )
            response["fidelity_score"] = round(fidelity, 4)
        temporal_graph = _compressor_temporal_graph(compressor)
        if temporal_graph is not None:
            graph = compressor.graphs.get(scoped_file_id)
            facts = []
            if graph is not None:
                chunks = compressor.chunks
                for node_id in graph.nodes():
                    node = chunks.get(node_id)
                    if node is None or extract_file_id_from_node(node_id) != scoped_file_id:
                        continue
                    facts.append(
                        {
                            "fact_id": node_id,
                            "content": node.text,
                            "metadata": {
                                "tokens": node.metadata.get("tokens", 0),
                                "importance": round(node.importance, 4),
                                "entities": node.metadata.get("entities", [])[:5],
                            },
                        }
                    )
            temporal_graph.record_document_state(
                scoped_file_id,
                facts,
                metadata={
                    "content_type": content_type,
                    "compression_ratio": round(skeleton.compression_ratio, 4),
                },
            )
            temporal_graph.record_event(
                "document_ingested",
                doc_id=scoped_file_id,
                summary=f"Ingested {len(facts)} facts",
                metadata={"content_type": content_type},
            )
    except Exception as exc:
        logger.warning(f"Access and replay tracking failed for '{file_id}': {exc}")

    if file_path:
        response["file_sync_enabled"] = True
        response["file_path"] = file_path
        response["version"] = 1

    if source_url is not None:
        response["source_url"] = source_url

    # An optional query returns a query-guided skeleton in the same call.
    inline_query = args.get("query")
    if inline_query and skeleton.total_nodes >= 3:
        try:
            query_skeleton_payload = run_read_skeleton_pipeline(
                compressor=context["compressor"],
                file_id=scoped_file_id,
                selection_mode="query_guided",
                query=inline_query,
                top_k=args.get("top_k", 5),
                min_similarity=args.get("min_similarity"),
            )
            # SkeletonResponse is not JSON serializable, so copy its scalar fields.
            inline_skeleton = query_skeleton_payload["final_skeleton"]
            response["query_skeleton"] = {
                "total_nodes": inline_skeleton.total_nodes,
                "total_tokens": inline_skeleton.total_tokens,
                "skeleton_tokens": inline_skeleton.skeleton_tokens,
                "compression_ratio": inline_skeleton.compression_ratio,
                "skeleton_text": inline_skeleton.skeleton_text,
                "node_map": inline_skeleton.node_map,
                "selection_mode_resolved": query_skeleton_payload.get(
                    "selection_mode_resolved", query_skeleton_payload["final_stage"]
                ),
                "evidence": query_skeleton_payload.get("evidence"),
                "pipeline": {
                    "final_stage": query_skeleton_payload["final_stage"],
                    "stage_count": query_skeleton_payload["stage_count"],
                    "stages": query_skeleton_payload["stages"],
                },
            }
        except Exception as exc:
            logger.warning(f"Inline query failed for '{file_id}': {exc}")
            response["query_skeleton"] = None

    return json.dumps(response, indent=2)


async def handle_read_skeleton(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle read_skeleton tool call.

    Args:
        context: Server context dict
        args: Tool arguments containing file_id

    Returns:
        JSON string with skeleton data and optional staleness warning

    Raises:
        RuntimeError: If reading skeleton fails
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
            "Tip: Provide a natural-language query to guide anchor selection."
        )

    validate_file_id(scoped_file_id, context, must_exist=True, args=args)

    logger.info(f"Reading skeleton: {scoped_file_id}")

    # Without a source file on this machine there is nothing to refresh from, for example
    # when a remote client sends the path of its own file. In that case there is no warning.
    staleness_warning = None
    if scoped_file_id in context["sync_manager"].file_metadata:
        status = context["sync_manager"].check_file_sync(scoped_file_id)
        if not status["in_sync"] and status.get("has_source_file", False):
            staleness_warning = {
                "is_stale": True,
                "reason": status["reason"],
                "cached_time": status.get("cached_mtime"),
                "current_time": status.get("current_mtime"),
                "recommendation": f"Use refresh_document('{file_id}') to update or diff_cached_file('{file_id}') to see changes",
            }

    try:
        compressor = context["compressor"]
        anchored_keywords = args.get("anchored_keywords", [])
        anchored_node_ids = (
            resolve_anchored_node_ids(compressor.chunks, scoped_file_id, anchored_keywords)
            if anchored_keywords
            else set()
        )

        # The stored chunks are in insertion order, so joining them restores enough of the
        # document structure for the heuristics of "auto". Without text, "auto" uses baseline.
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

        # `cache_stable_prefix` must not depend on the query: callers use it as a stable
        # prefix for prompt caching (arXiv 2607.15516). If the cached baseline is missing, for
        # example after a restart, it is generated again from the graph. If that fails, the
        # value is None instead of a query-dependent text.
        cache_stable_prefix = skeleton_response.skeleton_text
        if selection_mode != "baseline":
            baseline_cache = getattr(compressor, "_baseline_skeleton_cache", None)
            if isinstance(baseline_cache, dict) and scoped_file_id in baseline_cache:
                cache_stable_prefix = baseline_cache[scoped_file_id]
            elif isinstance(baseline_cache, dict):
                try:
                    baseline_response = await asyncio.to_thread(
                        compressor._generate_skeleton, scoped_file_id
                    )
                    cache_stable_prefix = baseline_response.skeleton_text
                    if isinstance(baseline_cache, dict):
                        baseline_cache[scoped_file_id] = cache_stable_prefix
                except Exception as exc:
                    logger.warning(
                        f"cache_stable_prefix baseline recompute failed for '{file_id}': {exc}",
                        exc_info=True,
                    )
                    cache_stable_prefix = None

        response = {
            "file_id": file_id,
            "total_nodes": skeleton_response.total_nodes,
            "total_tokens": skeleton_response.total_tokens,
            "skeleton_tokens": skeleton_response.skeleton_tokens,
            "compression_ratio": skeleton_response.compression_ratio,
            "skeleton_text": skeleton_response.skeleton_text,
            "cache_stable_prefix": cache_stable_prefix,
            "node_map": skeleton_response.node_map,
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

        try:
            from .token_optimization_handlers import _get_tracker

            _sid = args.get("session_id") or "default"
            _model = args.get("model") or None
            _get_tracker(_sid, _model).record(
                tool_name="read_skeleton",
                original_tokens=skeleton_response.total_tokens,
                compressed_tokens=skeleton_response.skeleton_tokens,
                model=_model,
                file_id=file_id,
            )
        except Exception as exc:
            logger.warning(f"SavingsTracker.record failed for read_skeleton '{file_id}': {exc}")

        return json.dumps(response, indent=2)
    except Exception as e:
        raise RuntimeError(
            f"Failed to read skeleton for '{file_id}': {str(e)}\n"
            f"Tip: Verify the document was ingested successfully with get_stats()"
        ) from e


async def handle_modulate_region(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle modulate_region tool call.

    Args:
        context: Server context dict
        args: Tool arguments containing node_ids and optional fidelity_level

    Returns:
        Modulated content with optional staleness warning

    Raises:
        ValueError: If validation fails
        RuntimeError: If modulation fails
    """
    # `node_id` is a convenience for one region. `node_ids` takes precedence.
    if "node_ids" in args:
        node_ids = args["node_ids"]
    elif "node_id" in args:
        node_ids = [args["node_id"]]
    else:
        raise ValueError(
            "modulate_region requires `node_ids` (list) or `node_id` (single string)\n"
            '[TIP] For one region: node_id="<id>". For many: node_ids=["<id1>", "<id2>"]'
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
                "Tip: Use read_skeleton() to see valid node IDs in your scope."
            )

    validate_node_ids(node_ids, context)

    file_id = extract_file_id_from_node(node_ids[0]) if node_ids else None
    warning = ""
    if file_id and file_id in context["sync_manager"].file_metadata:
        status = context["sync_manager"].check_file_sync(file_id)
        if not status["in_sync"]:
            visible_id = display_file_id(file_id)
            warning = f"""
Warning: The cached version of '{visible_id}' may be stale.

{status['reason']}

Tip: Use refresh_document('{visible_id}') to update it.

The cached version is used.
---
"""

    try:
        fidelity = FidelityLevel[fidelity_str]
    except KeyError:
        valid_levels = [level.name for level in FidelityLevel]
        raise ValueError(
            f"Invalid fidelity_level: '{fidelity_str}'\n"
            f"Tip: Valid levels: {valid_levels}\n"
            f"   ABSTRACT: ~10 tokens (summary only)\n"
            f"   OUTLINE: ~30 tokens (summary + section markers)\n"
            f"   STRUCTURE: ~50 tokens (headers + entities)\n"
            f"   DETAILED: ~100 tokens (summary + excerpts)\n"
            f"   RAW: Full original text"
        )

    logger.info(f"Modulating {len(node_ids)} nodes at {fidelity_str} fidelity")

    # Blind spot detection reads this history.
    for node_id in node_ids:
        file_id = extract_file_id_from_node(node_id)
        if not scope_matches(file_id, **scope_kw):
            raise ValueError(
                f"Node ID '{node_id}' not found.\n"
                "Tip: Use read_skeleton() to see valid node IDs in your scope."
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
            f"Tip: Verify node IDs are valid with read_skeleton()"
        ) from e


async def handle_search_semantic(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle search_semantic tool call.

    Each result has two scores:
    - similarity: how well the node matches the query
    - importance: how central the node is in the document graph (PageRank)

    Args:
        context: Server context dict
        args: Tool arguments containing query, optional file_id and top_k

    Returns:
        JSON string with search results including similarity scores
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
        # The ranking "auto" decides for each query whether to fuse, so prefer the method that reports
        # the score type together with the results.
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
            )
            _ranker_score_type = _fallback_score_type
        search_results = _scope_filtered_results(raw_results, args)

    search_results = _temporal_filter_search_results(context, search_results, args)[:top_k]
    await save_refreshed_documents(context)

    # An RRF score is not a cosine similarity. The label tells callers which one they receive.
    _score_type = _ranker_score_type

    results = []
    for node_id, similarity_score in search_results:
        node = context["compressor"].chunks[node_id]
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
        "tip": "Use modulate_region() with node_ids to retrieve full content",
        "score_explanation": {
            "similarity": (
                "RRF score (rank-fusion, not cosine; higher = better match)"
                if _score_type == "rrf"
                else "Semantic match to query (higher = better match)"
            ),
            "importance": "PageRank centrality in document graph (higher = more central)",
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


async def handle_get_stats(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle get_stats tool call.

    Args:
        context: Server context dict
        args: Tool arguments containing optional file_id

    Returns:
        Formatted statistics
    """
    file_id = args.get("file_id")
    scoped_file_id = _scoped_file_id(file_id, args) if file_id else None

    stats = (
        context["compressor"].get_stats(scoped_file_id)
        if scoped_file_id
        else (
            _scoped_global_stats(context, args)
            if _has_scope_args(args)
            else context["compressor"].get_stats()
        )
    )

    if file_id:
        display_stats_file_id = file_id or display_file_id(scoped_file_id)
        scope_label = _scope_label(scoped_file_id or file_id)
        scope_line = f"Scope: {scope_label}\n\n" if scope_label else ""
        result = f"""
[STATS] Document Statistics: {display_stats_file_id}

{scope_line}Total nodes: {stats['total_nodes']}
Total edges: {stats['total_edges']}
Original tokens: {stats['total_tokens']:,}
Skeleton tokens: {stats['skeleton_tokens']:,}
Compression ratio: {stats['compression_ratio']:.1f}x

Token savings: {stats['total_tokens'] - stats['skeleton_tokens']:,} ({(1 - stats['skeleton_tokens'] / stats['total_tokens']) * 100:.1f}%)

Metadata: {json.dumps(stats['metadata'], indent=2)}
"""
    else:
        scope_lines = (
            [
                (
                    f"  - {display_file_id(fid)} ({label})"
                    if (label := _scope_label(fid))
                    else f"  - {display_file_id(fid)}"
                )
                for fid in _scope_filtered_file_ids(list(context["compressor"].graphs.keys()), args)
            ]
            if _has_scope_args(args)
            else None
        )
        files_output = (
            chr(10).join(scope_lines) if scope_lines else ", ".join(stats.get("files", []))
        )
        result = f"""
[STATS] Global Statistics

Total files ingested: {stats.get('total_files', stats.get('total_documents', 0))}
Total nodes: {stats.get('total_nodes', 0)}

Files: {files_output}
"""

    return result


async def handle_list_documents(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle list_documents tool call.

    Args:
        context: Server context dict
        args: Tool arguments (none required)

    Returns:
        Formatted document inventory
    """
    logger.info("Listing all ingested documents")

    # The chunk keys cover both text and code node formats.
    file_ids = sorted(
        _scope_filtered_file_ids(list(collect_file_ids(context["compressor"].chunks.keys())), args)
    )

    if not file_ids:
        return """
[DOC] Document Inventory

No documents ingested yet.

Tip: Use ingest_context(text, file_id) to add documents.
"""

    documents = []
    for internal_file_id in sorted(file_ids):
        stats = context["compressor"].get_stats(internal_file_id)
        metadata = stats.get("metadata", {})
        visible_file_id = display_file_id(internal_file_id)

        doc_info = {
            "file_id": visible_file_id,
            "title": metadata.get("title", visible_file_id),
            "scope_label": _scope_label(internal_file_id),
            "total_nodes": stats["total_nodes"],
            "total_tokens": stats["total_tokens"],
            "skeleton_tokens": stats["skeleton_tokens"],
            "compression_ratio": stats["compression_ratio"],
            "metadata": metadata,
        }
        documents.append(doc_info)

    result_lines = ["[DOC] Document Inventory\n"]
    result_lines.append(f"Total documents: {len(documents)}\n")

    for i, doc in enumerate(documents, 1):
        result_lines.append(f"{i}. [{doc['file_id']}]")
        if doc["title"] != doc["file_id"]:
            result_lines.append(f"   Title: {doc['title']}")
        if doc["scope_label"]:
            result_lines.append(f"   Scope: {doc['scope_label']}")
        result_lines.append(f"   Nodes: {doc['total_nodes']}")
        result_lines.append(
            f"   Tokens: {doc['total_tokens']:,} → {doc['skeleton_tokens']:,} ({doc['compression_ratio']:.1f}x compression)"
        )

        if "author" in doc["metadata"]:
            result_lines.append(f"   Author: {doc['metadata']['author']}")
        if "date" in doc["metadata"]:
            result_lines.append(f"   Date: {doc['metadata']['date']}")
        if "tags" in doc["metadata"]:
            tags = ", ".join(doc["metadata"]["tags"][:3])
            result_lines.append(f"   Tags: {tags}")

        result_lines.append("")

    result_lines.append("Next steps:")
    result_lines.append("  - read_skeleton(file_id) - View compressed structure")
    result_lines.append("  - search_semantic(query) - Find relevant content")
    result_lines.append("  - get_stats(file_id) - Detailed statistics")

    return "\n".join(result_lines)


async def handle_delete_document(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle delete_document tool call.

    Args:
        context: Server context dict
        args: Tool arguments containing file_id and confirm flag

    Returns:
        Confirmation prompt, deletion summary or retryable storage error

    Raises:
        RuntimeError: If in-memory cleanup fails
    """
    file_id = args["file_id"]
    scoped_file_id = _scoped_file_id(file_id, args)
    confirm = args.get("confirm", False)

    validate_file_id(scoped_file_id, context, must_exist=True, args=args)

    if not confirm:
        return f"""
[WARN]  DELETE CONFIRMATION REQUIRED

You are about to delete document: {file_id}

This will:
  - Remove all {len(chunks_for_file(context['compressor'].chunks, scoped_file_id))} semantic nodes from memory
  - Delete persistent storage (cannot be undone)
  - Clear retrieval history for this document

To proceed, call again with confirm=true:
  delete_document(file_id="{file_id}", confirm=true)

Tip: Use list_documents() to see all available documents first
"""

    logger.info(f"Deleting document: {scoped_file_id}")

    stats = context["compressor"].get_stats(scoped_file_id)
    node_count = stats["total_nodes"]

    # Keep the in-memory document and its history available until a retry can succeed.
    persistence = context["persistence"]
    try:
        persistence_deleted = bool(persistence.delete_document(scoped_file_id))
        if persistence_deleted:
            logger.info(f"Deleted {file_id} from persistent storage")
        elif _defines(persistence, "has_persisted_document") and persistence.has_persisted_document(
            scoped_file_id
        ):
            raise OSError("Document remains in persistent storage")
        else:
            logger.warning(f"Persistent storage deletion was not confirmed for {file_id}")
    except Exception as exc:
        logger.error(f"Failed to delete {file_id} from storage: {exc}")
        return "[ERROR] DELETE failed in persistent storage. Please retry the deletion."

    # CodeCompressionAdapter exposes chunks, graphs and file_metadata as copies, so deleting
    # from them has no effect. Use delete_document_from_memory where it exists, and change
    # the dictionaries directly only on a plain SemanticCompressor.
    memory_error: Exception | None = None
    bundles_deleted = 0
    try:
        compressor = context["compressor"]
        if hasattr(compressor, "delete_document_from_memory"):
            compressor.delete_document_from_memory(scoped_file_id)
        else:
            chunks_to_delete = [k for k, _ in chunks_for_file(compressor.chunks, scoped_file_id)]
            for chunk_id in chunks_to_delete:
                del compressor.chunks[chunk_id]
            if scoped_file_id in compressor.graphs:
                del compressor.graphs[scoped_file_id]
            if scoped_file_id in compressor.file_metadata:
                del compressor.file_metadata[scoped_file_id]
            if hasattr(compressor, "purge_document_caches"):
                compressor.purge_document_caches(scoped_file_id)

        context["retrieval_history"].pop(scoped_file_id, None)
        bundles = context.get("handoff_bundle_registry") or HandoffBundleRegistry.get_registry()
        bundles_deleted = bundles.forget_document(scoped_file_id)
        with account_scope(context):
            for store in ("_temporal_graph", "_access_tracker", "_compression_replay"):
                await _call_explicit_optional_method(
                    compressor, store, "forget_document", scoped_file_id
                )

        logger.info(f"Removed {file_id} from memory ({node_count} nodes)")

    except Exception as e:
        logger.error(f"Failed to delete {file_id} from memory: {e}")
        memory_error = e

    resource_unregistered = False
    try:
        await context["resource_manager"].unregister_document_async(scoped_file_id)
        resource_unregistered = True
    except Exception as e:
        logger.warning(f"Failed to unregister {file_id} from resource manager: {e}")

    # Version history and sync metadata are removed independently: one can fail without the other.
    versions_deleted = False
    try:
        await context["version_manager"].delete_versions_async(scoped_file_id)
        versions_deleted = True
    except Exception as e:
        logger.warning(f"Failed to delete version history for {file_id}: {e}")

    sync_saved = False
    try:
        context["sync_manager"].remove_metadata(scoped_file_id)
        metadata_export = context["sync_manager"].export_metadata()
        sync_saved = bool(
            await _resolve_awaitable(
                context["persistence"].save_file_sync_metadata(metadata_export)
            )
        )
        if sync_saved:
            logger.info(f"Cleaned up file sync metadata for {file_id}")
        else:
            logger.warning(
                f"Removed sync metadata in memory for {file_id}, but persisting updated sync metadata failed"
            )
    except Exception as e:
        logger.warning(f"Failed to clean up file sync data for {file_id}: {e}")

    if memory_error is not None:
        raise RuntimeError(
            f"Failed to delete from memory: {memory_error} "
            f"(persistent storage deleted: {persistence_deleted})"
        ) from memory_error

    cleared_items = ["  -In-memory semantic graph"]
    if bundles_deleted:
        cleared_items.append(f"  -Handoff bundles: {bundles_deleted}")
    warnings = []
    if persistence_deleted:
        cleared_items.append("  -Persistent storage (ChromaDB/JSON)")
    else:
        warnings.append(
            "Warning: Persistent storage deletion was not confirmed; document may reappear on restart."
        )
    if resource_unregistered:
        cleared_items.append("  -Resource manager")
    else:
        warnings.append("Warning: Resource manager unregistration was not confirmed.")
    if versions_deleted:
        cleared_items.append("  -Version history")
    else:
        warnings.append("Warning: Version history deletion was not confirmed.")
    if sync_saved:
        cleared_items.append("  -File sync metadata")
    else:
        warnings.append("Warning: File sync metadata persistence after deletion was not confirmed.")

    storage_summary = "Cleared from:\n" + "\n".join(cleared_items)
    if warnings:
        storage_summary += "\n" + "\n".join(warnings)

    return f"""
[DELETE] Document Deleted Successfully

File ID: {file_id}
Nodes removed: {node_count}
Memory freed: ~{node_count * 2}KB (estimated)

{storage_summary}

Remaining documents: {len(collect_file_ids(context["compressor"].chunks.keys()))}
Tip: Use list_documents() to see them.
"""


async def handle_adapt_to_context_window(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle adapt_to_context_window tool call.

    Args:
        context: Server context dict
        args: Tool arguments containing file_id, available_tokens, optional max_tokens and query_priority

    Returns:
        Adapted skeleton text

    Raises:
        ValueError: If validation fails
        RuntimeError: If adaptation fails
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
            "Tip: 0.0 = low priority, 0.5 = medium, 1.0 = high priority"
        )

    logger.info(
        f"Adapting skeleton for {file_id}: {available_tokens}/{max_tokens} tokens available"
    )

    try:
        result = context["context_window_adapter"].adapt_to_context_window(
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


async def handle_multilevel_encode(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle multilevel_encode tool call.

    Args:
        context: Server context dict
        args: Tool arguments containing file_id and available_tokens

    Returns:
        Multi-level encoded skeleton

    Raises:
        ValueError: If validation fails
        RuntimeError: If encoding fails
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
        result = context["multilevel_encoder"].generate_adaptive_skeleton(
            scoped_file_id, available_tokens
        )
        return result
    except Exception as e:
        raise RuntimeError(
            f"Failed to generate multi-level encoding: {str(e)}\n"
            "Tip: Try at least 1000 available tokens."
        ) from e
