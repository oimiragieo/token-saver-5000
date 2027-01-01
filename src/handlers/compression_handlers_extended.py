"""Handlers for batches, directories and code search, and for optional analysis tools."""

from .compression_handlers_common import (
    display_file_id,
    scope_matches,
    validate_file_id,
    _scope_file_filter,
    _scope_kwargs,
    _scoped_file_id,
    _scope_filtered_duplicates,
)
from .compression_handlers_common import *  # noqa: F403, F401
from ..path_patterns import DEFAULT_EXCLUDES, find_files
from .ingest_state import (
    ingest_batch,
    replacement_capacity,
    save_document,
    save_sync_metadata,
    save_refreshed_documents,
)
from .token_optimization_handlers import selected_profile


def _profile_ratio(context: HandlerContext, args: Dict[str, Any]) -> float | None:
    profile = selected_profile(context, args)
    return profile.skeleton_ratio if profile else None


def _warn_if_not_persisted(response: Dict[str, Any]) -> None:
    """Name the ingested documents that would be gone after a restart."""
    unsaved = [r["file_id"] for r in response["results"] if r["success"] and not r["persisted"]]
    if unsaved:
        response["persistence_warning"] = (
            "Ingested in memory, but persistent storage save was not confirmed; "
            f"these may be lost on restart: {', '.join(unsaved)}"
        )


async def handle_batch_ingest(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle batch_ingest_documents tool call.

    Documents are ingested concurrently. A failed document does not stop the others.

    Args:
        context: Server context dict
        args: Tool arguments:
            - documents: List of {file_id, text, metadata} objects
            - max_concurrent: Optional max concurrent ingestions (default 4)

    Returns:
        JSON string with batch results:
        {
            "total": 10,
            "successful": 9,
            "failed": 1,
            "results": [
                {"file_id": "doc1", "success": true, "processing_time": 1.2},
                {"file_id": "doc2", "success": false, "error": "ValueError: text too short"}
            ],
            "summary": "Batch complete: 9/10 succeeded in 12.5s"
        }

    Raises:
        ValueError: If validation fails or the rate limit is exceeded
    """
    try:
        await RATE_LIMITERS["batch_ingest"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError("Rate limit exceeded for batch ingestion. Please retry in a moment.")

    from ..batch_manager import BatchDocument

    documents_list = args.get("documents", [])
    max_concurrent = args.get("max_concurrent", 4)

    if not documents_list:
        raise SmartError.missing_required_field("documents", "batch_ingest_documents")

    if not isinstance(documents_list, list):
        raise ValueError(
            f"documents must be a list, got {type(documents_list).__name__}\n"
            "Tip: Provide a list of objects with 'file_id' and 'text' fields"
        )

    if not (1 <= max_concurrent <= 8):
        raise ValueError(
            f"max_concurrent must be between 1 and 8, got {max_concurrent}\n"
            "Tip: Use 4 as a default or 1 for sequential processing"
        )

    batch_documents = []
    for i, doc in enumerate(documents_list):
        if not isinstance(doc, dict):
            raise ValueError(
                f"Document {i} must be an object, got {type(doc).__name__}\n"
                "Tip: Each document should have 'file_id' and 'text' fields"
            )

        file_id = doc.get("file_id")
        text = doc.get("text")
        metadata = doc.get("metadata", {})

        if not file_id:
            raise SmartError.missing_required_field(
                f"documents[{i}].file_id", "batch_ingest_documents"
            )

        if not isinstance(file_id, str):
            raise ValueError(
                f"documents[{i}].file_id must be a string, got {type(file_id).__name__}"
            )

        # An empty text fails on its own later and does not stop the batch.
        if text is None:
            raise SmartError.missing_required_field(
                f"documents[{i}].text", "batch_ingest_documents"
            )

        if not isinstance(text, str):
            raise ValueError(f"documents[{i}].text must be a string, got {type(text).__name__}")

        # The store is shared, so equal file IDs of two tenants need different internal IDs.
        scoped_file_id = _scoped_file_id(file_id, args)
        validate_file_id(scoped_file_id, context, must_exist=False)

        batch_documents.append(BatchDocument(file_id=scoped_file_id, text=text, metadata=metadata))

    logger.info(
        f"Starting batch ingestion: {len(batch_documents)} documents, "
        f"max_concurrent={max_concurrent}"
    )

    import time

    start_time = time.time()
    results, persisted_ids, sync_persisted = await ingest_batch(
        context,
        batch_documents,
        max_concurrent=max_concurrent,
        skeleton_ratio=_profile_ratio(context, args),
    )
    total_time = time.time() - start_time

    successful = sum(1 for r in results if r.success)
    failed = len(results) - successful

    result_list = []
    for result in results:
        entry = {
            "file_id": display_file_id(result.file_id),
            "success": result.success,
            "processing_time": round(result.processing_time, 2),
        }

        if result.success:
            entry["persisted"] = result.file_id in persisted_ids
            if result.result:
                entry["skeleton_preview"] = result.result.skeleton_text[:200] + "..."
                entry["compression_ratio"] = result.result.compression_ratio
        else:
            entry["error"] = result.error

        result_list.append(entry)

    response = {
        "total": len(results),
        "successful": successful,
        "failed": failed,
        "max_concurrent": max_concurrent,
        "total_time": round(total_time, 2),
        "avg_time_per_doc": round(total_time / len(results), 2) if results else 0.0,
        "sync_persisted": sync_persisted,
        "results": result_list,
        "summary": (
            f"Batch complete: {successful}/{len(results)} succeeded in {total_time:.1f}s "
            f"(avg {total_time/len(results):.2f}s/doc)"
        ),
    }

    _warn_if_not_persisted(response)

    if failed > 0:
        failed_ids = [display_file_id(r.file_id) for r in results if not r.success]
        response["failed_file_ids"] = failed_ids
        response["tip"] = (
            f"{failed} documents failed. Check the error message of each failed document."
        )

    # Batches do not pass through handle_ingest, so their savings are recorded here.
    try:
        from .token_optimization_handlers import _get_tracker

        _sid = args.get("session_id") or "default"
        _model = args.get("model") or None
        _tracker = _get_tracker(_sid, _model)
        for _r in results:
            if _r.success and _r.result is not None:
                _tracker.record(
                    tool_name="batch_ingest_documents",
                    original_tokens=getattr(_r.result, "total_tokens", 0),
                    compressed_tokens=getattr(_r.result, "skeleton_tokens", 0),
                    model=_model,
                    file_id=getattr(_r, "file_id", None),
                )
    except Exception as exc:
        logger.warning(f"SavingsTracker.record failed for batch_ingest: {exc}")

    logger.info(response["summary"])

    return json.dumps(response, indent=2)


async def handle_ingest_directory(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle ingest_directory tool call, which ingests the files that match glob patterns.

    Args:
        context: Server context dict with path_validator and compressor
        args: Tool arguments:
            - directory: Directory path to scan
            - patterns: Glob patterns for files to include (default: ['*.py', '*.js', '*.ts'])
            - exclude_patterns: Patterns to exclude (default: ``DEFAULT_EXCLUDES``)
            - max_files: Maximum files to ingest (default: 50, max: 100)
            - max_concurrent: Maximum concurrent ingestions (default: 4, max: 8)

    Returns:
        JSON string with directory ingestion results

    Raises:
        ValueError: If the directory is invalid or outside the allowed directories
    """
    import os
    import time
    from pathlib import Path
    from ..batch_manager import BatchDocument

    directory = args.get("directory", "")
    patterns = args.get("patterns", ["*.py", "*.js", "*.ts"])
    exclude_patterns = args.get("exclude_patterns", DEFAULT_EXCLUDES)
    max_files = args.get("max_files", 50)
    max_concurrent = args.get("max_concurrent", 4)

    if not directory:
        raise SmartError.missing_required_field("directory", "ingest_directory")

    path_validator = context["path_validator"]
    try:
        validated_dir = path_validator.validate(directory)
    except ValueError as e:
        raise ValueError(
            f"Invalid directory path: {e}\n"
            "Tip: The directory must be within the allowed directories."
        )

    if not os.path.isdir(validated_dir):
        raise ValueError(
            f"Directory not found: {validated_dir}\n" "Tip: Provide an existing directory path."
        )

    if not (1 <= max_files <= 100):
        raise ValueError(
            f"max_files must be between 1 and 100, got {max_files}\n"
            "Tip: Use smaller values for faster ingestion."
        )

    if not (1 <= max_concurrent <= 8):
        raise ValueError(
            f"max_concurrent must be between 1 and 8, got {max_concurrent}\n"
            "Tip: Use 4 as a default."
        )

    logger.info(f"Scanning directory: {validated_dir}")
    logger.info(f"Patterns: {patterns}, Excludes: {exclude_patterns}")

    dir_path = Path(validated_dir)

    def prepare_files():
        included, excluded_count = find_files(dir_path, patterns, exclude_patterns)
        documents = []
        skipped = []
        for path in included:
            if len(documents) + len(skipped) >= max_files:
                break
            try:
                file_path = Path(path_validator.validate(str(path)))
            except ValueError:
                logger.warning(f"Skipping file outside allowed directories: {path}")
                continue
            try:
                with open(file_path, "r", encoding="utf-8", errors="replace") as f:
                    text = f.read()
                try:
                    file_id = file_path.relative_to(dir_path).as_posix()
                except ValueError:
                    file_id = file_path.name
                documents.append(
                    BatchDocument(
                        file_id=_scoped_file_id(file_id, args),
                        text=text,
                        metadata={
                            "source_path": str(file_path),
                            "file_path": str(file_path),
                            "file_size": len(text),
                        },
                    )
                )
            except Exception as e:
                logger.warning(f"Failed to read {file_path}: {e}")
                skipped.append({"path": str(file_path), "error": str(e)})
        return len(included), excluded_count, documents, skipped

    included_count, excluded_count, batch_documents, skipped_files = await asyncio.to_thread(
        prepare_files
    )
    if not batch_documents and not skipped_files:
        return json.dumps(
            {
                "status": "no_files",
                "directory": validated_dir,
                "patterns": patterns,
                "message": "No matching files found in directory.",
                "tip": "Try different patterns or check the directory path.",
            },
            indent=2,
        )

    if not batch_documents:
        return json.dumps(
            {
                "status": "read_failed",
                "directory": validated_dir,
                "skipped_files": skipped_files,
                "message": "Could not read any files.",
            },
            indent=2,
        )

    logger.info(
        f"Starting directory ingestion: {len(batch_documents)} files, "
        f"max_concurrent={max_concurrent}"
    )

    start_time = time.time()
    results, persisted_ids, sync_persisted = await ingest_batch(
        context,
        batch_documents,
        max_concurrent=max_concurrent,
        file_paths=[document.metadata["file_path"] for document in batch_documents],
        skeleton_ratio=_profile_ratio(context, args),
    )
    total_time = time.time() - start_time

    successful = sum(1 for r in results if r.success)
    failed = len(results) - successful

    result_list = []
    for result in results:
        display_id = display_file_id(result.file_id)
        entry = {
            "file_id": display_id,
            "success": result.success,
            "processing_time": round(result.processing_time, 2),
        }

        if result.success:
            entry["persisted"] = result.file_id in persisted_ids
            if result.result:
                entry["compression_ratio"] = result.result.compression_ratio
                entry["node_count"] = result.result.total_nodes
        else:
            entry["error"] = result.error

        result_list.append(entry)

    response = {
        "status": "complete",
        "directory": validated_dir,
        "patterns": patterns,
        "total_files_found": included_count + excluded_count,
        "files_after_exclusion": included_count,
        "files_ingested": len(batch_documents),
        "successful": successful,
        "failed": failed,
        "skipped_read_errors": len(skipped_files),
        "total_time": round(total_time, 2),
        "avg_time_per_file": round(total_time / len(results), 2) if results else 0.0,
        "sync_persisted": sync_persisted,
        "results": result_list,
        "summary": (
            f"Directory ingestion complete: {successful}/{len(batch_documents)} files "
            f"succeeded in {total_time:.1f}s"
        ),
    }

    _warn_if_not_persisted(response)

    if skipped_files:
        response["skipped_files"] = skipped_files

    if failed > 0:
        failed_ids = [display_file_id(r.file_id) for r in results if not r.success]
        response["failed_file_ids"] = failed_ids

    # Batches do not pass through handle_ingest, so their savings are recorded here.
    try:
        from .token_optimization_handlers import _get_tracker

        _sid = args.get("session_id") or "default"
        _model = args.get("model") or None
        _tracker = _get_tracker(_sid, _model)
        for _r in results:
            if _r.success and _r.result is not None:
                _tracker.record(
                    tool_name="ingest_directory",
                    original_tokens=getattr(_r.result, "total_tokens", 0),
                    compressed_tokens=getattr(_r.result, "skeleton_tokens", 0),
                    model=_model,
                    file_id=getattr(_r, "file_id", None),
                )
    except Exception as exc:
        logger.warning(f"SavingsTracker.record failed for ingest_directory: {exc}")

    logger.info(response["summary"])

    return json.dumps(response, indent=2)


async def handle_diff_reingest(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Ingest a new version of a document and keep the embeddings of unchanged chunks."""
    file_id = args.get("file_id")
    text = args.get("text")

    if not file_id or not text:
        return json.dumps({"error": "Both 'file_id' and 'text' are required"}, indent=2)

    scoped_file_id = _scoped_file_id(file_id, args)
    try:
        compressor = context["compressor"]
        async with replacement_capacity(context, scoped_file_id, text):
            result = await compressor.diff_reingest_async(scoped_file_id, text)
        doc_persisted = await save_document(context, scoped_file_id)

        try:
            sync_manager = context["sync_manager"]
            source = sync_manager.file_metadata.get(scoped_file_id)
            file_path = source.file_path if source else None
            sync_manager.register_file(scoped_file_id, file_path, text)
            await save_sync_metadata(context)
            checksum = hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()
            await context["version_manager"].add_version_async(
                doc_id=scoped_file_id,
                content=text,
                checksum=checksum,
                file_path=file_path,
                metadata={},
                compression_stats={
                    "chunks_unchanged": result.chunks_unchanged,
                    "chunks_updated": result.chunks_updated,
                    "chunks_added": result.chunks_added,
                    "chunks_removed": result.chunks_removed,
                },
            )
            logger.info(f"Registered version for diff-reingested {file_id}")
        except Exception as e:
            logger.warning(f"Failed to save version for diff-reingested {file_id}: {e}")

        payload: Dict[str, Any] = {
            "status": "success",
            "file_id": file_id,
            "persisted": doc_persisted,
            "chunks_unchanged": result.chunks_unchanged,
            "chunks_updated": result.chunks_updated,
            "chunks_added": result.chunks_added,
            "chunks_removed": result.chunks_removed,
            "message": (
                f"Diff re-ingestion complete: {result.chunks_unchanged} unchanged, "
                f"{result.chunks_updated} updated, {result.chunks_added} added, "
                f"{result.chunks_removed} removed"
            ),
        }
        if not doc_persisted:
            payload["persistence_warning"] = (
                "Diff-reingested document is active in memory, but persistent storage save was not confirmed."
            )
        return json.dumps(payload, indent=2)
    except ValueError as e:
        return json.dumps({"error": str(e)}, indent=2)
    except Exception as e:
        logger.error(f"Diff re-ingestion failed: {e}")
        return json.dumps({"error": f"Diff re-ingestion failed: {e}"}, indent=2)


async def handle_find_duplicates(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Find near-duplicate chunks across different documents."""
    threshold = args.get("threshold", 0.9)
    timeout_seconds = args.get("timeout_seconds", 30.0)

    try:
        compressor = context["compressor"]
        duplicates = await asyncio.to_thread(
            compressor.find_duplicates,
            threshold=threshold,
            timeout_seconds=timeout_seconds,
            file_filter=_scope_file_filter(args),
        )
        duplicates = _scope_filtered_duplicates(duplicates, args)
        await save_refreshed_documents(context)
        return json.dumps(
            {
                "status": "success",
                "duplicate_count": len(duplicates),
                "threshold": threshold,
                "duplicates": duplicates[:50],
                "message": f"Found {len(duplicates)} duplicate pairs above {threshold} similarity",
            },
            indent=2,
        )
    except Exception as e:
        logger.error(f"Duplicate detection failed: {e}")
        return json.dumps({"error": f"Duplicate detection failed: {e}"}, indent=2)


async def handle_get_presets(context: HandlerContext, args: Dict[str, Any]) -> str:
    """List available compression presets."""
    from ..compression_presets import list_presets

    presets = list_presets()
    return json.dumps(
        {
            "status": "success",
            "presets": [p.to_dict() for p in presets],
            "message": f"{len(presets)} compression presets available",
        },
        indent=2,
    )


async def handle_check_context_budget(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Check context budget usage and recommend compression action."""
    current_tokens = args.get("current_tokens")
    if current_tokens is None:
        return json.dumps({"error": "'current_tokens' is required"}, indent=2)
    context_limit = args.get("context_limit", 200_000)

    from ..token_threshold import check_context_budget

    result = check_context_budget(current_tokens, context_limit)
    return json.dumps(result.to_dict(), indent=2)


async def handle_prune_by_relevance(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Return the nodes of a document that are most relevant to a query."""
    from ..attention_pruning import prune_by_relevance

    doc_id = args.get("doc_id", "")
    scoped_doc_id = _scoped_file_id(doc_id, args) if doc_id else ""
    query = args.get("query", "")
    keep_ratio = args.get("keep_ratio", 0.5)

    compressor = context["compressor"]
    if scoped_doc_id not in compressor.graphs:
        return json.dumps({"error": f"Document '{doc_id}' not found"})

    # Compare the parsed file ID. A prefix test would also match "report_archive" for "report".
    node_embeddings = {}
    for nid, node in compressor.chunks.items():
        if extract_file_id_from_node(nid) == scoped_doc_id and node.embedding is not None:
            node_embeddings[nid] = node.embedding

    if not node_embeddings:
        return json.dumps({"error": "No nodes found for document"})

    encoder = compressor.model_for_file(scoped_doc_id)
    query_emb = (await asyncio.to_thread(encoder.encode, [query]))[0]
    if any(vector.shape != query_emb.shape for vector in node_embeddings.values()):
        return json.dumps(
            {"error": "Vector dimensions changed. Re-ingest the document before pruning."}
        )

    kept_ids = prune_by_relevance(node_embeddings, query_emb, keep_ratio)

    return json.dumps(
        {
            "doc_id": doc_id,
            "total_nodes": len(node_embeddings),
            "kept_nodes": len(kept_ids),
            "kept_node_ids": kept_ids,
            "compression_ratio": round(len(kept_ids) / len(node_embeddings), 3),
        },
        indent=2,
    )


async def handle_multi_level_skeleton(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Generate a skeleton at three levels: headline, summary and full."""
    from ..multi_level_skeleton import generate_multi_level_skeleton

    doc_id = args.get("doc_id", "")
    scoped_doc_id = _scoped_file_id(doc_id, args) if doc_id else ""
    compressor = context["compressor"]

    if scoped_doc_id not in compressor.graphs:
        return json.dumps({"error": f"Document '{doc_id}' not found"})

    nodes = []
    for nid, node in compressor.chunks.items():
        if extract_file_id_from_node(nid) == scoped_doc_id:
            nodes.append(
                {
                    "node_id": nid,
                    "text": node.text,
                    "importance": node.importance,
                }
            )

    result = generate_multi_level_skeleton(nodes)
    return json.dumps(
        {
            "doc_id": doc_id,
            "levels": result,
        },
        indent=2,
    )


async def handle_evict_stale(context: HandlerContext, args: Dict[str, Any]) -> str:
    """List the documents that were not accessed recently. Nothing is deleted."""
    max_age_hours = args.get("max_age_hours", 1.0)
    max_age_seconds = max_age_hours * 3600

    compressor = context["compressor"]
    tracker = getattr(compressor, "_access_tracker", None)

    if tracker is None:
        return json.dumps(
            {
                "evicted": [],
                "message": "Access tracking not enabled. Access documents first.",
            }
        )

    scope_kw = _scope_kwargs(args)
    scoped_stale_ids = [
        doc_id
        for doc_id in tracker.find_stale(max_age_seconds=max_age_seconds)
        if scope_matches(doc_id, **scope_kw)
    ]

    stale_documents = [display_file_id(doc_id) for doc_id in scoped_stale_ids]
    evicted = [
        display_file_id(doc_id) for doc_id in scoped_stale_ids if doc_id in compressor.graphs
    ]

    return json.dumps(
        {
            "stale_documents": stale_documents,
            "evictable": evicted,
            "max_age_hours": max_age_hours,
        },
        indent=2,
    )


async def handle_advise_context(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Analyze the stored documents and recommend a strategy."""
    from ..context_advisor import advise_context

    compressor = context["compressor"]
    scope_kw = _scope_kwargs(args)
    scoped_graphs = [
        (file_id, graph)
        for file_id, graph in compressor.graphs.items()
        if scope_matches(file_id, **scope_kw)
    ]

    doc_stats = []
    for file_id, graph in scoped_graphs:
        total_tokens = sum(
            compressor.chunks[nid].metadata.get("tokens", 0)
            for nid in graph.nodes
            if nid in compressor.chunks
        )
        avg_importance = 0.0
        if graph.nodes:
            avg_importance = sum(
                compressor.chunks[nid].importance for nid in graph.nodes if nid in compressor.chunks
            ) / len(graph.nodes)

        doc_stats.append(
            {
                "doc_id": display_file_id(file_id),
                "tokens": total_tokens,
                "importance": round(avg_importance, 3),
            }
        )

    advice = advise_context(doc_stats)
    if args.get("explain"):
        from dataclasses import asdict

        from ..compression_advisor import CompressionAdvisor

        combined_text = " ".join(
            compressor.chunks[nid].text
            for _file_id, graph in scoped_graphs
            for nid in graph.nodes
            if nid in compressor.chunks
        )
        profile = args.get("model", "anthropic_sonnet_4_6")
        expected_hit_rate = float(args.get("expected_hit_rate", 0.5))
        trace = CompressionAdvisor().advise_with_cache_economics(
            combined_text,
            profile=profile,
            expected_hit_rate=expected_hit_rate,
        )
        advice["explain_analyze_trace"] = asdict(trace)
    return json.dumps(advice, indent=2)


async def handle_get_compression_insights(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Return statistics of earlier compressions."""
    from ..account_registry import account_scope

    with account_scope(context):
        compressor = context["compressor"]
        replay_log = getattr(compressor, "_compression_replay", None)

        if replay_log is None:
            return json.dumps({"insights": {}, "message": "No compression history recorded yet."})

        scope_kw = _scope_kwargs(args)
        if "scope_kw" in inspect.signature(replay_log.get_insights).parameters:
            insights = replay_log.get_insights(scope_kw=scope_kw)
        else:
            insights = replay_log.get_insights()
        return json.dumps({"insights": insights}, indent=2)


async def handle_generate_rewrite_prompt(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Generate a prompt with which the client's language model can compress a text."""
    from ..generative_rewrite import generate_rewrite_prompt

    text = args.get("text", "")
    target_ratio = args.get("target_ratio", 0.5)
    preserve_keywords = args.get("preserve_keywords", [])

    if not text:
        doc_id = args.get("doc_id", "")
        compressor = context["compressor"]
        scope_kw = _scope_kwargs(args)
        scoped_id = _scoped_file_id(doc_id, args) if doc_id else ""
        if scoped_id and scope_matches(scoped_id, **scope_kw) and scoped_id in compressor.graphs:
            text = " ".join(
                compressor.chunks[nid].text
                for nid in compressor.graphs[scoped_id].nodes
                if nid in compressor.chunks
            )

    prompt = generate_rewrite_prompt(text, target_ratio, preserve_keywords or None)
    return json.dumps(prompt, indent=2)


from .compression_handlers_code_flow import (  # noqa: E402, F401
    _apply_codebase_budget,
    handle_compress_codebase,
    handle_verify_code_flow_delta,
)


async def handle_search_code(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Handle search_code tool call, which searches code with tensor-grep.

    Without tensor-grep, the response has the status "fallback" and no matches.
    """
    from ..tensor_grep_integration import code_search, is_available

    pattern = args.get("pattern", "")
    directory = args.get("directory", ".")

    # Without a validator the directory cannot be checked (CWE-22), so the search is refused.
    path_validator = context.get("path_validator")
    if path_validator is None:
        logger.error("path_validator absent from context; refusing to run unconfined (CWE-22)")
        return json.dumps(
            {
                "status": "error",
                "error": "path_validator missing from server context",
                "message": "The directory cannot be checked without a path validator, "
                "so the search was refused.",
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

    if not is_available():
        return json.dumps(
            {
                "status": "fallback",
                "message": "tensor-grep is not installed. Install it with: pip install tensor-grep",
                "tensor_grep_available": False,
            }
        )

    result = code_search(pattern, directory)
    return json.dumps(
        {
            "status": "success",
            "pattern": result.pattern,
            "total_matches": result.total_matches,
            "matches": result.matches[:50],
            "tensor_grep_available": result.available,
        }
    )
