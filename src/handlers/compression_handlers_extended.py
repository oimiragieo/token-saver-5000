"""Handlers for batches, directories and code search, and for optional analysis tools."""

import asyncio
import hashlib
import inspect
import json
import os
import time
from pathlib import Path
from typing import Any

from ..batch_manager import BatchDocument, BatchResult
from .compression_handlers_common import (
    HandlerContext,
    RATE_LIMITERS,
    RateLimitExceededError,
    SmartError,
    chunks_for_file,
    display_file_id,
    extract_file_id_from_node,
    logger,
    scope_matches,
    validate_file_id,
    _scope_file_filter,
    _scope_filtered_duplicates,
    _scope_kwargs,
    _scoped_file_id,
)
from ..path_patterns import DEFAULT_EXCLUDES, find_files
from ..safe_identifier import file_id_for_path, reserved_prefix_error
from .ingest_state import (
    ingest_batch,
    replacement_capacity,
    save_document,
    save_sync_metadata,
    save_refreshed_documents,
)
from .ingest_tracking import record_ingest_history
from .token_optimization_handlers import selected_profile

DEFAULT_PATTERNS = ["*.py", "*.js", "*.ts"]


def _profile_ratio(context: HandlerContext, args: dict[str, Any]) -> float | None:
    profile = selected_profile(context, args)
    return profile.skeleton_ratio if profile else None


def _warn_if_not_persisted(response: dict[str, Any]) -> None:
    """Add a warning that names the ingested documents that could not be saved."""
    unsaved = [r["file_id"] for r in response["results"] if r["success"] and not r["persisted"]]
    if unsaved:
        response["persistence_warning"] = (
            "Some documents are in memory only, because saving them failed. "
            f"They will be lost on restart: {', '.join(unsaved)}"
        )


def _record_batch_savings(results: list[BatchResult], tool_name: str, args: dict[str, Any]) -> None:
    """Record the savings of a batch, because batches do not pass through ``handle_ingest``."""
    try:
        from .token_optimization_handlers import _get_tracker

        model = args.get("model") or None
        tracker = _get_tracker(args.get("session_id") or "default", model)
        for result in results:
            if result.success and result.result is not None:
                tracker.record(
                    tool_name=tool_name,
                    original_tokens=getattr(result.result, "total_tokens", 0),
                    compressed_tokens=getattr(result.result, "skeleton_tokens", 0),
                    model=model,
                    file_id=display_file_id(result.file_id),
                )
    except Exception as exc:
        logger.warning(f"SavingsTracker.record failed for {tool_name}: {exc}")


async def handle_batch_ingest(context: HandlerContext, args: dict[str, Any]) -> str:
    """Ingest several documents concurrently. A failed document does not stop the others.

    Args:
        context: Server context
        args: Tool arguments:
            - documents: List of {file_id, text, metadata} objects
            - max_concurrent: Number of concurrent ingestions, from 1 to 8 (default: 4)

    Returns:
        JSON string with the totals, a summary and one entry per document in ``results``. The entry
        contains ``persisted`` and ``compression_ratio`` after a success and ``error`` after a
        failure.

    Raises:
        ValueError: If an argument is invalid or the rate limit is exceeded
    """
    try:
        await RATE_LIMITERS["batch_ingest"].acquire(blocking=True)
    except RateLimitExceededError as error:
        raise ValueError(
            "Rate limit exceeded for batch ingestion. Retry in a moment.\n"
            "RATE_LIMIT_BATCH sets the number of operations per second."
        ) from error

    documents_list = args.get("documents", [])
    max_concurrent = args.get("max_concurrent", 4)

    if not documents_list:
        raise SmartError.missing_required_field("documents", "batch_ingest_documents")

    if not isinstance(documents_list, list):
        raise ValueError(
            f"documents must be a list, got {type(documents_list).__name__}\n"
            "Tip: Provide a list of objects with the fields 'file_id' and 'text'."
        )

    if not (1 <= max_concurrent <= 8):
        raise ValueError(
            f"max_concurrent must be between 1 and 8, got {max_concurrent}\n"
            "Tip: The default is 4. With 1, the documents are processed one after another."
        )

    batch_documents = []
    for i, doc in enumerate(documents_list):
        if not isinstance(doc, dict):
            raise ValueError(
                f"Document {i} must be an object, got {type(doc).__name__}\n"
                "Tip: Each document needs the fields 'file_id' and 'text'."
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
            f"{failed} documents failed. The field 'error' of each result contains the reason."
        )

    _record_batch_savings(results, "batch_ingest_documents", args)
    logger.info(response["summary"])

    return json.dumps(response, indent=2)


def _read_matching_files(
    directory: Path, path_validator: Any, args: dict[str, Any]
) -> tuple[int, int, list[BatchDocument], list[dict[str, str]]]:
    """Read up to ``max_files`` files of a directory that match the patterns.

    Files that resolve to a path outside the allowed directories are left out.

    Returns:
        (number of matching files, number of excluded files, documents, unreadable files)
    """
    included, excluded_count = find_files(
        directory,
        args.get("patterns", DEFAULT_PATTERNS),
        args.get("exclude_patterns", DEFAULT_EXCLUDES),
    )
    documents: list[BatchDocument] = []
    skipped: list[dict[str, str]] = []
    for path in included:
        if len(documents) + len(skipped) >= args.get("max_files", 50):
            break
        try:
            file_path = Path(path_validator.validate(str(path)))
        except ValueError:
            logger.warning(f"Skipping file outside the allowed directories: {path}")
            continue
        try:
            with open(file_path, encoding="utf-8", errors="replace") as f:
                text = f.read()
            try:
                file_id = file_path.relative_to(directory).as_posix()
            except ValueError:
                file_id = file_path.name
            if error := reserved_prefix_error(file_id, "The file name"):
                raise ValueError(error)
            documents.append(
                BatchDocument(
                    file_id=_scoped_file_id(file_id_for_path(file_id), args),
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


def _directory_entry(
    result: BatchResult, document: BatchDocument, persisted_ids: set[str]
) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "file_id": display_file_id(result.file_id),
        "path": document.metadata["file_path"],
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
    return entry


async def handle_ingest_directory(context: HandlerContext, args: dict[str, Any]) -> str:
    """Ingest the files of a directory that match glob patterns.

    Args:
        context: Server context with the path_validator and the compressor
        args: Tool arguments:
            - directory: Directory to scan
            - patterns: Patterns of the files to include (default: ``DEFAULT_PATTERNS``)
            - exclude_patterns: Patterns of the files to exclude (default: ``DEFAULT_EXCLUDES``)
            - max_files: Maximum number of files, up to 100 (default: 50)
            - max_concurrent: Number of concurrent ingestions, from 1 to 8 (default: 4)

    Returns:
        JSON string with the number of files found, excluded and ingested, and one entry per file

    Raises:
        ValueError: If an argument is invalid or the directory is outside the allowed directories
    """
    directory = args.get("directory", "")
    patterns = args.get("patterns", DEFAULT_PATTERNS)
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
        ) from e

    if not os.path.isdir(validated_dir):
        raise ValueError(
            f"Directory not found: {validated_dir}\n"
            "Tip: Provide the path of an existing directory."
        )

    if not (1 <= max_files <= 100):
        raise ValueError(
            f"max_files must be between 1 and 100, got {max_files}\n" "Tip: The default is 50."
        )

    if not (1 <= max_concurrent <= 8):
        raise ValueError(
            f"max_concurrent must be between 1 and 8, got {max_concurrent}\n"
            "Tip: The default is 4."
        )

    logger.info(f"Scanning directory: {validated_dir}")
    logger.info(f"Patterns: {patterns}, Excludes: {exclude_patterns}")

    included_count, excluded_count, batch_documents, skipped_files = await asyncio.to_thread(
        _read_matching_files, Path(validated_dir), path_validator, args
    )
    if not batch_documents and not skipped_files:
        return json.dumps(
            {
                "status": "no_files",
                "directory": validated_dir,
                "patterns": patterns,
                "message": "The directory contains no files that match the patterns.",
                "tip": "Check the arguments 'directory', 'patterns' and 'exclude_patterns'.",
            },
            indent=2,
        )

    if not batch_documents:
        return json.dumps(
            {
                "status": "read_failed",
                "directory": validated_dir,
                "skipped_files": skipped_files,
                "message": "None of the matching files could be read.",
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
        "results": [
            _directory_entry(result, document, persisted_ids)
            for result, document in zip(results, batch_documents, strict=True)
        ],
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

    _record_batch_savings(results, "ingest_directory", args)
    logger.info(response["summary"])

    return json.dumps(response, indent=2)


async def handle_diff_reingest(context: HandlerContext, args: dict[str, Any]) -> str:
    """Ingest a new version of a document and reuse the embeddings of unchanged chunks."""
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
        await record_ingest_history(context, scoped_file_id, text, result.skeleton, args)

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
                    "total_tokens": result.skeleton.total_tokens,
                    "skeleton_tokens": result.skeleton.skeleton_tokens,
                    "compression_ratio": result.skeleton.compression_ratio,
                    "chunks_unchanged": result.chunks_unchanged,
                    "chunks_updated": result.chunks_updated,
                    "chunks_added": result.chunks_added,
                    "chunks_removed": result.chunks_removed,
                },
            )
            logger.info(f"Registered version for diff-reingested {file_id}")
        except Exception as e:
            logger.warning(f"Failed to save version for diff-reingested {file_id}: {e}")

        payload: dict[str, Any] = {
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
                "The document is in memory only, because saving it failed. It will be lost on restart."
            )
        return json.dumps(payload, indent=2)
    except ValueError as e:
        return json.dumps({"error": str(e)}, indent=2)
    except Exception as e:
        logger.error(f"Diff re-ingestion failed: {e}")
        return json.dumps({"error": f"Diff re-ingestion failed: {e}"}, indent=2)


async def handle_find_duplicates(context: HandlerContext, args: dict[str, Any]) -> str:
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


async def handle_get_presets(context: HandlerContext, args: dict[str, Any]) -> str:
    """List the compression presets."""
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


async def handle_check_context_budget(context: HandlerContext, args: dict[str, Any]) -> str:
    """Compare the used tokens with the context window and recommend an action."""
    current_tokens = args.get("current_tokens")
    if current_tokens is None:
        return json.dumps({"error": "'current_tokens' is required"}, indent=2)
    context_limit = args.get("context_limit", 200_000)

    from ..token_threshold import check_context_budget

    result = check_context_budget(current_tokens, context_limit)
    return json.dumps(result.to_dict(), indent=2)


async def handle_prune_by_relevance(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return the nodes of a document that are most relevant to a query."""
    from ..attention_pruning import prune_by_relevance

    doc_id = args.get("doc_id", "")
    scoped_doc_id = _scoped_file_id(doc_id, args) if doc_id else ""
    query = args.get("query", "")
    keep_ratio = args.get("keep_ratio", 0.5)

    compressor = context["compressor"]
    if scoped_doc_id not in compressor.graphs:
        return json.dumps({"error": f"Document '{doc_id}' not found"})

    await asyncio.to_thread(compressor.refresh_vectors, scoped_doc_id)
    await save_refreshed_documents(context)

    # Compare the parsed file ID. A prefix test would also match "report_archive" for "report".
    node_embeddings = {}
    for nid, node in compressor.chunks.items():
        if extract_file_id_from_node(nid) == scoped_doc_id and node.embedding is not None:
            node_embeddings[nid] = node.embedding

    if not node_embeddings:
        return json.dumps({"error": "The document has no nodes with embeddings"})

    encoder = compressor.model_for_file(scoped_doc_id)
    query_emb = (await asyncio.to_thread(encoder.encode, [query]))[0]
    if any(vector.shape != query_emb.shape for vector in node_embeddings.values()):
        return json.dumps(
            {
                "error": "The stored embeddings and the query embedding have different dimensions. "
                "Re-ingest the document before pruning."
            }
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


async def handle_multi_level_skeleton(context: HandlerContext, args: dict[str, Any]) -> str:
    """Generate a skeleton at three levels: headline, summary and full."""
    from ..multi_level_skeleton import generate_multi_level_skeleton

    doc_id = args.get("doc_id", "")
    scoped_doc_id = _scoped_file_id(doc_id, args) if doc_id else ""
    compressor = context["compressor"]

    if scoped_doc_id not in compressor.graphs:
        return json.dumps({"error": f"Document '{doc_id}' not found"})

    nodes = [
        {"node_id": nid, "text": node.text, "importance": node.importance}
        for nid, node in chunks_for_file(compressor.chunks, scoped_doc_id)
    ]

    result = generate_multi_level_skeleton(nodes)
    return json.dumps(
        {
            "doc_id": doc_id,
            "levels": result,
        },
        indent=2,
    )


async def handle_evict_stale(context: HandlerContext, args: dict[str, Any]) -> str:
    """List the documents that were not accessed recently. Nothing is deleted."""
    max_age_hours = args.get("max_age_hours", 1.0)
    max_age_seconds = max_age_hours * 3600

    compressor = context["compressor"]
    tracker = getattr(compressor, "_access_tracker", None)

    if tracker is None:
        return json.dumps(
            {
                "stale_documents": [],
                "evictable": [],
                "message": "Access tracking is not enabled, so stale documents cannot be found.",
            }
        )

    scope_kw = _scope_kwargs(args)
    sources = context["sync_manager"].file_metadata
    oldest = time.time() - max_age_seconds
    stale_documents = []
    for doc_id in list(compressor.graphs):
        if not scope_matches(doc_id, **scope_kw):
            continue
        # Accesses are not kept after a restart. Then the time of the ingestion is used.
        access = tracker.get_access_info(doc_id)
        source = sources.get(doc_id)
        last_used = access["last_accessed"] if access else source.ingestion_time if source else 0.0
        if last_used < oldest:
            stale_documents.append(display_file_id(doc_id))

    return json.dumps(
        {
            "stale_documents": stale_documents,
            "evictable": stale_documents,
            "max_age_hours": max_age_hours,
        },
        indent=2,
    )


async def handle_advise_context(context: HandlerContext, args: dict[str, Any]) -> str:
    """Compare the size of the stored documents with context windows and recommend a strategy."""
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


async def handle_get_compression_insights(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return statistics of the recorded compressions."""
    from ..account_registry import account_scope

    with account_scope(context):
        compressor = context["compressor"]
        replay_log = getattr(compressor, "_compression_replay", None)

        if replay_log is None:
            return json.dumps({"insights": {}, "message": "No compressions have been recorded."})

        scope_kw = _scope_kwargs(args)
        if "scope_kw" in inspect.signature(replay_log.get_insights).parameters:
            insights = replay_log.get_insights(scope_kw=scope_kw)
        else:
            insights = replay_log.get_insights()
        return json.dumps({"insights": insights}, indent=2)


async def handle_generate_rewrite_prompt(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return a prompt that asks the language model of the client to shorten a text."""
    from ..generative_rewrite import generate_rewrite_prompt

    text = args.get("text", "")
    target_ratio = args.get("target_ratio", 0.5)
    preserve_keywords = args.get("preserve_keywords", [])

    if not text:
        doc_id = args.get("doc_id", "")
        if not doc_id:
            raise ValueError("generate_rewrite_prompt requires 'text' or 'doc_id'")
        scoped_id = _scoped_file_id(doc_id, args)
        validate_file_id(scoped_id, context, must_exist=True, args=args)
        text = "\n\n".join(
            node.text for _, node in chunks_for_file(context["compressor"].chunks, scoped_id)
        )

    prompt = generate_rewrite_prompt(text, target_ratio, preserve_keywords or None)
    return json.dumps(prompt, indent=2)


from .compression_handlers_code_flow import (  # noqa: E402, F401
    _apply_codebase_budget,
    handle_compress_codebase,
    handle_verify_code_flow_delta,
)


async def handle_search_code(context: HandlerContext, args: dict[str, Any]) -> str:
    """Search the code of a directory with tensor-grep.

    If tensor-grep is not installed, the response has the status "fallback" and no matches.
    """
    from ..tensor_grep_integration import code_search, is_available

    pattern = args.get("pattern", "")
    directory = args.get("directory", ".")

    # Without a validator the directory cannot be checked (CWE-22), so the search is refused.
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

    if not is_available():
        return json.dumps(
            {
                "status": "fallback",
                "message": "tensor-grep is not installed. Install it with: pip install tensor-grep",
                "tensor_grep_available": False,
            }
        )

    result = await asyncio.to_thread(code_search, pattern, directory)
    if result.error:
        return json.dumps(
            {
                "status": "error",
                "error": result.error,
                "message": "The search failed, so it is not known whether the pattern occurs.",
                "tensor_grep_available": result.available,
            }
        )
    return json.dumps(
        {
            "status": "success",
            "pattern": result.pattern,
            "total_matches": result.total_matches,
            "matches": result.matches[:50],
            "overflow": result.overflow,
            "tensor_grep_available": result.available,
        }
    )
