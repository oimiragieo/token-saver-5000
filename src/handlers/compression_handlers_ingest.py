"""Handlers that ingest, list and delete documents."""

import json
from typing import Any, Dict

from ..account_registry import account_scope
from ..structured_bundles import HandoffBundleRegistry
from .compression_handlers_common import (
    CompressionAdvisor,
    HandlerContext,
    MAX_TEXT_LENGTH_BYTES,
    RATE_LIMITERS,
    RateLimitExceededError,
    URLFetchError,
    chunks_for_file,
    classify_estimate_accuracy,
    collect_file_ids,
    compute_adaptive_ratio,
    display_file_id,
    fetch_url,
    logger,
    run_read_skeleton_pipeline,
    validate_file_id,
    _SMALL_INPUT_TOKEN_THRESHOLD,
    _call_explicit_optional_method,
    _has_scope_args,
    _resolve_awaitable,
    _resolve_chunking_strategy,
    _scope_filtered_file_ids,
    _scope_label,
    _scoped_file_id,
    _scoped_global_stats,
)
from .compression_handlers_fidelity import handle_recommend_fidelity as handle_recommend_fidelity
from .token_optimization_handlers import selected_profile
from .ingest_state import (
    _defines,
    commit_capacity,
    record_source,
    release_capacity,
    reserve_capacity,
    save_document,
    save_sync_metadata,
)


from .ingest_tracking import record_ingest_history, record_ingest_savings


async def _ingest_source(args: Dict[str, Any]) -> tuple[str, str | None]:
    """Return the text to ingest, and the URL if the text was fetched from one."""
    text: str | None = args.get("text")
    file_url: str | None = args.get("file_url")

    if text is not None and file_url is not None:
        raise ValueError(
            "'text' and 'file_url' are mutually exclusive.\n"
            "Tip: Use 'text' for the content itself or 'file_url' for the HTTPS URL of a file."
        )
    if file_url is not None:
        try:
            text = await fetch_url(file_url)
        except URLFetchError as exc:
            raise ValueError(
                f"Failed to fetch file_url '{file_url}': {exc}\nError code: {exc.code}"
            ) from exc
        logger.info(f"Fetched {len(text):,} characters from {file_url}")
    if text is None:
        raise ValueError(
            "Either 'text' or 'file_url' is required.\n"
            "Tip: Use 'text' for the content itself or 'file_url' for the HTTPS URL of a file."
        )
    return text, file_url


def _requested_ratio(context: HandlerContext, args: Dict[str, Any]) -> Any:
    """Return the ratio from the arguments or from the profile of the session."""
    ratio = args.get("skeleton_ratio")
    if ratio is None:
        profile = selected_profile(context, args)
        return profile.skeleton_ratio if profile is not None else None
    is_number = isinstance(ratio, (int, float)) and not isinstance(ratio, bool)
    if ratio != "auto" and not (is_number and 0.0 < ratio <= 1.0):
        raise ValueError(
            f"Invalid skeleton_ratio: {ratio!r}\n"
            "Tip: skeleton_ratio must be 'auto' or a number above 0.0 and up to 1.0."
        )
    return ratio


def _check_text_size(text: str) -> None:
    text_bytes = len(text.encode("utf-8"))
    if text_bytes > MAX_TEXT_LENGTH_BYTES:
        raise ValueError(
            f"Text content too large: {text_bytes:,} bytes (max: {MAX_TEXT_LENGTH_BYTES:,})\n"
            "Tip: Split the document, or raise MAX_TEXT_LENGTH_BYTES on the server."
        )


def _validated_source_path(context: HandlerContext, file_path: str) -> str:
    """Return the resolved path. Raise ValueError if it is outside the allowed directories (CWE-22)."""
    try:
        return context["path_validator"].validate(file_path)
    except ValueError as e:
        raise ValueError(
            f"Invalid file_path: {str(e)}\nTip: File paths must be within the allowed directories."
        ) from e


def _check_text_content(text: str) -> None:
    if not text.strip():
        raise ValueError("text cannot be empty\n" "Tip: Provide at least 20 characters.")
    if len(text) < 20:
        raise ValueError(
            f"text is too short ({len(text)} characters)\n" "Tip: Provide at least 20 characters."
        )


def _estimate_for_response(estimate: Any, actual_ratio: float) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "estimated_ratio": estimate.compression_ratio,
        "accuracy": classify_estimate_accuracy(
            actual=actual_ratio, estimated=estimate.compression_ratio
        ),
    }
    # The type checks keep the response serializable when the advisor omits a field.
    for name, kind in (("estimated_compressed", int), ("confidence", str), ("reasoning", str)):
        value = getattr(estimate, name, None)
        if isinstance(value, kind):
            result[name] = value
    return result


def _ingest_response(
    file_id: str,
    skeleton: Any,
    estimate: Any,
    chunking_strategy_used: str,
    *,
    persisted: bool,
    sync_persisted: bool,
) -> Dict[str, Any]:
    """Return the fields that every successful ingestion reports."""
    savings_percent = (
        round((1 - skeleton.skeleton_tokens / skeleton.total_tokens) * 100, 1)
        if skeleton.total_tokens > 0
        else 0.0
    )
    note = None
    if savings_percent <= 0.0 and 0 < skeleton.total_tokens < _SMALL_INPUT_TOKEN_THRESHOLD:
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
        "token_savings_percent": savings_percent,
        "estimate": _estimate_for_response(estimate, skeleton.compression_ratio),
        "note": note,
        "persisted": persisted,
        "sync_persisted": sync_persisted,
        "chunking_strategy_used": chunking_strategy_used,
        "message": f"Document ingested with {skeleton.total_nodes} semantic nodes",
    }
    if not persisted:
        response["persistence_warning"] = (
            "The document is in memory only, because saving it failed. It will be lost on restart."
        )
    if not sync_persisted:
        response["sync_warning"] = (
            "The document was ingested, but saving its file sync metadata failed."
        )
    return response


def _query_skeleton(
    compressor: Any, scoped_file_id: str, args: Dict[str, Any]
) -> Dict[str, Any] | None:
    """Return a skeleton for the ``query`` of ``ingest_context``, or None if it fails."""
    try:
        payload = run_read_skeleton_pipeline(
            compressor=compressor,
            file_id=scoped_file_id,
            selection_mode="query_guided",
            query=args["query"],
            top_k=args.get("top_k", 5),
            min_similarity=args.get("min_similarity"),
        )
        # SkeletonResponse is not JSON serializable, so copy its scalar fields.
        skeleton = payload["final_skeleton"]
        return {
            "total_nodes": skeleton.total_nodes,
            "total_tokens": skeleton.total_tokens,
            "skeleton_tokens": skeleton.skeleton_tokens,
            "compression_ratio": skeleton.compression_ratio,
            "skeleton_text": skeleton.skeleton_text,
            "node_map": skeleton.node_map,
            "selection_mode_resolved": payload.get(
                "selection_mode_resolved", payload["final_stage"]
            ),
            "evidence": payload.get("evidence"),
            "pipeline": {
                "final_stage": payload["final_stage"],
                "stage_count": payload["stage_count"],
                "stages": payload["stages"],
            },
        }
    except Exception as exc:
        logger.warning(f"Inline query failed for '{args['file_id']}': {exc}")
        return None


async def handle_ingest(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Ingest a document, save it and return its compression statistics.

    A failure to save the document does not fail the call. The response then contains
    ``persistence_warning``.

    Args:
        context: Server context
        args: Tool arguments ``file_id``, either ``text`` or ``file_url``, and optionally
            ``file_path``, ``metadata``, ``skeleton_ratio``, ``chunking_strategy`` and ``query``

    Raises:
        ValueError: If an argument is invalid or a limit is exceeded
        RuntimeError: If the ingestion fails
    """
    try:
        await RATE_LIMITERS["ingest"].acquire(blocking=True)
    except RateLimitExceededError:
        raise ValueError(
            "Rate limit exceeded for document ingestion. Retry in a moment.\n"
            "RATE_LIMIT_INGEST sets the number of operations per second."
        )

    text, source_url = await _ingest_source(args)
    file_id = args["file_id"]
    file_path = args.get("file_path")
    metadata = args.get("metadata")
    scoped_file_id = _scoped_file_id(file_id, args)

    skeleton_ratio = _requested_ratio(context, args)
    _check_text_size(text)
    if file_path:
        file_path = _validated_source_path(context, file_path)
    _check_text_content(text)
    validate_file_id(scoped_file_id, context, must_exist=False)

    logger.info(f"Ingesting document: {scoped_file_id} ({len(text)} characters)")

    # Estimate with the ratio that the engine will use.
    estimate = CompressionAdvisor().estimate_compression(
        text,
        skeleton_ratio=(
            compute_adaptive_ratio(len(text.split()))
            if skeleton_ratio in (None, "auto")
            else skeleton_ratio
        ),
    )

    # Reserve capacity before the ingestion, so that parallel calls cannot exceed the limits.
    reservation_token = await reserve_capacity(context, scoped_file_id, text)
    try:
        chunking_strategy, chunking_strategy_used = _resolve_chunking_strategy(args, text)
        # ingest_file_async also generates the baseline skeleton for cache_stable_prefix,
        # so the ratio of this document must be set first.
        context["compressor"].set_file_skeleton_ratio(scoped_file_id, skeleton_ratio)
        skeleton = await context["compressor"].ingest_file_async(
            text, scoped_file_id, metadata, chunking_strategy=chunking_strategy
        )
        await commit_capacity(context, reservation_token, scoped_file_id, text)
    except BaseException as e:
        await release_capacity(context, reservation_token)
        if not isinstance(e, Exception):  # A cancelled request is not a failed ingestion.
            raise
        raise RuntimeError(
            f"Failed to ingest document: {str(e)}\n" "Tip: The server log contains the details."
        ) from e

    doc_persisted = await save_document(context, scoped_file_id)
    await record_source(
        context, scoped_file_id, text, skeleton, file_path=file_path, metadata=metadata
    )
    sync_persisted = await save_sync_metadata(context)
    context["retrieval_history"][scoped_file_id] = []

    response = _ingest_response(
        file_id,
        skeleton,
        estimate,
        chunking_strategy_used,
        persisted=doc_persisted,
        sync_persisted=sync_persisted,
    )
    response["cost_savings"] = record_ingest_savings(skeleton, args)
    fidelity_score = await record_ingest_history(context, scoped_file_id, text, skeleton, args)
    if fidelity_score is not None:
        response["fidelity_score"] = fidelity_score

    if file_path:
        response["file_sync_enabled"] = True
        response["file_path"] = file_path
        response["version"] = 1
    if source_url is not None:
        response["source_url"] = source_url
    if args.get("query") and skeleton.total_nodes >= 3:
        response["query_skeleton"] = _query_skeleton(context["compressor"], scoped_file_id, args)

    return json.dumps(response, indent=2)


async def handle_get_stats(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Report the statistics of one document, or the totals if ``file_id`` is not set."""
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

Token savings: {stats['total_tokens'] - stats['skeleton_tokens']:,} ({(1 - stats['skeleton_tokens'] / max(1, stats['total_tokens'])) * 100:.1f}%)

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
    """List the documents in the scope of the caller with their size and compression ratio."""
    logger.info("Listing the ingested documents")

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
    result_lines.append("  - read_skeleton(file_id) returns the compressed structure.")
    result_lines.append("  - search_semantic(query) finds relevant content.")
    result_lines.append("  - get_stats(file_id) returns detailed statistics.")

    return "\n".join(result_lines)


async def handle_delete_document(context: HandlerContext, args: Dict[str, Any]) -> str:
    """Delete a document from storage and memory, or ask for confirmation.

    Args:
        context: Server context
        args: Tool arguments ``file_id`` and ``confirm``

    Returns:
        A request for confirmation if ``confirm`` is not set, a summary of the deletion, or an
        error message if the saved document could not be deleted. After such an error the document
        stays in memory, so that the deletion can be repeated.

    Raises:
        ValueError: If the document does not exist
        RuntimeError: If the document could not be removed from memory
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
  - Delete the saved document, its version history and its handoff bundles
  - Clear the retrieval history of this document

The deletion cannot be undone.

To proceed, call again with confirm=true:
  delete_document(file_id="{file_id}", confirm=true)

Tip: Use list_documents() to see all documents.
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
            logger.warning(f"No saved copy of {file_id} was deleted from persistent storage")
    except Exception as exc:
        logger.error(f"Failed to delete {file_id} from storage: {exc}")
        return "[ERROR] DELETE failed in persistent storage. Retry the deletion."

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
                f"Removed the sync metadata of {file_id} in memory, but saving the change failed"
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
            "Warning: Persistent storage deletion was not confirmed. The document may reappear after a restart."
        )
    if resource_unregistered:
        cleared_items.append("  -Resource manager")
    else:
        warnings.append("Warning: Removal from the resource manager was not confirmed.")
    if versions_deleted:
        cleared_items.append("  -Version history")
    else:
        warnings.append("Warning: Version history deletion was not confirmed.")
    if sync_saved:
        cleared_items.append("  -File sync metadata")
    else:
        warnings.append("Warning: File sync metadata deletion was not confirmed.")

    storage_summary = "Cleared from:\n" + "\n".join(cleared_items)
    # The number of documents in other scopes is not the business of the caller.
    remaining = _scope_filtered_file_ids(
        list(collect_file_ids(context["compressor"].chunks.keys())), args
    )
    if warnings:
        storage_summary += "\n" + "\n".join(warnings)

    return f"""
[DELETE] Document Deleted Successfully

File ID: {file_id}
Nodes removed: {node_count}

{storage_summary}

Remaining documents: {len(remaining)}
Tip: Use list_documents() to see them.
"""
