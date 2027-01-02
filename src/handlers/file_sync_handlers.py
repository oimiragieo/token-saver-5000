"""Handlers for file synchronization and version history.

- check_file_sync: compare the cached document with its source file
- diff_cached_file: show the differences between the cached version and the file
- refresh_document: ingest the source file again
- get_version_history: list the stored versions of a document
"""

import hashlib
import json
import logging
from datetime import datetime
from typing import Any

from ..identity_scope import compose_scoped_file_id
from ..types import HandlerContext
from .ingest_state import replacement_capacity, save_document, save_sync_metadata
from .ingest_tracking import record_ingest_history

logger = logging.getLogger("semantic-modulator")


def _scope_kwargs(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "workspace_id": args.get("workspace_id"),
        "user_id": args.get("user_id"),
        "agent_id": args.get("agent_id"),
        "session_id": args.get("session_id"),
    }


async def handle_check_file_sync(context: HandlerContext, args: dict[str, Any]) -> str:
    """Compare the cached document with its source file by modification time and checksum.

    The result is JSON.

    Raises:
        ValueError: If the document does not exist or has no file tracking data
    """
    file_id = args["file_id"]
    scoped_file_id = compose_scoped_file_id(file_id, **_scope_kwargs(args))
    sync_manager = context["sync_manager"]

    if scoped_file_id not in sync_manager.file_metadata:
        raise ValueError(
            f"Document '{file_id}' not found in the file tracking data. "
            "Check the document ID or ingest the document again"
        )

    logger.info(f"Checking file sync for: {scoped_file_id}")

    status = sync_manager.check_file_sync(scoped_file_id)

    response = {"file_id": file_id, "in_sync": status["in_sync"], "reason": status["reason"]}

    if "file_path" in status:
        response["file_path"] = status["file_path"]

    if "cached_checksum" in status:
        response["cached_checksum"] = status["cached_checksum"]

    if "current_checksum" in status:
        response["current_checksum"] = status["current_checksum"]

    if status.get("cached_mtime") is not None:
        response["cached_mtime"] = status["cached_mtime"]
        response["cached_time"] = datetime.fromtimestamp(status["cached_mtime"]).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    if "current_mtime" in status:
        response["current_mtime"] = status["current_mtime"]
        response["current_time"] = datetime.fromtimestamp(status["current_mtime"]).strftime(
            "%Y-%m-%d %H:%M:%S"
        )

    if args.get("diff_on_reread") and status.get("has_source_file"):
        metadata = sync_manager.file_metadata.get(scoped_file_id)
        file_path = status.get("file_path") or (metadata.file_path if metadata else None)
        if file_path:
            read_path = file_path
            path_validator = context.get("path_validator")
            if path_validator is not None:
                read_path = path_validator.validate(read_path)
            with open(read_path, encoding="utf-8", errors="replace", newline="") as f:
                content = f.read()
            response["reread"] = sync_manager.track_or_diff_reread(
                session_id=scoped_file_id,  # Differs for each account and session.
                file_path=file_path,
                content=content,
                force_full=bool(args.get("force_full", False)),
            )

    return json.dumps(response, indent=2)


async def handle_diff_cached_file(context: HandlerContext, args: dict[str, Any]) -> str:
    """Return the differences between the cached version and the source file.

    ``context_lines`` is the number of unchanged lines around each change, 3 by default. The result
    is a unified diff or an error message.
    """
    file_id = args["file_id"]
    scoped_file_id = compose_scoped_file_id(file_id, **_scope_kwargs(args))
    context_lines = args.get("context_lines", 3)
    sync_manager = context["sync_manager"]
    version_manager = context["version_manager"]

    if scoped_file_id not in sync_manager.file_metadata:
        return (
            f"[ERROR] Cannot diff '{file_id}'\n"
            f"\n"
            f"File sync not enabled for this document (no source file registered).\n"
            f"\n"
            f"Tip: Ingest the document again with file_path:\n"
            f'  ingest_context(text=..., file_id="{file_id}", file_path="/path/to/file")'
        )

    logger.info(f"Generating diff for: {scoped_file_id}")

    diff = await version_manager.diff_with_current_file_async(
        scoped_file_id, context_lines=context_lines
    )

    if not diff:
        return f"[ERROR] Unexpected error generating diff for '{file_id}'"

    return diff


async def handle_refresh_document(context: HandlerContext, args: dict[str, Any]) -> str:
    """Ingest the source file of a document again and store the result as a new version.

    The result is a confirmation with the new token counts, or an error message.
    """
    file_id = args["file_id"]
    scoped_file_id = compose_scoped_file_id(file_id, **_scope_kwargs(args))
    sync_manager = context["sync_manager"]
    version_manager = context["version_manager"]
    compressor = context["compressor"]

    if scoped_file_id not in compressor.graphs:
        raise ValueError(f"Document '{file_id}' not found")

    if scoped_file_id not in sync_manager.file_metadata:
        return (
            f"[ERROR] Cannot refresh '{file_id}'\n"
            f"\n"
            f"File sync not enabled for this document (no source file registered).\n"
            f"\n"
            f"Tip: Ingest the document again with file_path:\n"
            f'  ingest_context(text=..., file_id="{file_id}", file_path="/path/to/file")'
        )

    metadata = sync_manager.file_metadata[scoped_file_id]

    if not metadata.file_path:
        return f"[ERROR] Document '{file_id}' has no source file. Ingest it again with file_path"

    logger.info(f"Refreshing document {scoped_file_id} from {metadata.file_path}")

    read_path = metadata.file_path
    path_validator = context.get("path_validator")
    if path_validator is not None:
        try:
            read_path = path_validator.validate(read_path)
        except ValueError as exc:
            return (
                f"[ERROR] Invalid source file path\n"
                f"\n"
                f"Path: {metadata.file_path}\n"
                f"Error: {str(exc)}\n"
                f"\n"
                f"Tip: Ingest the document again with a path inside an allowed directory."
            )

    try:
        with open(read_path, encoding="utf-8") as f:
            content = f.read()
    except Exception as e:
        return (
            f"[ERROR] Error reading source file\n"
            f"\n"
            f"Path: {metadata.file_path}\n"
            f"Error: {str(e)}\n"
            f"\n"
            f"Tip: Check whether the file was moved or deleted, and that it contains UTF-8 text."
        )

    try:
        async with replacement_capacity(context, scoped_file_id, content):
            skeleton = await compressor.ingest_file_async(
                text=content,
                file_id=scoped_file_id,
                metadata={
                    **compressor.file_metadata.get(scoped_file_id, {}),
                    "refreshed_at": datetime.now().isoformat(),
                },
            )
    except Exception as e:
        return (
            f"[ERROR] Error re-ingesting document\n"
            f"\n"
            f"Error: {str(e)}\n"
            f"\n"
            f"Tip: Check that the file contains text and does not exceed the limits of the server."
        )

    checksum = hashlib.md5(content.encode(), usedforsecurity=False).hexdigest()
    sync_manager.update_metadata(scoped_file_id, metadata.file_path, content)

    doc_persisted = await save_document(context, scoped_file_id)
    sync_persisted = doc_persisted and await save_sync_metadata(context)
    await record_ingest_history(context, scoped_file_id, content, skeleton, args)

    await version_manager.add_version_async(
        doc_id=scoped_file_id,
        content=content,
        checksum=checksum,
        file_path=metadata.file_path,
        compression_stats={
            "total_tokens": skeleton.total_tokens,
            "skeleton_tokens": skeleton.skeleton_tokens,
            "compression_ratio": skeleton.compression_ratio,
        },
    )

    history = await version_manager.get_version_history_async(scoped_file_id)
    version_count = len(history)
    warnings = []
    if not doc_persisted:
        warnings.append(
            "\nWarning: The refreshed document is in memory only, because saving it failed. "
            "It will be lost on restart."
        )
    if not sync_persisted:
        warnings.append("\nWarning: The file tracking data was not saved.")
    persistence_note = "".join(warnings)

    return (
        f"[OK] Refreshed '{file_id}' from {metadata.file_path}\n"
        f"\n"
        f"New token counts:\n"
        f"  - Total tokens: {skeleton.total_tokens:,}\n"
        f"  - Skeleton tokens: {skeleton.skeleton_tokens:,}\n"
        f"  - Compression: {skeleton.compression_ratio:.1f}x\n"
        f"  - Checksum: {checksum[:8]}...\n"
        f"\n"
        f"Version history: {version_count} versions stored{persistence_note}\n"
        f"\n"
        f"Tip: Use get_version_history('{file_id}') to see the stored versions"
    )


async def handle_get_version_history(context: HandlerContext, args: dict[str, Any]) -> str:
    """List the stored versions of a document with timestamp, checksum, path and statistics.

    The result is JSON.
    """
    doc_id = args["doc_id"]
    scoped_doc_id = compose_scoped_file_id(doc_id, **_scope_kwargs(args))
    version_manager = context["version_manager"]

    history = await version_manager.get_version_history_async(scoped_doc_id)

    versions = []
    for version in history:
        timestamp_raw = version.get("timestamp", None)

        # Remove the microseconds from the timestamp.
        if timestamp_raw and isinstance(timestamp_raw, (int, float)):
            timestamp_str = datetime.fromtimestamp(timestamp_raw).isoformat().split(".")[0]
        else:
            timestamp_str = str(timestamp_raw) if timestamp_raw else "Unknown"

        version_info = {
            "version_id": version.get("version_id", "?"),
            "timestamp": timestamp_str,
            "timestamp_raw": timestamp_raw,
            "file_path": version.get("file_path", "N/A"),
            "checksum": version.get("checksum", "N/A"),
            "size_bytes": version.get("size_bytes", 0),
        }

        stats = version.get("compression_stats", {})
        if stats:
            version_info["compression_stats"] = {
                "total_tokens": stats.get("total_tokens", 0),
                "skeleton_tokens": stats.get("skeleton_tokens", 0),
                "compression_ratio": stats.get("compression_ratio", 0),
            }

        versions.append(version_info)

    response = {"doc_id": doc_id, "total_versions": len(versions), "versions": versions}

    return json.dumps(response, indent=2)
