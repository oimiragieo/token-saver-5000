"""The state every ingest leaves behind, however the document arrived.

Single, batch and directory ingest all use these steps, so a document counts against
the same limits, survives a restart and can be refreshed no matter which tool added it.
"""

import hashlib
import inspect
import logging
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import networkx as nx

from ..batch_manager import BatchCompressionManager, BatchDocument, BatchResult
from ..types import HandlerContext
from .compression_handlers_common import _resolve_awaitable, chunks_for_file

logger = logging.getLogger("semantic-modulator")


def _defines(obj: Any, method: str) -> bool:
    """True if ``obj`` really has ``method`` (a bare Mock answers yes to everything)."""
    return inspect.getattr_static(obj, method, None) is not None


async def reserve_capacity(context: Mapping[str, Any], scoped_file_id: str, text: str) -> Any:
    """Hold room for a document before it is ingested.

    Returns a token for ``commit_capacity`` or ``release_capacity``, or None when the
    resource manager can only check limits.

    Raises:
        ValueError: If the document does not fit within the resource limits.
    """
    manager = context.get("resource_manager")
    if manager is None:
        return None
    size_bytes = len(text.encode("utf-8"))
    token, error = None, None
    if _defines(manager, "reserve_document_async"):
        token, error = await manager.reserve_document_async(scoped_file_id, size_bytes)
    elif hasattr(manager, "check_document_size_async"):
        verdict = await _resolve_awaitable(
            manager.check_document_size_async(scoped_file_id, size_bytes)
        )
        if verdict is not None:
            allowed, message = verdict
            error = None if allowed else message
    if error:
        raise ValueError(error)
    return token


async def release_capacity(context: Mapping[str, Any], token: Any) -> None:
    """Give back the room held for a document that was not ingested."""
    if token is not None and _defines(context["resource_manager"], "release_document_async"):
        await context["resource_manager"].release_document_async(token)


async def commit_capacity(
    context: Mapping[str, Any], token: Any, scoped_file_id: str, text: str
) -> None:
    """Count an ingested document against the limits."""
    manager = context.get("resource_manager")
    if token is not None:
        await context["resource_manager"].commit_document_async(token)
    elif manager is not None and hasattr(manager, "register_document_async"):
        await _resolve_awaitable(
            manager.register_document_async(scoped_file_id, len(text.encode("utf-8")))
        )


@asynccontextmanager
async def replacement_capacity(context: HandlerContext, scoped_file_id: str, text: str):
    """Keep the previous charge until a refresh or incremental update succeeds."""
    token = await reserve_capacity(context, scoped_file_id, text)
    try:
        yield
        await commit_capacity(context, token, scoped_file_id, text)
    except BaseException:
        await release_capacity(context, token)
        raise


async def save_document(context: HandlerContext, scoped_file_id: str) -> bool:
    """Save an ingested document. Returns whether it will survive a restart."""
    compressor = context["compressor"]
    try:
        saved = context["persistence"].save_document(
            file_id=scoped_file_id,
            chunks=dict(chunks_for_file(compressor.chunks, scoped_file_id)),
            graph_data=nx.node_link_data(compressor.graphs[scoped_file_id], edges="links"),
            metadata=compressor.file_metadata.get(scoped_file_id, {}),
        )
        persisted = bool(await _resolve_awaitable(saved))
    except Exception as e:
        logger.error(f"Failed to persist {scoped_file_id}: {e}")
        return False
    if persisted:
        logger.info(f"Persisted document {scoped_file_id}")
    else:
        logger.warning(f"Failed to persist {scoped_file_id}. It will be lost on restart.")
    return persisted


async def save_refreshed_documents(context: HandlerContext) -> None:
    """Save documents whose vectors were replaced while answering a query."""
    take = getattr(context["compressor"], "take_refreshed_documents", None)
    refreshed = take() if callable(take) else None
    if not isinstance(refreshed, list):
        return
    for file_id in refreshed:
        await save_document(context, file_id)


async def record_source(
    context: HandlerContext,
    scoped_file_id: str,
    text: str,
    skeleton: Any,
    *,
    file_path: Optional[str] = None,
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Track where a document came from and add this text to its version history.

    ``file_path`` is read again by refresh_document, so it must already be validated.
    """
    context["sync_manager"].register_file(scoped_file_id, file_path, text)
    try:
        await context["version_manager"].add_version_async(
            doc_id=scoped_file_id,
            content=text,
            checksum=hashlib.md5(text.encode(), usedforsecurity=False).hexdigest(),
            file_path=file_path,
            metadata=metadata or {},
            compression_stats={
                "total_tokens": skeleton.total_tokens,
                "skeleton_tokens": skeleton.skeleton_tokens,
                "compression_ratio": skeleton.compression_ratio,
            },
        )
        logger.info(f"Registered version history for {scoped_file_id}")
    except Exception as e:
        logger.warning(f"Failed to save version history for {scoped_file_id}: {e}")


async def save_sync_metadata(context: HandlerContext) -> bool:
    """Save the source tracking of all documents. Returns whether that worked."""
    try:
        metadata = context["sync_manager"].export_metadata()
        saved = bool(
            await _resolve_awaitable(context["persistence"].save_file_sync_metadata(metadata))
        )
    except Exception as e:
        logger.error(f"Failed to save file sync metadata: {e}")
        return False
    if saved:
        logger.info(f"Saved file sync metadata for {len(metadata)} documents")
    else:
        logger.warning("Failed to save file sync metadata")
    return saved


async def ingest_batch(
    context: HandlerContext,
    documents: Sequence[BatchDocument],
    *,
    max_concurrent: int,
    file_paths: Optional[Sequence[str]] = None,
    skeleton_ratio: Optional[float] = None,
) -> Tuple[List[BatchResult], Set[str], bool]:
    """Ingest documents concurrently and leave the same state as single ingests would.

    Args:
        documents: Documents with scoped ids.
        max_concurrent: How many to ingest at once.
        file_paths: Validated source path of each document, if they come from files.
        skeleton_ratio: Share of nodes shown as anchors, if the session has chosen one.

    Returns:
        One result per document in the given order, the ids that were saved, and whether
        source tracking was saved.
    """
    results: List[Optional[BatchResult]] = [None] * len(documents)
    tokens: Dict[int, Any] = {}
    persisted: Set[str] = set()
    try:
        for i, document in enumerate(documents):
            try:
                tokens[i] = await reserve_capacity(context, document.file_id, document.text)
            except ValueError as e:
                results[i] = BatchResult(file_id=document.file_id, success=False, error=str(e))

        accepted = list(tokens)
        for i in accepted:
            context["compressor"].set_file_skeleton_ratio(documents[i].file_id, skeleton_ratio)
        manager = BatchCompressionManager(
            compressor=context["compressor"], max_concurrent=max_concurrent
        )
        ingested = await manager.compress_batch([documents[i] for i in accepted])
        for i, result in zip(accepted, ingested):
            results[i] = result
            if not result.success:
                continue
            document = documents[i]
            await commit_capacity(context, tokens[i], document.file_id, document.text)
            del tokens[i]
            if await save_document(context, document.file_id):
                persisted.add(document.file_id)
            await record_source(
                context,
                document.file_id,
                document.text,
                result.result,
                file_path=file_paths[i] if file_paths else None,
                metadata=document.metadata,
            )
            context["retrieval_history"][document.file_id] = []
    finally:
        for token in tokens.values():
            await release_capacity(context, token)

    return [r for r in results if r is not None], persisted, await save_sync_metadata(context)
