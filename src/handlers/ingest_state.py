"""Steps that every ingestion tool runs before and after the compression of a document.

They count the document against the limits, save it, and record its source for a later refresh.
"""

import hashlib
import inspect
import logging
from collections.abc import Mapping
from contextlib import asynccontextmanager
from typing import Any
from collections.abc import Sequence

import networkx as nx

from ..batch_manager import BatchCompressionManager, BatchDocument, BatchResult
from ..identity_scope import display_file_id
from ..types import HandlerContext
from .compression_handlers_common import _resolve_awaitable, chunks_for_file
from .ingest_tracking import record_ingest_history

logger = logging.getLogger("semantic-modulator")


def _defines(obj: Any, method: str) -> bool:
    """Return whether ``obj`` defines ``method``. ``hasattr`` is always true for a mock object."""
    return inspect.getattr_static(obj, method, None) is not None


async def reserve_capacity(context: Mapping[str, Any], scoped_file_id: str, text: str) -> Any:
    """Reserve capacity for a document before it is ingested.

    Returns:
        A token for ``commit_capacity`` or ``release_capacity``, or None if the resource manager
        supports only checks

    Raises:
        ValueError: If the document exceeds the resource limits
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
    """Release the capacity reserved for a document that was not ingested."""
    if token is not None and _defines(context["resource_manager"], "release_document_async"):
        await context["resource_manager"].release_document_async(token)


async def commit_capacity(
    context: Mapping[str, Any], token: Any, scoped_file_id: str, text: str
) -> None:
    """Count an ingested document against the resource limits."""
    manager = context.get("resource_manager")
    if token is not None:
        await context["resource_manager"].commit_document_async(token)
    elif manager is not None and hasattr(manager, "register_document_async"):
        await _resolve_awaitable(
            manager.register_document_async(scoped_file_id, len(text.encode("utf-8")))
        )


@asynccontextmanager
async def replacement_capacity(context: HandlerContext, scoped_file_id: str, text: str):
    """Reserve capacity for a new version, and keep the size of the old one until it succeeds."""
    token = await reserve_capacity(context, scoped_file_id, text)
    try:
        yield
        await commit_capacity(context, token, scoped_file_id, text)
    except BaseException:
        await release_capacity(context, token)
        raise


async def save_document(context: HandlerContext, scoped_file_id: str) -> bool:
    """Save an ingested document and return whether it was saved. Errors are only logged."""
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
    """Save the documents whose vectors were replaced during a query."""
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
    file_path: str | None = None,
    metadata: dict[str, Any] | None = None,
    source_type: str = "file",
    source_id: str | None = None,
) -> int | None:
    """Record the source of a document and add the text to its version history.

    refresh_document reads ``file_path`` again, so the path must be validated before the call.

    Returns:
        The number of the new version, or None if it was not saved
    """
    context["sync_manager"].register_file(
        scoped_file_id, file_path, text, source_type=source_type, source_id=source_id
    )
    try:
        version = await context["version_manager"].add_version_async(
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
        return version.version_id
    except Exception as e:
        logger.warning(f"Failed to save version history for {scoped_file_id}: {e}")
        return None


async def save_sync_metadata(context: HandlerContext) -> bool:
    """Save the sync metadata of all documents and return whether it was saved."""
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
    file_paths: Sequence[str] | None = None,
    skeleton_ratio: float | None = None,
) -> tuple[list[BatchResult], set[str], bool]:
    """Ingest documents concurrently, with the same state afterwards as after single ingestions.

    Args:
        context: Server context
        documents: Documents with scoped IDs
        max_concurrent: Number of documents that are ingested at the same time
        file_paths: Validated source path of each document, if the documents come from files
        skeleton_ratio: Share of the nodes that become anchors, or None for the default

    Returns:
        One result per document in the given order, the IDs of the saved documents, and whether
        the sync metadata was saved
    """
    results: list[BatchResult | None] = [None] * len(documents)
    tokens: dict[int, Any] = {}
    persisted: set[str] = set()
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
        for i, result in zip(accepted, ingested, strict=True):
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
            await record_ingest_history(
                context,
                document.file_id,
                document.text,
                result.result,
                {"file_id": display_file_id(document.file_id)},
            )
            context["retrieval_history"][document.file_id] = []
    finally:
        for token in tokens.values():
            await release_capacity(context, token)

    return [r for r in results if r is not None], persisted, await save_sync_metadata(context)
