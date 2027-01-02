"""Ingest several documents at the same time.

A semaphore limits the number of concurrent ingestions. A document that fails does not stop the
others and can be retried.
"""

import asyncio
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Any
from collections.abc import Callable

from src.semantic_compressor import SemanticCompressor, SkeletonResponse
from src.text_files import read_text_file

logger = logging.getLogger(__name__)


@dataclass
class BatchDocument:
    """A document to ingest."""

    file_id: str
    text: str
    metadata: dict[str, Any]


@dataclass
class BatchResult:
    """Result for one document of a batch.

    ``processing_time`` is in seconds and includes the wait for a free slot.
    """

    file_id: str
    success: bool
    result: SkeletonResponse | None = None
    error: str | None = None
    processing_time: float = 0.0


@dataclass
class BatchProgress:
    """Number of finished documents in a batch. ``current_file`` is the last one that finished."""

    total: int
    completed: int
    successful: int
    failed: int
    current_file: str | None = None

    @property
    def progress_percentage(self) -> float:
        """Percentage of the documents that are finished, from 0 to 100."""
        if self.total == 0:
            return 0.0
        return (self.completed / self.total) * 100.0

    @property
    def success_rate(self) -> float:
        """Percentage of the finished documents that succeeded, from 0 to 100."""
        if self.completed == 0:
            return 0.0
        return (self.successful / self.completed) * 100.0

    def __str__(self) -> str:
        return (
            f"Progress: {self.completed}/{self.total} "
            f"({self.progress_percentage:.1f}%) | "
            f"Success: {self.successful}, Failed: {self.failed}"
        )


class BatchProgressTracker:
    """Counts the finished documents of a batch and reports each one to a callback."""

    def __init__(
        self,
        total: int,
        on_progress: Callable[[BatchProgress], None] | None = None,
    ):
        """Create a tracker for ``total`` documents.

        ``on_progress`` receives the ``BatchProgress`` object after each document. The object is
        always the same and changes with the next document.
        """
        self.progress = BatchProgress(total=total, completed=0, successful=0, failed=0)
        self.on_progress = on_progress

    def update(self, success: bool, file_id: str | None = None) -> BatchProgress:
        """Count a finished document and call the callback.

        An exception in the callback is logged and does not stop the batch.
        """
        self.progress.completed += 1
        if success:
            self.progress.successful += 1
        else:
            self.progress.failed += 1

        self.progress.current_file = file_id

        if self.on_progress:
            try:
                self.on_progress(self.progress)
            except Exception as e:
                logger.warning(f"The progress callback failed: {e}")

        return self.progress

    def get_progress(self) -> BatchProgress:
        """Return the progress object, which later updates change."""
        return self.progress


class BatchCompressionManager:
    """Ingests batches of documents with a limit on concurrent ingestions.

    The limit applies to all batches of one manager together.
    """

    def __init__(
        self,
        compressor: SemanticCompressor,
        max_concurrent: int = 4,
        skeleton_ratio: float | str | None = None,
    ):
        """Create a manager. Without a ``skeleton_ratio``, each document keeps its own."""
        self.compressor = compressor
        self.max_concurrent = max_concurrent
        self._options: dict[str, Any] = (
            {} if skeleton_ratio is None else {"skeleton_ratio": skeleton_ratio}
        )
        self._semaphore = asyncio.Semaphore(max_concurrent)

    async def _ingest_single_document(
        self,
        document: BatchDocument,
        tracker: BatchProgressTracker,
    ) -> BatchResult:
        """Ingest a document when a slot is free. An exception becomes the error of the result."""
        import time

        start_time = time.time()

        async with self._semaphore:
            try:
                result = await self.compressor.ingest_file_async(
                    text=document.text,
                    file_id=document.file_id,
                    metadata=document.metadata,
                    **self._options,
                )

                processing_time = time.time() - start_time

                tracker.update(success=True, file_id=document.file_id)

                return BatchResult(
                    file_id=document.file_id,
                    success=True,
                    result=result,
                    processing_time=processing_time,
                )

            except Exception as e:
                processing_time = time.time() - start_time
                error_msg = f"{type(e).__name__}: {str(e)}"

                tracker.update(success=False, file_id=document.file_id)

                logger.error(f"Failed to ingest {document.file_id}: {error_msg}")

                return BatchResult(
                    file_id=document.file_id,
                    success=False,
                    error=error_msg,
                    processing_time=processing_time,
                )

    async def compress_batch(
        self,
        documents: list[BatchDocument],
        on_progress: Callable[[BatchProgress], None] | None = None,
    ) -> list[BatchResult]:
        """Ingest several documents and return one result for each, in the same order.

        Args:
            documents: Documents to ingest
            on_progress: Optional function that receives the progress after each document

        Example:
            ```python
            manager = BatchCompressionManager(compressor, max_concurrent=4)

            documents = [
                BatchDocument("doc1", "text1", {}),
                BatchDocument("doc2", "text2", {}),
            ]

            results = await manager.compress_batch(documents)
            for result in results:
                if result.success:
                    print(f"{result.file_id}: ingested")
                else:
                    print(f"{result.file_id}: {result.error}")
            ```
        """
        if not documents:
            logger.warning("compress_batch received no documents")
            return []

        logger.info(
            f"Starting batch compression: {len(documents)} documents, "
            f"max_concurrent={self.max_concurrent}"
        )

        tracker = BatchProgressTracker(total=len(documents), on_progress=on_progress)

        tasks = [self._ingest_single_document(doc, tracker) for doc in documents]

        results = await asyncio.gather(*tasks, return_exceptions=False)

        successful = sum(1 for r in results if r.success)
        failed = len(results) - successful
        total_time = sum(r.processing_time for r in results)
        avg_time = total_time / len(results) if results else 0.0

        logger.info(
            f"Batch compression complete: {successful} succeeded, "
            f"{failed} failed, avg time: {avg_time:.2f}s"
        )

        return results

    async def compress_batch_with_retry(
        self,
        documents: list[BatchDocument],
        max_retries: int = 2,
        on_progress: Callable[[BatchProgress], None] | None = None,
    ) -> tuple[list[BatchResult], list[BatchDocument]]:
        """Ingest several documents and repeat the failed ones.

        Args:
            documents: Documents to ingest
            max_retries: Maximum number of further attempts for each failed document
            on_progress: Optional function that receives the progress after each document. The
                count starts again with each attempt.

        Returns:
            The results, successful documents first, and the documents that failed in every attempt
        """
        all_results: list[BatchResult] = []
        remaining_docs = documents.copy()

        for attempt in range(max_retries + 1):
            if not remaining_docs:
                break

            logger.info(
                f"Batch compression attempt {attempt + 1}/{max_retries + 1}: "
                f"{len(remaining_docs)} documents"
            )

            results = await self.compress_batch(remaining_docs, on_progress)

            successful_results = [r for r in results if r.success]
            failed_results = [r for r in results if not r.success]

            all_results.extend(successful_results)

            if attempt < max_retries and failed_results:
                retry_file_ids = {r.file_id for r in failed_results}
                remaining_docs = [doc for doc in remaining_docs if doc.file_id in retry_file_ids]
                logger.warning(
                    f"{len(remaining_docs)} documents failed. "
                    f"Starting attempt {attempt + 2} of {max_retries + 1}."
                )
            else:
                all_results.extend(failed_results)
                remaining_docs = [
                    doc
                    for doc in remaining_docs
                    if doc.file_id in {r.file_id for r in failed_results}
                ]

        permanently_failed = remaining_docs

        if permanently_failed:
            logger.error(
                f"{len(permanently_failed)} documents failed in all {max_retries + 1} attempts"
            )

        return all_results, permanently_failed


async def batch_ingest_from_dict(
    compressor: SemanticCompressor,
    documents_dict: dict[str, str],
    metadata_dict: dict[str, dict[str, Any]] | None = None,
    max_concurrent: int = 4,
    on_progress: Callable[[BatchProgress], None] | None = None,
) -> list[BatchResult]:
    """Ingest the texts of a dictionary and return one result for each.

    Args:
        compressor: Compressor that stores the documents
        documents_dict: Text by document ID
        metadata_dict: Optional metadata by document ID
        max_concurrent: Maximum number of concurrent ingestions
        on_progress: Optional function that receives the progress after each document

    Example:
        ```python
        docs = {
            "doc1": "text content 1",
            "doc2": "text content 2",
        }

        results = await batch_ingest_from_dict(compressor, docs)
        ```
    """
    metadata_dict = metadata_dict or {}

    documents = [
        BatchDocument(
            file_id=file_id,
            text=text,
            metadata=metadata_dict.get(file_id, {}),
        )
        for file_id, text in documents_dict.items()
    ]

    manager = BatchCompressionManager(compressor, max_concurrent)
    return await manager.compress_batch(documents, on_progress)


async def batch_ingest_from_files(
    compressor: SemanticCompressor,
    file_paths: list[str],
    max_concurrent: int = 4,
    on_progress: Callable[[BatchProgress], None] | None = None,
) -> list[BatchResult]:
    """Ingest text files and return one result for each file that could be read.

    The document ID is the file name without its directory, or the given path if several files have
    the same name. Missing and unreadable files are logged and have no result. Files must be UTF-8.

    Args:
        compressor: Compressor that stores the documents
        file_paths: Paths of the files
        max_concurrent: Maximum number of concurrent ingestions
        on_progress: Optional function that receives the progress after each document

    Example:
        ```python
        files = ["doc1.txt", "doc2.txt", "doc3.txt"]
        results = await batch_ingest_from_files(compressor, files)
        ```
    """
    import os

    documents = []
    names = Counter(os.path.basename(path) for path in dict.fromkeys(file_paths))

    for file_path in file_paths:
        if not os.path.exists(file_path):
            logger.warning(f"File not found: {file_path}")
            continue

        try:
            content = read_text_file(file_path, errors="strict")

            name = os.path.basename(file_path)
            file_id = name if names[name] == 1 else file_path
            metadata = {"file_path": file_path}

            documents.append(BatchDocument(file_id=file_id, text=content, metadata=metadata))

        except Exception as e:
            logger.error(f"Failed to read {file_path}: {e}")
            continue

    manager = BatchCompressionManager(compressor, max_concurrent)
    return await manager.compress_batch(documents, on_progress)
