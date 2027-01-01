"""Limits for stored documents and batches, and the monitoring of memory use."""

import asyncio
import logging
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Optional, Any
from dataclasses import dataclass

try:
    import psutil

    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    logging.warning("psutil is not installed. Memory use is not monitored.")


logger = logging.getLogger("resource_manager")


@dataclass
class ReservationToken:
    """Capacity that is held for a document while it is being ingested."""

    token_id: str
    file_id: str
    size_mb: float


@dataclass
class ResourceLimits:
    """Limits that the resource manager enforces or warns about."""

    max_document_size_mb: float = 100.0
    max_total_storage_mb: float = 1024.0  # Sum of all documents
    max_documents: int = 1000
    max_memory_mb: float = 2048.0  # Memory use of the process. Only warns, never rejects.
    max_connector_documents_per_feed: int = 100
    max_connector_payload_mb: float = 250.0
    max_multimodal_assets_per_document: int = 128
    max_multimodal_payload_mb: float = 100.0
    warn_threshold: float = 0.8  # Fraction of a limit at which warnings start


class ResourceManager:
    """
    Track the size of the stored documents and reject documents that exceed a limit.

    An ingestion reserves capacity first, then commits or releases it. The methods are
    thread-safe.
    """

    def __init__(self, limits: Optional[ResourceLimits] = None):
        """
        Initialize resource manager.

        Args:
            limits: The limits, or None for the default values
        """
        self.limits = limits or ResourceLimits()
        self.document_sizes: Dict[str, float] = {}  # file_id -> size in MB
        self.pending_reservations: Dict[str, ReservationToken] = {}  # file_id -> ReservationToken
        self.reservations_by_token: Dict[str, ReservationToken] = {}  # token_id -> ReservationToken

        # The lock protects short dictionary operations only, so async code can hold it directly.
        self._lock = threading.Lock()

        # The async versions of the methods run here, so that they do not block the event loop.
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="resource_mgr")

        logger.info(f"Resource manager initialized: {self.limits}")

    def check_document_size(self, file_id: str, size_bytes: int) -> tuple[bool, Optional[str]]:
        """
        Check whether a document fits within the limits, without reserving capacity.

        When the document already exists, its old size does not count towards the total.

        Args:
            file_id: Document identifier
            size_bytes: Document size in bytes

        Returns:
            (allowed, error_message)
        """
        size_mb = size_bytes / (1024 * 1024)

        with self._lock:
            old_size_mb = self.document_sizes.get(file_id, 0)
            current_total_mb = sum(self.document_sizes.values())
            doc_count = len(self.document_sizes)
            is_reingest = file_id in self.document_sizes

        candidate_total_mb = current_total_mb - old_size_mb + size_mb

        if candidate_total_mb > self.limits.max_total_storage_mb:
            return False, (
                f"Total storage limit exceeded: {candidate_total_mb:.1f}MB > {self.limits.max_total_storage_mb:.1f}MB\n"
                f"Tip: Delete old documents or increase max_total_storage_mb\n"
                f"   Current documents: {doc_count}, Total size: {current_total_mb:.1f}MB"
            )

        # Replacing a document does not add one.
        if not is_reingest and doc_count >= self.limits.max_documents:
            return False, (
                f"Too many documents: {doc_count} >= {self.limits.max_documents}\n"
                f"Tip: Delete old documents or increase max_documents"
            )

        if size_mb > self.limits.max_document_size_mb:
            return False, (
                f"Document too large: {size_mb:.1f}MB exceeds limit of {self.limits.max_document_size_mb:.1f}MB\n"
                f"Tip: Split document into smaller sections or increase max_document_size_mb"
            )

        if size_mb > self.limits.max_document_size_mb * self.limits.warn_threshold:
            logger.warning(
                f"Document {file_id} is large: {size_mb:.1f}MB "
                f"({size_mb/self.limits.max_document_size_mb*100:.0f}% of limit)"
            )

        if candidate_total_mb > self.limits.max_total_storage_mb * self.limits.warn_threshold:
            logger.warning(
                f"Total storage approaching limit: {candidate_total_mb:.1f}MB "
                f"({candidate_total_mb/self.limits.max_total_storage_mb*100:.0f}% of limit)"
            )

        return True, None

    def reserve_document(
        self, file_id: str, size_bytes: int
    ) -> tuple[Optional[ReservationToken], Optional[str]]:
        """
        Check the limits and reserve capacity for the ingestion of a document.

        Both happen under one lock, and open reservations count towards the limits. Concurrent
        ingestions can therefore not exceed a limit together.

        Args:
            file_id: Document identifier
            size_bytes: Document size in bytes

        Returns:
            (ReservationToken, None) on success, or (None, error_message) on failure
        """
        size_mb = size_bytes / (1024 * 1024)

        with self._lock:
            if size_mb > self.limits.max_document_size_mb:
                return None, (
                    f"Document too large: {size_mb:.1f}MB exceeds limit of {self.limits.max_document_size_mb:.1f}MB\n"
                    f"Tip: Split document into smaller sections or increase max_document_size_mb"
                )

            if file_id in self.pending_reservations:
                return (
                    None,
                    f"An ingest for '{file_id}' is already in progress. Retry when it finishes.",
                )

            unique_docs = self.document_sizes.keys() | self.pending_reservations.keys()
            if file_id not in unique_docs and len(unique_docs) >= self.limits.max_documents:
                return None, (
                    f"Too many documents: {len(unique_docs)} >= {self.limits.max_documents}\n"
                    f"Tip: Delete old documents or increase max_documents"
                )

            # Keep the old size until a replacement succeeds. Only its growth needs a hold.
            committed_total_mb = sum(self.document_sizes.values())
            pending_total_mb = sum(
                max(0.0, token.size_mb - self.document_sizes.get(doc, 0.0))
                for doc, token in self.pending_reservations.items()
            )
            old_size_mb = self.document_sizes.get(file_id, 0.0)
            candidate_total_mb = committed_total_mb + pending_total_mb - old_size_mb + size_mb

            if candidate_total_mb > self.limits.max_total_storage_mb:
                return None, (
                    f"Total storage limit exceeded: {candidate_total_mb:.1f}MB > {self.limits.max_total_storage_mb:.1f}MB\n"
                    f"Tip: Delete old documents or increase max_total_storage_mb\n"
                    f"   Current documents: {len(unique_docs)}, Total size: {committed_total_mb + pending_total_mb:.1f}MB"
                )

            token = ReservationToken(
                token_id=str(uuid.uuid4()),
                file_id=file_id,
                size_mb=size_mb,
            )
            self.pending_reservations[file_id] = token
            self.reservations_by_token[token.token_id] = token

            logger.info(f"Reserved {size_mb:.2f}MB for document {file_id} (token {token.token_id})")
            return token, None

    def commit_document(self, token: ReservationToken) -> bool:
        """
        Turn a reservation into the registered size of the document after the ingestion.

        Args:
            token: ReservationToken returned by reserve_document

        Returns:
            True if committed successfully, False if already committed or invalid
        """
        with self._lock:
            if token.token_id not in self.reservations_by_token:
                return False

            self.reservations_by_token.pop(token.token_id, None)
            self.pending_reservations.pop(token.file_id, None)
            self.document_sizes[token.file_id] = token.size_mb
            logger.info(
                f"Committed reservation for document {token.file_id}: {token.size_mb:.2f}MB"
            )
            return True

    def release_document(self, token: ReservationToken) -> bool:
        """
        Give up a reservation after a failed or cancelled ingestion.

        Args:
            token: ReservationToken returned by reserve_document

        Returns:
            True if released, False if not found or already committed/released
        """
        with self._lock:
            if token.token_id not in self.reservations_by_token:
                return False

            self.reservations_by_token.pop(token.token_id, None)
            self.pending_reservations.pop(token.file_id, None)
            logger.info(f"Released reservation for document {token.file_id}: {token.size_mb:.2f}MB")
            return True

    async def reserve_document_async(
        self, file_id: str, size_bytes: int
    ) -> tuple[Optional[ReservationToken], Optional[str]]:
        # Called directly, not in the executor. If the caller were cancelled while waiting for
        # the executor, the token of a successful reservation would be lost.
        return self.reserve_document(file_id, size_bytes)

    async def commit_document_async(self, token: ReservationToken) -> bool:
        return self.commit_document(token)

    async def release_document_async(self, token: ReservationToken) -> bool:
        return self.release_document(token)

    def register_document(self, file_id: str, size_bytes: int):
        """
        Record the size of a stored document without a reservation.

        Args:
            file_id: Document identifier
            size_bytes: Document size in bytes
        """
        size_mb = size_bytes / (1024 * 1024)
        with self._lock:
            self.document_sizes[file_id] = size_mb
        logger.info(f"Registered document {file_id}: {size_mb:.2f}MB")

    def unregister_document(self, file_id: str):
        """
        Remove a deleted document from the totals.

        Args:
            file_id: Document identifier
        """
        with self._lock:
            if file_id in self.document_sizes:
                size_mb = self.document_sizes.pop(file_id)
                logger.info(f"Unregistered document {file_id}: {size_mb:.2f}MB")

    def check_health(self) -> Dict[str, Any]:
        """
        Compare storage, document count and process memory with the limits.

        Returns:
            Dictionary with health status:
            - healthy: bool, True when there are no warnings
            - warnings: List[str]
            - metrics: Dict with the current values and the limits
            - recommendations: List[str] with suggested actions
        """
        warnings = []
        recommendations = []

        with self._lock:
            total_size_mb = sum(self.document_sizes.values())
            total_docs = len(self.document_sizes)

        storage_pct = total_size_mb / self.limits.max_total_storage_mb
        if storage_pct >= 1.0:
            warnings.append(
                f"Storage at capacity: {total_size_mb:.1f}MB / {self.limits.max_total_storage_mb:.1f}MB"
            )
            recommendations.append("Delete unused documents with delete_document()")
        elif storage_pct >= self.limits.warn_threshold:
            warnings.append(f"Storage at {storage_pct:.1%} capacity")
            recommendations.append("Consider cleaning up old documents")

        doc_pct = total_docs / self.limits.max_documents
        if doc_pct >= 1.0:
            warnings.append(f"Document count at limit: {total_docs} / {self.limits.max_documents}")
            recommendations.append("Delete unused documents to free up slots")
        elif doc_pct >= self.limits.warn_threshold:
            warnings.append(f"Document count at {doc_pct:.1%} of limit")

        memory_warning = None
        memory_mb = 0.0
        if PSUTIL_AVAILABLE:
            try:
                process = psutil.Process()
                memory_mb = process.memory_info().rss / (1024 * 1024)
                memory_pct = memory_mb / self.limits.max_memory_mb

                if memory_pct >= 1.0:
                    memory_warning = (
                        f"Memory usage high: {memory_mb:.1f}MB / {self.limits.max_memory_mb:.1f}MB"
                    )
                    warnings.append(memory_warning)
                    recommendations.append("Restart server to reclaim memory")
                elif memory_pct >= self.limits.warn_threshold:
                    warnings.append(f"Memory at {memory_pct:.1%} of limit")
            except Exception as e:
                logger.debug(f"Failed to get memory usage: {e}")

        healthy = len(warnings) == 0

        return {
            "healthy": healthy,
            "warnings": warnings,
            "recommendations": recommendations,
            "metrics": {
                "storage_mb": total_size_mb,
                "storage_limit_mb": self.limits.max_total_storage_mb,
                "storage_usage_pct": storage_pct * 100,
                "document_count": total_docs,
                "document_limit": self.limits.max_documents,
                "document_usage_pct": doc_pct * 100,
                "memory_mb": memory_mb if PSUTIL_AVAILABLE else None,
                "memory_limit_mb": self.limits.max_memory_mb,
            },
        }

    async def check_health_async(self) -> Dict[str, Any]:
        """
        Run ``check_health`` in a worker thread. Reading the memory use can take some time.
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, self.check_health)

    async def check_document_size_async(
        self, file_id: str, size_bytes: int
    ) -> tuple[bool, Optional[str]]:
        """
        Run ``check_document_size`` in a worker thread.

        Args:
            file_id: Document identifier
            size_bytes: Document size in bytes

        Returns:
            (allowed, error_message)
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor, lambda: self.check_document_size(file_id, size_bytes)
        )

    async def register_document_async(self, file_id: str, size_bytes: int) -> None:
        """
        Run ``register_document`` in a worker thread.

        Args:
            file_id: Document identifier
            size_bytes: Document size in bytes
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(
            self._executor, lambda: self.register_document(file_id, size_bytes)
        )

    async def unregister_document_async(self, file_id: str) -> None:
        """
        Run ``unregister_document`` in a worker thread.

        Args:
            file_id: Document identifier
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, lambda: self.unregister_document(file_id))

    def check_connector_batch(
        self, feed_name: str, document_count: int, total_size_bytes: int
    ) -> tuple[bool, Optional[str]]:
        """Check the number and size of the documents of one connector sync."""
        total_size_mb = total_size_bytes / (1024 * 1024)
        if document_count <= 0:
            return False, f"Connector feed '{feed_name}' produced no documents to ingest"
        if document_count > self.limits.max_connector_documents_per_feed:
            return False, (
                f"Connector feed '{feed_name}' exceeds document limit: "
                f"{document_count} > {self.limits.max_connector_documents_per_feed}"
            )
        if total_size_mb > self.limits.max_connector_payload_mb:
            return False, (
                f"Connector feed '{feed_name}' exceeds payload limit: "
                f"{total_size_mb:.1f}MB > {self.limits.max_connector_payload_mb:.1f}MB"
            )
        return True, None

    def check_multimodal_batch(
        self, doc_id: str, asset_count: int, total_size_bytes: int
    ) -> tuple[bool, Optional[str]]:
        total_size_mb = total_size_bytes / (1024 * 1024)
        if asset_count > self.limits.max_multimodal_assets_per_document:
            return False, (
                f"Multimodal asset limit exceeded for {doc_id}: "
                f"{asset_count} > {self.limits.max_multimodal_assets_per_document}"
            )
        if total_size_mb > self.limits.max_multimodal_payload_mb:
            return False, (
                f"Multimodal payload too large for {doc_id}: "
                f"{total_size_mb:.1f}MB > {self.limits.max_multimodal_payload_mb:.1f}MB"
            )
        return True, None

    async def check_connector_batch_async(
        self, feed_name: str, document_count: int, total_size_bytes: int
    ) -> tuple[bool, Optional[str]]:
        """Run ``check_connector_batch`` in a worker thread."""
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.check_connector_batch(feed_name, document_count, total_size_bytes),
        )

    async def check_multimodal_batch_async(
        self, doc_id: str, asset_count: int, total_size_bytes: int
    ) -> tuple[bool, Optional[str]]:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.check_multimodal_batch(doc_id, asset_count, total_size_bytes),
        )

    def get_usage_summary(self) -> str:
        """
        Return the current resource use, warnings and recommendations as text.
        """
        health = self.check_health()
        metrics = health["metrics"]

        lines = []
        lines.append("Resource Usage Summary")
        lines.append("-" * 50)

        lines.append(
            f"Storage: {metrics['storage_mb']:.1f}MB / {metrics['storage_limit_mb']:.1f}MB ({metrics['storage_usage_pct']:.1f}%)"
        )

        lines.append(
            f"Documents: {metrics['document_count']} / {metrics['document_limit']} ({metrics['document_usage_pct']:.1f}%)"
        )

        if metrics["memory_mb"] is not None:
            memory_pct = (metrics["memory_mb"] / metrics["memory_limit_mb"]) * 100
            lines.append(
                f"Memory: {metrics['memory_mb']:.1f}MB / {metrics['memory_limit_mb']:.1f}MB ({memory_pct:.1f}%)"
            )

        lines.append("-" * 50)
        if health["healthy"]:
            lines.append("Status: Healthy")
        else:
            lines.append("Status: Warnings detected")

        if health["warnings"]:
            lines.append("\nWarnings:")
            for warning in health["warnings"]:
                lines.append(f"  - {warning}")

        if health["recommendations"]:
            lines.append("\nRecommendations:")
            for rec in health["recommendations"]:
                lines.append(f"  - {rec}")

        return "\n".join(lines)

    def get_memory_usage(self) -> Dict[str, float]:
        """
        Return the size of the stored documents and, with psutil, the memory use in MB.
        """
        stats = {
            "documents_count": len(self.document_sizes),
            "total_documents_mb": sum(self.document_sizes.values()),
            "limit_documents_mb": self.limits.max_total_storage_mb,
            "utilization_pct": (
                (sum(self.document_sizes.values()) / self.limits.max_total_storage_mb * 100)
                if self.limits.max_total_storage_mb > 0
                else 0
            ),
        }

        if PSUTIL_AVAILABLE:
            try:
                process = psutil.Process()
                memory_info = process.memory_info()
                stats["process_memory_mb"] = memory_info.rss / (1024 * 1024)
                stats["process_memory_pct"] = process.memory_percent()

                system_memory = psutil.virtual_memory()
                stats["system_memory_available_mb"] = system_memory.available / (1024 * 1024)
                stats["system_memory_used_pct"] = system_memory.percent

            except Exception as e:
                logger.debug(f"Failed to get system memory: {e}")

        return stats

    def check_memory_health(self) -> tuple[bool, Optional[str]]:
        """
        Check whether document storage and process memory are within their limits.

        Returns:
            (healthy, message). The message can also be a warning when healthy is True.
        """
        stats = self.get_memory_usage()

        if stats["utilization_pct"] > 100:
            return False, (
                f"Storage limit exceeded: {stats['total_documents_mb']:.1f}MB / {stats['limit_documents_mb']:.1f}MB\n"
                f"   Delete documents to free space"
            )

        if stats["utilization_pct"] > self.limits.warn_threshold * 100:
            return True, (
                f"Storage approaching limit: {stats['utilization_pct']:.0f}% used\n"
                f"   Consider deleting old documents"
            )

        if PSUTIL_AVAILABLE and "process_memory_mb" in stats:
            if stats["process_memory_mb"] > self.limits.max_memory_mb:
                return False, (
                    f"Memory limit exceeded: {stats['process_memory_mb']:.1f}MB > {self.limits.max_memory_mb:.1f}MB\n"
                    f"   Restart server or delete documents"
                )

            if stats["process_memory_mb"] > self.limits.max_memory_mb * self.limits.warn_threshold:
                return True, (
                    f"Memory usage high: {stats['process_memory_mb']:.1f}MB "
                    f"({stats['process_memory_mb']/self.limits.max_memory_mb*100:.0f}% of limit)"
                )

        return True, None

    def get_stats(self) -> Dict[str, any]:
        """
        Return the memory use, the limits, the documents and the health status.
        """
        stats = self.get_memory_usage()

        stats.update(
            {
                "limits": {
                    "max_document_size_mb": self.limits.max_document_size_mb,
                    "max_total_storage_mb": self.limits.max_total_storage_mb,
                    "max_documents": self.limits.max_documents,
                    "max_memory_mb": self.limits.max_memory_mb,
                },
                "documents": list(self.document_sizes.keys()),
                "largest_documents": sorted(
                    [(k, v) for k, v in self.document_sizes.items()],
                    key=lambda x: x[1],
                    reverse=True,
                )[:5],
            }
        )

        healthy, warning = self.check_memory_health()
        stats["healthy"] = healthy
        stats["warning"] = warning

        return stats

    def suggest_cleanup(self) -> Optional[str]:
        """
        Name the largest documents when storage use is above the warning threshold.

        Returns:
            The suggestion, or None below the threshold
        """
        if not self.document_sizes:
            return None

        stats = self.get_stats()

        if stats["utilization_pct"] < self.limits.warn_threshold * 100:
            return None

        largest = stats["largest_documents"]

        suggestion = [
            "Cleanup Suggestions:",
            f"   Current storage: {stats['total_documents_mb']:.1f}MB / {stats['limit_documents_mb']:.1f}MB ({stats['utilization_pct']:.0f}%)",
            "",
            "   Consider deleting large documents:",
        ]

        for file_id, size_mb in largest[:3]:
            suggestion.append(f"   - {file_id}: {size_mb:.1f}MB")

        return "\n".join(suggestion)
