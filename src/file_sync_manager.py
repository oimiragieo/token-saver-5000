"""Detect when a cached document differs from its source file on disk.

A change is detected by the modification time and confirmed by an MD5 checksum.
"""

import hashlib
import logging
import os
import threading
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from .constants import MAX_FILE_SYNC_ENTRIES
from .diff_reread import SessionDiffTracker
from .text_files import read_text_file, without_byte_order_mark

logger = logging.getLogger("file_sync")


@dataclass
class FileMetadata:
    """State of a document and its source file at the time of ingestion."""

    file_path: str | None  # None for a text without a file
    mtime: float | None  # Modification time of the file, None without a file
    checksum: str | None  # MD5 checksum of the content
    ingestion_time: float  # Seconds since the Unix epoch
    size_bytes: int  # Size of the file, or of the content without a file
    doc_id: str
    source_type: str = "file"  # "file" or the type of a connector
    source_id: str | None = None  # Identifier of the connector


class FileSyncManager:
    """Compares cached documents with their source files.

    The number of entries is limited. When the limit is exceeded, the entry that was
    ingested first is removed.

    Args:
            max_entries: Maximum number of entries. 0 means that the number is not limited
    """

    def __init__(self, max_entries: int = MAX_FILE_SYNC_ENTRIES):
        self.file_metadata: dict[str, FileMetadata] = {}  # doc_id -> metadata
        self._lock = threading.Lock()
        self.max_entries = max_entries
        self._diff_tracker = SessionDiffTracker(max_entries=max_entries if max_entries > 0 else 256)
        logger.info(
            f"FileSyncManager initialized "
            f"(max_entries={max_entries if max_entries > 0 else 'unlimited'})"
        )

    def register_file(
        self,
        doc_id: str,
        file_path: str | None,
        content: str,
        *,
        source_type: str = "file",
        source_id: str | None = None,
    ) -> FileMetadata:
        """Register the source file of an ingested document.

        Args:
            doc_id: Identifier of the document
            file_path: Absolute path of the source file, or None for a text without a file
            content: The content that was ingested
            source_type: "file" or the type of the connector that supplied the content
            source_id: Identifier of the connector

        Raises:
            ValueError: If file_path is not absolute
        """
        # Callers validate the path first. This check finds callers that do not.
        if file_path and not os.path.isabs(file_path):
            raise ValueError(
                f"Security violation: file_path must be absolute (got: {file_path})\n"
                "Validate the path with PathValidator before it is passed to FileSyncManager."
            )

        checksum = self._calculate_checksum(content)

        mtime = None
        size_bytes = len(content.encode("utf-8"))

        if file_path and os.path.exists(file_path):
            stat = os.stat(file_path)
            size_bytes = stat.st_size
            # The file can have changed since the caller read it. Without a modification time, the
            # next check compares the content.
            try:
                if self._file_checksum(file_path) == checksum:
                    mtime = stat.st_mtime
            except OSError as error:
                logger.warning(f"The source file of {doc_id} could not be read: {error}")

        metadata = FileMetadata(
            file_path=file_path,
            mtime=mtime,
            checksum=checksum,
            ingestion_time=datetime.now().timestamp(),
            size_bytes=size_bytes,
            doc_id=doc_id,
            source_type=source_type,
            source_id=source_id,
        )

        evicted_doc_id = None
        with self._lock:
            self.file_metadata[doc_id] = metadata

            if self.max_entries > 0 and len(self.file_metadata) > self.max_entries:
                oldest_doc_id = min(
                    self.file_metadata.keys(),
                    key=lambda k: self.file_metadata[k].ingestion_time,
                )
                del self.file_metadata[oldest_doc_id]
                evicted_doc_id = oldest_doc_id

        log_msg = f"Registered file: {doc_id} (path={file_path}, checksum={checksum[:8]}...)"
        if evicted_doc_id:
            log_msg += f", evicted oldest: {evicted_doc_id}"
        logger.info(log_msg)

        return metadata

    def check_file_sync(self, doc_id: str) -> dict[str, Any]:
        """Compare a cached document with its source file.

        Returns:
            Dictionary with ``in_sync``, ``reason`` and ``has_source_file``. If the content differs,
            it also contains the cached and current checksum and modification time.
        """
        with self._lock:
            if doc_id not in self.file_metadata:
                return {
                    "in_sync": False,
                    "reason": "Document not registered (no metadata)",
                    "has_source_file": False,
                }

            metadata = self.file_metadata[doc_id]

            if not metadata.file_path:
                return {
                    "in_sync": True,
                    "reason": (
                        "No source file (text-only document)"
                        if metadata.source_type == "file"
                        else f"External source registered via {metadata.source_type}"
                    ),
                    "has_source_file": False,
                    "source_type": metadata.source_type,
                    "source_id": metadata.source_id,
                }

            file_path = metadata.file_path
            cached_mtime = metadata.mtime
            cached_checksum = metadata.checksum

        # File access happens outside the lock, so that it does not block other threads.
        if not os.path.exists(file_path):
            return {
                "in_sync": False,
                "reason": f"Source file deleted: {file_path}",
                "has_source_file": False,
            }

        current_stat = os.stat(file_path)
        current_mtime = current_stat.st_mtime

        if current_mtime != cached_mtime:
            try:
                current_checksum = self._file_checksum(file_path)

                if current_checksum != cached_checksum:
                    return {
                        "in_sync": False,
                        "reason": "File content changed on disk",
                        "has_source_file": True,
                        "current_mtime": current_mtime,
                        "cached_mtime": cached_mtime,
                        "current_checksum": current_checksum,
                        "cached_checksum": cached_checksum,
                        "file_path": file_path,
                    }
                else:
                    with self._lock:
                        if doc_id in self.file_metadata:
                            self.file_metadata[doc_id].mtime = current_mtime
                    return {
                        "in_sync": True,
                        "reason": "Content unchanged (only the modification time differs)",
                        "has_source_file": True,
                    }
            except Exception as e:
                return {
                    "in_sync": False,
                    "reason": f"Error reading file: {e}",
                    "has_source_file": True,
                }

        return {
            "in_sync": True,
            "reason": "File unchanged since ingestion",
            "has_source_file": True,
            "mtime": cached_mtime,
            "checksum": cached_checksum,
        }

    def get_file_diff(
        self, doc_id: str, context_lines: int = 3, version_manager=None
    ) -> str | None:
        """Return the differences between the cached content and the source file.

        Args:
            doc_id: Identifier of the document
            context_lines: Number of unchanged lines around each difference
            version_manager: VersionManager with the cached content. Without it, the method returns
                a text that explains how to generate the differences

        Returns:
            Unified diff, or None if the file does not exist or an error occurs
        """
        with self._lock:
            if doc_id not in self.file_metadata:
                return None

            metadata = self.file_metadata[doc_id]
            file_path = metadata.file_path

        if not file_path or not os.path.exists(file_path):
            return None

        try:
            if version_manager is not None:
                diff = version_manager.diff_with_current_file(doc_id, context_lines=context_lines)
                return diff

            return (
                "[WARN]  Generating a diff requires a version_manager argument.\n\n"
                "Use one of these options:\n\n"
                "1. Pass version_manager:\n"
                f"   sync_manager.get_file_diff('{doc_id}', version_manager=vm)\n\n"
                "2. Call the version manager directly:\n"
                f"   version_manager.diff_with_current_file('{doc_id}')\n\n"
                "3. Call the MCP tool:\n"
                f"   diff_cached_file(file_id='{doc_id}')\n"
            )

        except Exception as e:
            logger.error(f"Could not generate the diff for {doc_id}: {e}")
            return None

    def track_or_diff_reread(
        self,
        session_id: str,
        file_path: str,
        content: str,
        force_full: bool = False,
    ) -> dict[str, Any]:
        """Return a file that a session reads again in full, as a diff or as a short marker."""
        with self._lock:
            return self._diff_tracker.read(session_id, file_path, content, force_full=force_full)

    def get_stale_documents(self) -> list[str]:
        """Return the IDs of the documents that differ from their source file."""
        with self._lock:
            doc_ids = list(self.file_metadata.keys())

        stale: list[str] = []
        for doc_id in doc_ids:
            sync_status = self.check_file_sync(doc_id)
            if not sync_status["in_sync"]:
                stale.append(doc_id)

        return stale

    def get_sync_summary(self) -> dict[str, Any]:
        """Return the sync status of all documents with counts and details."""
        with self._lock:
            total = len(self.file_metadata)
            items = list(self.file_metadata.items())

        in_sync = 0
        out_of_sync = 0
        no_source = 0
        details = []

        for doc_id, metadata in items:
            status = self.check_file_sync(doc_id)

            detail = {
                "doc_id": doc_id,
                "file_path": metadata.file_path,
                "in_sync": status["in_sync"],
                "reason": status.get("reason", ""),
                "source_type": metadata.source_type,
                "source_id": metadata.source_id,
            }
            details.append(detail)

            if not status.get("has_source_file"):
                no_source += 1
            elif status["in_sync"]:
                in_sync += 1
            else:
                out_of_sync += 1

        return {
            "total_documents": total,
            "in_sync": in_sync,
            "out_of_sync": out_of_sync,
            "no_source_file": no_source,
            "details": details,
        }

    def _calculate_checksum(self, content: str) -> str:
        """Return the MD5 checksum of a text without its byte order mark and type of line endings."""
        content = without_byte_order_mark(content).replace("\r\n", "\n").replace("\r", "\n")
        return hashlib.md5(content.encode("utf-8"), usedforsecurity=False).hexdigest()

    def _file_checksum(self, file_path: str) -> str:
        """Return the checksum of a file, read in the same way as by ``ingest_directory``."""
        return self._calculate_checksum(read_text_file(file_path))

    def compute_checksum(self, content: str) -> str:
        """Return the MD5 checksum of a text."""
        return self._calculate_checksum(content)

    def update_metadata(self, doc_id: str, file_path: str, content: str):
        """Register a document again after its content was ingested again. The source is kept."""
        with self._lock:
            known = self.file_metadata.get(doc_id)
        if known:
            self.register_file(
                doc_id,
                file_path,
                content,
                source_type=known.source_type,
                source_id=known.source_id,
            )
        else:
            self.register_file(doc_id, file_path, content)
        logger.info(f"Updated metadata for {doc_id}")

    def remove_metadata(self, doc_id: str):
        """Remove the metadata of a deleted document."""
        with self._lock:
            if doc_id in self.file_metadata:
                del self.file_metadata[doc_id]
                logger.info(f"Removed metadata for {doc_id}")

    def export_metadata(self) -> dict[str, dict]:
        """Return all metadata as dictionaries, for example to save them."""
        with self._lock:
            return {
                doc_id: {
                    "file_path": meta.file_path,
                    "mtime": meta.mtime,
                    "checksum": meta.checksum,
                    "ingestion_time": meta.ingestion_time,
                    "size_bytes": meta.size_bytes,
                    "doc_id": meta.doc_id,
                    "source_type": meta.source_type,
                    "source_id": meta.source_id,
                }
                for doc_id, meta in self.file_metadata.items()
            }

    def import_metadata(self, metadata_dict: dict[str, dict]):
        """Add metadata that export_metadata returned. The entry limit is not applied."""
        with self._lock:
            for doc_id, meta_dict in metadata_dict.items():
                self.file_metadata[doc_id] = FileMetadata(**meta_dict)

        logger.info(f"Imported metadata for {len(metadata_dict)} documents")

    def get_stats(self) -> dict[str, Any]:
        """Return the number, size and age of the entries and the limit."""
        with self._lock:
            total_entries = len(self.file_metadata)
            total_size_bytes = sum(meta.size_bytes for meta in self.file_metadata.values())

            if self.file_metadata:
                oldest_time = min(meta.ingestion_time for meta in self.file_metadata.values())
                newest_time = max(meta.ingestion_time for meta in self.file_metadata.values())
            else:
                oldest_time = None
                newest_time = None

            with_source = sum(1 for meta in self.file_metadata.values() if meta.file_path)
            text_only = total_entries - with_source

        return {
            "total_entries": total_entries,
            "max_entries_limit": self.max_entries if self.max_entries > 0 else "unlimited",
            "total_size_mb": total_size_bytes / (1024 * 1024),
            "entries_with_source_file": with_source,
            "text_only_entries": text_only,
            "oldest_entry_time": oldest_time,
            "newest_entry_time": newest_time,
            "approaching_limit": (
                total_entries / self.max_entries > 0.9 if self.max_entries > 0 else False
            ),
        }
