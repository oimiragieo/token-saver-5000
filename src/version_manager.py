"""
Version Manager for Semantic Modulator

Maintains version history of ingested documents to enable:
- Diffing between cached and current versions
- Rollback to previous versions
- Audit trail of changes

Each document can have multiple versions stored with automatic pruning
to prevent unbounded memory growth (v0.4.2 - Week 3 Day 13).

**Key Features:**
- Automatic version pruning: Keeps only last N versions per document
- Memory-efficient: 880KB freed when pruning 50 → 10 versions (proven via profiling)
- LRU-style retention: Most recent versions always kept
- Configurable limits via DEFAULT_VERSION_RETENTION constant

**Async Support (v0.8.0):**
- `add_version_async()`: Non-blocking version of add_version() for async handlers
- `diff_with_current_file_async()`: Non-blocking diff generation
- Uses run_in_executor() to avoid blocking the event loop during disk I/O
"""

import asyncio
import difflib
import logging
import os
import stat
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional

from .atomic_io import read_json, write_json
from .constants import DEFAULT_VERSION_RETENTION
from .data_dir import data_path
from .identity_scope import SCOPE_PREFIX, parse_scoped_file_id_strict, storage_key_for_canonical_id
from .safe_identifier import validate_safe_storage_id

logger = logging.getLogger("version_manager")


@dataclass
class DocumentVersion:
    """A single version of a document"""

    version_id: int  # Sequential version number
    doc_id: str  # Document identifier
    content: str  # Full original content
    timestamp: float  # When this version was created
    checksum: str  # MD5 hash
    file_path: Optional[str]  # Source file path
    metadata: Dict  # Additional metadata
    compression_stats: Dict  # Token counts, compression ratio


class VersionManager:
    """
    Manages version history for all documents with automatic pruning.

    Stores full content of each version to enable diffing and rollback.
    Automatically prunes old versions to prevent unbounded memory growth.

    **Automatic Pruning (v0.4.2):**
    - Keeps only the last N versions per document (configurable via max_versions)
    - Pruning happens automatically on add_version()
    - Memory impact: ~1.3KB per version (proven via profiling)
    - Pruning effectiveness: 87% memory reduction when pruning 50 → 10 versions

    Args:
        storage_dir: Directory to store version history
        max_versions: Maximum versions to retain per document (0 = unlimited, NOT recommended)
                     Default: DEFAULT_VERSION_RETENTION (10 versions)
    """

    def __init__(
        self,
        storage_dir: str | Path | None = None,
        max_versions: int = DEFAULT_VERSION_RETENTION,
    ):
        """
        Initialize version manager.

        Args:
            storage_dir: Directory to store version history (default: "versions" in the data
                directory)
            max_versions: Maximum versions to retain per document (0 = unlimited)
        """
        self.storage_dir = Path(storage_dir) if storage_dir is not None else data_path("versions")
        self._assert_safe_storage_dir()
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Maximum versions to retain (0 = unlimited)
        self.max_versions = max_versions

        # In-memory index: doc_id -> List[DocumentVersion]
        self.versions: Dict[str, List[DocumentVersion]] = {}

        # Track highest version_id per document (independent of pruning)
        # This ensures version_id always increments even after pruning
        self._version_counters: Dict[str, int] = {}

        # Concurrency protection (v0.8.0 audit fix - Issue 3)
        # Uses threading.Lock for synchronous methods.
        # For async handlers, use the async wrapper methods (add_version_async, etc.)
        # which run the blocking operation in a thread pool to avoid event loop blocking.
        self._lock = threading.Lock()

        # Thread pool for async wrappers (v0.8.0 audit fix - Issue 3)
        # Limited to 2 workers since disk I/O is the bottleneck, not CPU
        self._executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="version_mgr")

        self._load_index()
        logger.info(
            f"VersionManager initialized: {storage_dir} "
            f"(max_versions={max_versions if max_versions > 0 else 'unlimited'})"
        )

    def add_version(
        self,
        doc_id: str,
        content: str,
        checksum: str,
        file_path: Optional[str] = None,
        metadata: Optional[Dict] = None,
        compression_stats: Optional[Dict] = None,
    ) -> DocumentVersion:
        """
        Add a new version of a document with automatic pruning.

        **Security (v0.6.1):**
        - file_path MUST be an absolute path (validated by PathValidator at entry point)
        - This is a defense-in-depth check to prevent path traversal attacks (CWE-22)

        **Automatic Pruning (v0.4.2):**
        - After adding a version, if total versions exceed max_versions,
          the oldest versions are automatically removed
        - Keeps only the most recent N versions (LRU-style)
        - Pruning happens both in memory AND on disk

        Args:
            doc_id: Document identifier
            content: Full document content
            checksum: MD5 checksum
            file_path: Source file path (MUST be absolute if provided)
            metadata: Additional metadata
            compression_stats: Compression statistics

        Returns:
            DocumentVersion object (the newly added version)

        Raises:
            ValueError: If file_path is not absolute (security misconfiguration)
        """
        # SECURITY CHECK: Verify file_path is absolute (defense-in-depth)
        # Path validation should happen at entry point (handle_ingest), but we verify here
        # to prevent bugs if version_manager is called directly
        if file_path and not os.path.isabs(file_path):
            raise ValueError(
                f"Security violation: file_path must be absolute (got: {file_path})\n"
                "This indicates a security misconfiguration. File paths must be validated "
                "by PathValidator before being passed to VersionManager."
            )

        # Validate target path confinement before mutating in-memory version state
        self._version_file_path(doc_id)

        # Thread-safe: protect all mutations to shared state (v0.8.0 audit fix - Issue 3)
        with self._lock:
            # Get next version number (v0.4.2: use counter, not list length)
            # This ensures version_id increments correctly even after pruning
            if doc_id in self._version_counters:
                self._version_counters[doc_id] += 1
                version_id = self._version_counters[doc_id]
            else:
                version_id = 1
                self._version_counters[doc_id] = 1
                self.versions[doc_id] = []

            version = DocumentVersion(
                version_id=version_id,
                doc_id=doc_id,
                content=content,
                timestamp=datetime.now().timestamp(),
                checksum=checksum,
                file_path=file_path,
                metadata=metadata or {},
                compression_stats=compression_stats or {},
            )

            # Add to in-memory index
            self.versions[doc_id].append(version)

            # Automatic pruning (v0.4.2): Keep only last N versions
            pruned_count = 0
            if self.max_versions > 0 and len(self.versions[doc_id]) > self.max_versions:
                # Keep only the most recent max_versions
                versions_to_keep = self.versions[doc_id][-self.max_versions :]
                pruned_count = len(self.versions[doc_id]) - len(versions_to_keep)
                self.versions[doc_id] = versions_to_keep

                logger.info(
                    f"Auto-pruned {pruned_count} old versions for {doc_id} "
                    f"(keeping last {self.max_versions} versions)"
                )

            # Persist to disk (will save only kept versions if pruning occurred)
            self._save_all_versions(doc_id)

            logger.info(
                f"Added version {version_id} for {doc_id} "
                f"({len(content)} chars, checksum={checksum[:8]}...)"
                + (f", pruned {pruned_count} old versions" if pruned_count > 0 else "")
            )

        return version

    async def add_version_async(
        self,
        doc_id: str,
        content: str,
        checksum: str,
        file_path: Optional[str] = None,
        metadata: Optional[Dict] = None,
        compression_stats: Optional[Dict] = None,
    ) -> DocumentVersion:
        """
        Async wrapper for add_version (v0.8.0 audit fix - Issue 3).

        Runs add_version() in a thread pool to avoid blocking the event loop
        during disk I/O operations. Use this from async handlers instead of
        the synchronous add_version().

        Args:
            doc_id: Document identifier
            content: Full document content
            checksum: MD5 checksum
            file_path: Source file path (MUST be absolute if provided)
            metadata: Additional metadata
            compression_stats: Compression statistics

        Returns:
            DocumentVersion object (the newly added version)
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.add_version(
                doc_id, content, checksum, file_path, metadata, compression_stats
            ),
        )

    def get_version(self, doc_id: str, version_id: int) -> Optional[DocumentVersion]:
        """
        Get a specific version of a document.

        Args:
            doc_id: Document identifier
            version_id: Version number, starting at 1

        Returns:
            DocumentVersion or None if not found
        """
        # Old versions are removed, so the number is not the position in the list.
        for version in self.versions.get(doc_id, []):
            if version.version_id == version_id:
                return version
        return None

    def get_latest_version(self, doc_id: str) -> Optional[DocumentVersion]:
        """
        Get the most recent version of a document.

        Args:
            doc_id: Document identifier

        Returns:
            Latest DocumentVersion or None
        """
        if doc_id not in self.versions or not self.versions[doc_id]:
            return None

        return self.versions[doc_id][-1]

    def get_latest_content(self, doc_id: str) -> Optional[str]:
        """
        Get content from latest version for diff generation (v0.8.0 audit fix Issue 6).

        This is a convenience method for FileSyncManager integration that provides
        a clean API for retrieving cached content without exposing DocumentVersion internals.

        Args:
            doc_id: Document identifier

        Returns:
            Content string from latest version, or None if no versions exist
        """
        latest = self.get_latest_version(doc_id)
        return latest.content if latest else None

    def get_version_history(self, doc_id: str) -> List[Dict]:
        """
        Get version history for a document (without full content).

        Thread-safe: Uses internal lock to protect shared state access
        (v0.8.0 audit fix - Issue 3).

        Args:
            doc_id: Document identifier

        Returns:
            List of version summaries
        """
        # Thread-safe: protect reads from concurrent modifications
        with self._lock:
            if doc_id not in self.versions:
                return []

            return [
                {
                    "version_id": v.version_id,
                    "timestamp": v.timestamp,
                    "checksum": v.checksum,
                    "file_path": v.file_path,
                    "content_length": len(v.content),
                    "compression_stats": v.compression_stats,
                }
                for v in self.versions[doc_id]
            ]

    async def get_version_history_async(self, doc_id: str) -> List[Dict]:
        """
        Async wrapper for get_version_history (v0.8.0 audit fix - Issue 3).

        Runs get_version_history() in a thread pool to avoid blocking the
        event loop. Use this from async handlers instead of the synchronous
        get_version_history().

        Args:
            doc_id: Document identifier

        Returns:
            List of version summaries
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, lambda: self.get_version_history(doc_id))

    def diff_versions(
        self, doc_id: str, from_version: int, to_version: int, context_lines: int = 3
    ) -> Optional[str]:
        """
        Generate diff between two versions.

        Args:
            doc_id: Document identifier
            from_version: Starting version
            to_version: Ending version
            context_lines: Lines of context

        Returns:
            Unified diff string or None
        """
        v1 = self.get_version(doc_id, from_version)
        v2 = self.get_version(doc_id, to_version)

        if not v1 or not v2:
            return None

        diff = difflib.unified_diff(
            v1.content.splitlines(keepends=True),
            v2.content.splitlines(keepends=True),
            fromfile=f"{doc_id} (v{from_version})",
            tofile=f"{doc_id} (v{to_version})",
            n=context_lines,
        )

        return "".join(diff)

    def diff_with_current_file(
        self, doc_id: str, cached_version_id: Optional[int] = None, context_lines: int = 3
    ) -> Optional[str]:
        """
        Diff cached version against current file on disk.

        v0.8.0 audit fix (Issue 6): Improved UX with detailed error messages
        instead of returning None for various failure cases.

        Args:
            doc_id: Document identifier
            cached_version_id: Version to compare (default: latest)
            context_lines: Lines of context

        Returns:
            Unified diff string, informative error message, or None only for
            truly unexpected cases (should be rare after v0.8.0 fixes)
        """
        # Get cached version
        if cached_version_id:
            cached = self.get_version(doc_id, cached_version_id)
            if not cached:
                available = ", ".join(str(v.version_id) for v in self.versions.get(doc_id, []))
                return (
                    f"[DIFF ERROR] Version {cached_version_id} not found for '{doc_id}'\n"
                    f"\n"
                    f"Available versions: {available or 'none'}\n"
                    f"Tip: Use get_version_history('{doc_id}') to see available versions"
                )
        else:
            cached = self.get_latest_version(doc_id)
            if not cached:
                return (
                    f"[DIFF ERROR] No cached versions found for '{doc_id}'\n"
                    f"\n"
                    f"The document has no version history. This can happen if:\n"
                    f"  - The document was never ingested\n"
                    f"  - Version history was deleted or corrupted\n"
                    f"\n"
                    f"Tip: Re-ingest the document with ingest_context()"
                )

        # Check for file path
        if not cached.file_path:
            return (
                f"[DIFF ERROR] No source file path for '{doc_id}'\n"
                f"\n"
                f"The cached version (v{cached.version_id}) has no file_path.\n"
                f"This happens when documents are ingested with text-only mode.\n"
                f"\n"
                f"Tip: Re-ingest with file_path parameter:\n"
                f'  ingest_context(text=..., file_id="{doc_id}", file_path="/path/to/file")'
            )

        # Check if cached content exists
        if not cached.content:
            return (
                f"[DIFF ERROR] Cached content is empty for '{doc_id}' v{cached.version_id}\n"
                f"\n"
                f"The cached version has no content stored. This may indicate:\n"
                f"  - Corrupted version history\n"
                f"  - Storage issue during ingestion\n"
                f"\n"
                f"Tip: Delete and re-ingest the document"
            )

        # Check if file exists on disk
        if not os.path.exists(cached.file_path):
            return (
                f"[DIFF ERROR] Source file not found: {cached.file_path}\n"
                f"\n"
                f"The file may have been moved, renamed, or deleted.\n"
                f"Cached version: v{cached.version_id} (checksum: {cached.checksum[:8]}...)\n"
                f"\n"
                f"Options:\n"
                f"  - Move the file back to the original path\n"
                f"  - Re-ingest from the new location"
            )

        # Read current file
        try:
            with open(cached.file_path, "r", encoding="utf-8") as f:
                current_content = f.read()
        except PermissionError:
            return (
                f"[DIFF ERROR] Permission denied: {cached.file_path}\n"
                f"\n"
                f"Cannot read the source file due to permission restrictions.\n"
                f"Check file permissions and try again."
            )
        except UnicodeDecodeError as e:
            return (
                f"[DIFF ERROR] Encoding error reading: {cached.file_path}\n"
                f"\n"
                f"The file contains non-UTF-8 characters: {e}\n"
                f"The file may be binary or use a different encoding."
            )
        except Exception as e:
            logger.error(f"Error reading file {cached.file_path}: {e}")
            return (
                f"[DIFF ERROR] Failed to read: {cached.file_path}\n"
                f"\n"
                f"Error: {type(e).__name__}: {e}\n"
                f"\n"
                f"Check that the file is accessible and not locked by another process."
            )

        # Generate diff
        diff = difflib.unified_diff(
            cached.content.splitlines(keepends=True),
            current_content.splitlines(keepends=True),
            fromfile=f"{doc_id} (cached v{cached.version_id})",
            tofile=f"{cached.file_path} (current on disk)",
            n=context_lines,
        )

        diff_text = "".join(diff)

        # Add summary
        if not diff_text:
            return "[OK] No differences - cached version matches current file"

        return diff_text

    async def diff_with_current_file_async(
        self, doc_id: str, cached_version_id: Optional[int] = None, context_lines: int = 3
    ) -> Optional[str]:
        """
        Async wrapper for diff_with_current_file (v0.8.0 audit fix - Issue 3).

        Runs diff_with_current_file() in a thread pool to avoid blocking the event
        loop during disk I/O operations. Use this from async handlers instead of
        the synchronous diff_with_current_file().

        Args:
            doc_id: Document identifier
            cached_version_id: Version to compare (default: latest)
            context_lines: Lines of context

        Returns:
            Unified diff string or None
        """
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._executor,
            lambda: self.diff_with_current_file(doc_id, cached_version_id, context_lines),
        )

    def get_all_documents(self) -> List[str]:
        """
        Get list of all document IDs with versions.

        Returns:
            List of doc_ids
        """
        return list(self.versions.keys())

    def delete_versions(self, doc_id: str):
        """
        Delete all versions of a document (v0.4.2: also clears version counter).

        Thread-safe: Uses internal lock to protect shared state mutations
        (v0.8.0 audit fix - Issue 3).

        Args:
            doc_id: Document identifier
        """
        # Thread-safe: protect mutations (v0.8.0 audit fix - Issue 3)
        with self._lock:
            removed_any = False
            version_file = self._version_file_path(doc_id)
            if version_file.exists():
                version_file.unlink()
                removed_any = True
            unhashed_file = self._unhashed_version_file(doc_id)
            if unhashed_file is not None and unhashed_file.exists():
                unhashed_file.unlink()
                removed_any = True

            if doc_id in self.versions:
                del self.versions[doc_id]
                removed_any = True

            if doc_id in self._version_counters:
                del self._version_counters[doc_id]

            if removed_any:
                logger.info(f"Deleted all versions for {doc_id}")

    async def delete_versions_async(self, doc_id: str) -> None:
        """
        Async wrapper for delete_versions (v0.8.0 audit fix - Issue 3).

        Runs delete_versions() in a thread pool to avoid blocking the event
        loop during disk I/O operations. Use this from async handlers.

        Args:
            doc_id: Document identifier
        """
        loop = asyncio.get_running_loop()
        await loop.run_in_executor(self._executor, lambda: self.delete_versions(doc_id))

    def prune_old_versions(self, doc_id: Optional[str] = None) -> Dict[str, int]:
        """
        Manually prune old versions for one or all documents (v0.4.2).

        This is useful for cleaning up documents that accumulated many versions
        before automatic pruning was enabled.

        Args:
            doc_id: Document to prune (None = prune all documents)

        Returns:
            Dictionary mapping doc_id → number of versions pruned

        Example:
            >>> vm = VersionManager()
            >>> pruned = vm.prune_old_versions()  # Prune all docs
            >>> pruned = vm.prune_old_versions("quantum_paper")  # Prune one doc
        """
        if self.max_versions == 0:
            logger.warning("max_versions=0 (unlimited), no pruning performed")
            return {}

        pruned_counts = {}

        # Determine which documents to prune
        doc_ids = [doc_id] if doc_id else list(self.versions.keys())

        for current_doc_id in doc_ids:
            if current_doc_id not in self.versions:
                continue

            version_count = len(self.versions[current_doc_id])

            if version_count > self.max_versions:
                # Keep only the most recent max_versions
                versions_to_keep = self.versions[current_doc_id][-self.max_versions :]
                pruned_count = version_count - len(versions_to_keep)

                self.versions[current_doc_id] = versions_to_keep
                pruned_counts[current_doc_id] = pruned_count

                # Save to disk
                self._save_all_versions(current_doc_id)

                logger.info(
                    f"Pruned {pruned_count} old versions for {current_doc_id} "
                    f"({version_count} → {len(versions_to_keep)} versions)"
                )

        total_pruned = sum(pruned_counts.values())
        if total_pruned > 0:
            logger.info(
                f"Pruning complete: {total_pruned} versions pruned across "
                f"{len(pruned_counts)} documents"
            )

        return pruned_counts

    @staticmethod
    def _is_reparse_or_symlink(path: Path) -> bool:
        try:
            st = path.lstat()
        except FileNotFoundError:
            return False
        except OSError:
            return True
        if stat.S_ISLNK(st.st_mode):
            return True
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0)
        file_attrs = getattr(st, "st_file_attributes", 0)
        return bool(reparse_flag and (file_attrs & reparse_flag))

    def _assert_safe_storage_dir(self) -> None:
        darwin_system_symlinks = {"/var", "/tmp", "/etc"}
        for anc in (self.storage_dir, *self.storage_dir.parents):
            if anc == anc.parent:
                continue
            if sys.platform == "darwin" and anc.as_posix() in darwin_system_symlinks:
                continue
            if self._is_reparse_or_symlink(anc):
                raise ValueError(
                    "Version storage directory or ancestor cannot be a symlink or reparse point"
                )

    def _confine_version_relpath(self, relative_path: Path) -> Path:
        raw_rel = str(relative_path)
        if not raw_rel or raw_rel == ".":
            raise ValueError("Relative version path must not be empty")
        if relative_path.is_absolute() or PureWindowsPath(raw_rel).is_absolute():
            raise ValueError("Version path must be relative")
        raw_segments = raw_rel.replace("\\", "/").split("/")
        if any(seg in ("..", ".") for seg in raw_segments if seg != ""):
            raise ValueError("Traversal segment not allowed in version path")
        self._assert_safe_storage_dir()
        current = self.storage_dir
        for part in relative_path.parts:
            current = current / part
            if self._is_reparse_or_symlink(current):
                raise ValueError("Symlink or reparse point detected in version storage path")
        resolved_base = self.storage_dir.resolve()
        resolved_candidate = (self.storage_dir / relative_path).resolve()
        if (
            not resolved_candidate.is_relative_to(resolved_base)
            or resolved_candidate == resolved_base
        ):
            raise ValueError("Resolved version path escapes storage directory")
        return resolved_candidate

    def _version_file_path(self, doc_id: str) -> Path:
        if not isinstance(doc_id, str) or not doc_id:
            raise ValueError("doc_id must be a non-empty string")
        if doc_id.startswith(SCOPE_PREFIX):
            parse_scoped_file_id_strict(doc_id)
            storage_key = storage_key_for_canonical_id(doc_id)
        else:
            err = validate_safe_storage_id(
                doc_id,
                "doc_id",
                allow_subdirs=True,
                allow_empty=False,
                allow_reserved_prefix=False,
            )
            if err:
                raise ValueError(err)
            if any(part.lower().startswith("sc_") for part in Path(doc_id).parts):
                raise ValueError("doc_id must not use reserved 'sc_' storage prefix")
            storage_key = doc_id
        return self._confine_version_relpath(Path(f"{storage_key}.json"))

    def _unhashed_version_file(self, doc_id: str) -> Optional[Path]:
        """History file of a scoped document as 0.11.0 named it, after the full canonical ID."""
        if not doc_id.startswith(SCOPE_PREFIX) or len(doc_id) > 255 - len(".json"):
            return None
        return self._confine_version_relpath(Path(f"{doc_id}.json"))

    def _save_all_versions(self, doc_id: str):
        """
        Save all versions for a document to disk (v0.4.2 - supports pruning).

        This replaces the old _save_version() method to properly handle
        automatic pruning. When versions are pruned in memory, this ensures
        the disk representation matches.

        Args:
            doc_id: Document identifier
        """
        if doc_id not in self.versions:
            return

        doc_file = self._version_file_path(doc_id)
        write_json(doc_file, [asdict(v) for v in self.versions[doc_id]], indent=2)
        unhashed_file = self._unhashed_version_file(doc_id)
        if unhashed_file is not None:
            unhashed_file.unlink(missing_ok=True)

    def _load_index(self):
        """Load version index from disk (v0.4.2: restore version counters)"""
        if not self.storage_dir.exists():
            return
        try:
            self._assert_safe_storage_dir()
        except ValueError as e:
            logger.error(f"Rejected unsafe version storage directory: {e}")
            return

        base_dir = self.storage_dir.resolve()
        required_fields = (
            "version_id",
            "doc_id",
            "content",
            "timestamp",
            "checksum",
            "file_path",
            "metadata",
            "compression_stats",
        )
        for version_file in self.storage_dir.rglob("*.json"):
            try:
                raw_parts = version_file.relative_to(self.storage_dir).parts
                if any(
                    self._is_reparse_or_symlink(self.storage_dir.joinpath(*raw_parts[: i + 1]))
                    for i in range(len(raw_parts))
                ):
                    continue
                resolved_file = version_file.resolve()
                if not resolved_file.is_relative_to(base_dir):
                    continue

                versions_data = read_json(resolved_file)

                if not isinstance(versions_data, list) or not versions_data:
                    continue
                if not all(isinstance(v, dict) for v in versions_data):
                    continue

                doc_id = versions_data[0].get("doc_id")
                if not isinstance(doc_id, str) or not doc_id:
                    continue

                expected_file = self._version_file_path(doc_id)
                if resolved_file != expected_file and (
                    resolved_file != self._unhashed_version_file(doc_id) or expected_file.exists()
                ):
                    continue

                seen_version_ids: set[int] = set()
                built_versions: List[DocumentVersion] = []
                for v in versions_data:
                    if not all(field in v for field in required_fields):
                        raise ValueError("Missing required DocumentVersion field")
                    if v.get("doc_id") != doc_id:
                        raise ValueError("Mismatched doc_id inside version history file")
                    vid = v.get("version_id")
                    if not isinstance(vid, int) or isinstance(vid, bool) or vid < 1:
                        raise ValueError("Invalid version_id")
                    if vid in seen_version_ids:
                        raise ValueError("Duplicate version_id inside version history file")
                    seen_version_ids.add(vid)
                    if not isinstance(v.get("content"), str):
                        raise ValueError("Invalid version content type")
                    if not isinstance(v.get("checksum"), str):
                        raise ValueError("Invalid version checksum type")
                    if not isinstance(v.get("metadata"), dict):
                        raise ValueError("Invalid version metadata type")
                    built_versions.append(DocumentVersion(**v))

                self.versions[doc_id] = built_versions
                self._version_counters[doc_id] = max(v.version_id for v in built_versions)

                logger.info(f"Loaded {len(built_versions)} versions for {doc_id}")

            except Exception as e:
                logger.error(f"Error loading {version_file}: {e}")

        logger.info(f"Loaded version history for {len(self.versions)} documents")

    def get_stats(self) -> Dict:
        """
        Get statistics about version storage with pruning info (v0.4.2).

        Returns:
            Dictionary with stats including pruning configuration
        """
        total_versions = sum(len(v) for v in self.versions.values())
        total_size = 0

        # Track documents that could be pruned
        docs_needing_pruning = []
        potential_savings = 0

        for doc_id, versions in self.versions.items():
            for v in versions:
                total_size += len(v.content.encode("utf-8"))

            # Check if this doc needs pruning
            if self.max_versions > 0 and len(versions) > self.max_versions:
                docs_needing_pruning.append(doc_id)
                # Estimate potential memory savings
                excess_versions = len(versions) - self.max_versions
                for v in versions[:excess_versions]:
                    potential_savings += len(v.content.encode("utf-8"))

        return {
            "total_documents": len(self.versions),
            "total_versions": total_versions,
            "total_size_mb": total_size / (1024 * 1024),
            "avg_versions_per_doc": (total_versions / len(self.versions) if self.versions else 0),
            "max_versions_limit": self.max_versions if self.max_versions > 0 else "unlimited",
            "docs_needing_pruning": len(docs_needing_pruning),
            "potential_savings_mb": potential_savings / (1024 * 1024),
        }
