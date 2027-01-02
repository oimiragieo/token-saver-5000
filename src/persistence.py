"""Storage of documents, AFM conversations and file sync metadata.

Documents are stored in ChromaDB when it is installed and in JSON files otherwise. Documents that
were stored as JSON before ChromaDB was installed stay available and move to ChromaDB when they are
saved again. JSON documents that keep their vectors in a separate NumPy file can be read as well.
Pickle files are rejected, because loading them can run arbitrary code.
"""

import logging
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .atomic_io import read_json, write_json
from .data_dir import data_path
from .document_codec import deserialize_chunks, serialize_chunks
from .identity_scope import (
    SCOPE_PREFIX,
    compose_scoped_file_id,
    display_file_id,
    has_scope,
    parse_scoped_file_id_strict,
    scope_matches,
    storage_key_for_canonical_id,
)
from .persistence_afm import AFMHistoryFiles
from .persistence_chroma import ChromaDocuments
from .safe_identifier import validate_safe_storage_id, validate_scope_value

# In version 3, one file contains the text, the graph and the vectors. Documents of earlier versions
# keep the vectors in a separate file.
DOCUMENT_FORMAT_VERSION = 3
_CHROMA_LOCK = threading.Lock()
_SIDECAR_SUFFIXES = ("_graph", "_chunks", "_chunks.ids", "_embeddings.ids")
# Graph of a ChromaDB revision
_REVISION_GRAPH = re.compile(r"rev_[0-9a-f]{48}_graph\.json")

logger = logging.getLogger("persistence")

try:
    import chromadb
    from chromadb.config import Settings

    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logger.info("ChromaDB is not installed. Documents are stored as JSON files.")


class NameInUseError(ValueError):
    """The file name of a document belongs to a data file of another document."""


class PersistenceManager(AFMHistoryFiles, ChromaDocuments):
    """Stores documents in ChromaDB or JSON files, and conversations and metadata in JSON files."""

    def __init__(self, storage_dir: str | Path | None = None):
        """Open the storage, and use JSON files if ChromaDB cannot be initialized.

        Args:
            storage_dir: Directory for all files. The default is the data directory
        """
        self.storage_dir = Path(storage_dir) if storage_dir is not None else data_path()
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.use_chromadb = CHROMADB_AVAILABLE
        self.chroma_client = None

        if self.use_chromadb:
            try:
                self.chroma_client = chromadb.PersistentClient(
                    path=str(self.storage_dir / "chromadb"),
                    settings=Settings(anonymized_telemetry=False),
                )
                logger.info(f"ChromaDB initialized at {self.storage_dir}/chromadb")
            except Exception as e:
                logger.warning(f"Could not initialize ChromaDB, using JSON files instead: {e}")
                self.use_chromadb = False
                self.chroma_client = None
            else:
                # Windows does not delete files that are open, so a folder can be left from before.
                self._remove_unused_indexes()

        self.documents_dir = self.storage_dir / "documents"
        self.documents_dir.mkdir(exist_ok=True)

        self.afm_dir = self.storage_dir / "afm_history"
        self.afm_dir.mkdir(exist_ok=True)

        if not self.use_chromadb:
            count = sum(1 for _ in self.documents_dir.glob("*.chroma"))
            if count:
                logger.warning(
                    f"{count} documents are stored in ChromaDB and are not available, because "
                    "ChromaDB is not installed or cannot be opened. Install it with "
                    "pip install 'gotcontext-server[chromadb]'."
                )

        logger.info(f"Persistence manager initialized (ChromaDB: {self.use_chromadb})")

    def _resolve_document_identity(
        self,
        file_id: str,
        *,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> tuple[str | None, str]:
        if not isinstance(file_id, str) or not file_id:
            return None, "file_id must be a non-empty string"
        if file_id.startswith(SCOPE_PREFIX):
            if any(v is not None for v in (workspace_id, user_id, agent_id, session_id)):
                return None, "scoped file_id cannot be combined with explicit scope arguments"
            try:
                parse_scoped_file_id_strict(file_id)
            except ValueError as exc:
                return None, str(exc)
            canonical_id = file_id
        else:
            id_error = validate_safe_storage_id(
                file_id,
                "file_id",
                allow_subdirs=True,
                allow_empty=False,
                allow_reserved_prefix=False,
            )
            if id_error:
                return None, id_error
            for field_name, val in (
                ("workspace_id", workspace_id),
                ("user_id", user_id),
                ("agent_id", agent_id),
                ("session_id", session_id),
            ):
                if val is not None:
                    scope_err = validate_scope_value(val, field_name)
                    if scope_err:
                        return None, scope_err
            canonical_id = compose_scoped_file_id(
                file_id,
                workspace_id=workspace_id,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
            )
        return canonical_id, storage_key_for_canonical_id(canonical_id)

    _serialize_chunks_safe = staticmethod(serialize_chunks)
    _deserialize_chunks_safe = staticmethod(deserialize_chunks)

    def save_document(
        self,
        file_id: str,
        chunks: dict[str, Any],
        graph_data: dict[str, Any],
        metadata: dict[str, Any],
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> bool:
        """Save a document and replace an earlier version of it.

        Args:
            file_id: Identifier of the document
            chunks: ``SemanticNode`` objects by node ID
            graph_data: Data of the NetworkX graph
            metadata: Metadata of the document

        Returns:
            False if the identifier is not valid or the document could not be saved. The log
            contains the reason
        """
        # Check file_id before it becomes part of a path. Only scoped identifiers are
        # percent-encoded. An identifier without a scope could otherwise leave documents_dir.
        canonical_id, storage_key_or_err = self._resolve_document_identity(
            file_id,
            workspace_id=workspace_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        if canonical_id is None:
            logger.error(f"Rejected unsafe file_id for save_document: {storage_key_or_err}")
            return False

        try:
            if self.use_chromadb:
                with _CHROMA_LOCK:
                    saved = self._save_document_chromadb(canonical_id, chunks, graph_data, metadata)
                    if saved:
                        self._remove_replaced_json(canonical_id)
                    return saved
            else:
                return self._save_document_json(canonical_id, chunks, graph_data, metadata)
        except Exception as e:
            logger.error(f"Failed to save document {storage_key_or_err}: {e}", exc_info=True)
            return False

    def _unhashed_scoped_files(self, file_id: str) -> list[Path]:
        """Return the files of a scoped document that are named after its identifier, not its hash."""
        if not file_id.startswith(SCOPE_PREFIX) or len(file_id) > 255 - len("_chunks.ids.json"):
            return []
        return [
            self._confine_path(self.documents_dir, Path(f"{file_id}{suffix}"))
            for suffix in (".json", "_chunks.npz", "_chunks.ids.json")
        ]

    def _json_read_key(self, file_id: str) -> str:
        """Return the file name of a stored JSON document without its extension."""
        storage_key = storage_key_for_canonical_id(file_id)
        old_files = self._unhashed_scoped_files(file_id)
        if old_files and old_files[0].exists():
            if not self._json_document_path(storage_key).exists():
                return file_id
        return storage_key

    def _json_document_path(self, storage_key: str) -> Path:
        path = self._confine_path(self.documents_dir, Path(f"{storage_key}.json"))
        if storage_key.lower().endswith(_SIDECAR_SUFFIXES) and path.exists():
            payload = read_json(path)
            if (
                not isinstance(payload, dict)
                or payload.get("file_id") != storage_key
                or "chunks" not in payload
            ):
                raise NameInUseError(
                    f"The name {storage_key} is used by a data file of another document"
                )
        return path

    def _is_stored_in(self, file_id: str, path: Path) -> bool:
        """Whether a JSON file is the file of this document. ``./a`` and ``a`` have the same file."""
        if self._resolve_document_identity(file_id)[0] != file_id:
            return False
        try:
            return self._json_document_path(file_id).resolve() == path
        except (OSError, ValueError):
            return False

    def _is_json_newer(self, file_id: str) -> bool:
        """Whether the JSON file of a document is newer than its version in ChromaDB.

        This is the case when the document was saved while ChromaDB was not installed.
        """
        try:
            json_file = self._json_document_path(self._json_read_key(file_id))
            manifest = self._chroma_manifest(file_id)
            return json_file.stat().st_mtime_ns > manifest.stat().st_mtime_ns
        except (OSError, ValueError):
            return False

    def _remove_replaced_json(self, file_id: str) -> None:
        """Remove the JSON files of a document after it was saved in ChromaDB."""
        try:
            for path in self._stored_json_files(file_id):
                if path.suffix != ".pkl":
                    path.unlink(missing_ok=True)
        except (OSError, ValueError) as error:
            logger.warning(f"Could not remove the replaced JSON file of {file_id}: {error}")

    def _stored_json_files(self, file_id: str) -> list[Path]:
        """Return the existing files of a document outside ChromaDB."""
        key = storage_key_for_canonical_id(file_id)
        try:
            paths = self._json_document_files(key) + self._unhashed_scoped_files(file_id)
        except NameInUseError:
            return []
        return [path for path in paths if path.exists()]

    def _save_document_json(
        self,
        file_id: str,
        chunks: dict[str, Any],
        graph_data: dict[str, Any],
        metadata: dict[str, Any],
    ) -> bool:
        """Write text, graph and vectors to one file, which replaces the previous file in one step."""
        storage_key = storage_key_for_canonical_id(file_id)
        try:
            doc_file = self._json_document_path(storage_key)
            data = {
                "_format_version": DOCUMENT_FORMAT_VERSION,
                "file_id": file_id,
                "chunks": self._serialize_chunks_safe(chunks),
                "graph_data": graph_data,
                "metadata": metadata,
            }
            self._atomic_write_json(doc_file, data, base_dir=self.documents_dir)
            for old_file in self._unhashed_scoped_files(file_id):
                old_file.unlink(missing_ok=True)
            logger.info(f"Saved document {storage_key} to JSON ({len(chunks)} nodes)")
            return True

        except Exception as e:
            logger.error(f"JSON save failed for {storage_key}: {e}")
            return False

    def load_document(
        self,
        file_id: str,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Return a stored document with the keys ``chunks``, ``graph_data`` and ``metadata``.

        The result is None if the document does not exist or cannot be loaded. Errors are logged.
        """
        # Check file_id before it becomes part of a path, as in save_document.
        canonical_id, storage_key_or_err = self._resolve_document_identity(
            file_id,
            workspace_id=workspace_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        if canonical_id is None:
            logger.error(f"Rejected unsafe file_id for load_document: {storage_key_or_err}")
            return None

        try:
            if self.use_chromadb:
                with _CHROMA_LOCK:
                    if not self._is_json_newer(canonical_id):
                        document = self._load_document_chromadb(canonical_id)
                        if document is not None:
                            return document
            return self._load_document_json(canonical_id)
        except Exception as e:
            logger.error(f"Failed to load document {storage_key_or_err}: {e}", exc_info=True)
            return None

    def _load_document_json(self, file_id: str) -> dict[str, Any] | None:
        """Return a document from its JSON file, or None if it cannot be loaded.

        Raises:
            ValueError: If the document is invalid or only a pickle file exists for it
        """
        storage_key = storage_key_for_canonical_id(file_id)
        try:
            storage_key = self._json_read_key(file_id)
            json_file = self._json_document_path(storage_key)
            embeddings_file = self._confine_path(
                self.documents_dir, Path(f"{storage_key}_chunks.npz")
            )
            ids_file = self._confine_path(
                self.documents_dir, Path(f"{storage_key}_chunks.ids.json")
            )
            legacy_pickle = self._confine_path(self.documents_dir, Path(f"{storage_key}.pkl"))
        except (OSError, ValueError) as e:
            logger.error(f"Rejected unsafe path for load_document {storage_key}: {e}")
            return None

        try:
            if json_file.exists():
                data = read_json(json_file)

                if (file_id.startswith(SCOPE_PREFIX) or storage_key.startswith("sc_")) and (
                    data.get("file_id") != file_id
                ):
                    logger.error(f"The file {storage_key} belongs to a different document")
                    return None

                # Documents before version 3 keep the vectors in separate files. These files can
                # remain after the document is saved again, so the format version decides.
                if (
                    data.get("_format_version", 2) < DOCUMENT_FORMAT_VERSION
                    and embeddings_file.exists()
                ):
                    with np.load(embeddings_file, allow_pickle=False) as vectors:
                        embeddings = vectors["embeddings"]
                        if ids_file.exists():
                            ids = read_json(ids_file)
                        elif "ids" in vectors.files:
                            ids = vectors["ids"].tolist()
                        else:
                            ids = list(data.get("chunks", {}))
                    if not isinstance(ids, list) or len(ids) != len(embeddings):
                        raise ValueError("The numbers of stored vectors and node IDs are different")
                    for node_id, embedding in zip(ids, embeddings, strict=True):
                        if str(node_id) in data.get("chunks", {}):
                            data["chunks"][str(node_id)]["embedding"] = embedding

                if "chunks" in data:
                    data["chunks"] = self._deserialize_chunks_safe(data["chunks"])

                logger.info(
                    f"Loaded document {file_id} from JSON ({len(data.get('chunks', {}))} nodes)"
                )
                return data

            # Loading a pickle file can run arbitrary code (CWE-502), so it is rejected.
            elif legacy_pickle.exists():
                raise ValueError(
                    f"The document '{file_id}' is stored as a pickle file.\n"
                    f"  File: {legacy_pickle}\n"
                    f"\n"
                    f"The server does not load pickle files, because they can run arbitrary code.\n"
                    f"Convert the file to the current format:\n"
                    f"\n"
                    f"  python scripts/migrate_pickle.py\n"
                    f"\n"
                    f"Or delete the file and ingest the document again."
                )

            return None

        except ValueError:
            # load_document logs the reason.
            raise
        except Exception as e:
            logger.error(f"JSON load failed for {file_id}: {e}")
            return None

    def list_stored_document_ids(self) -> list[str]:
        """Return the identifiers of all documents, with and without a scope."""
        file_ids = self._list_documents_json()
        if self.use_chromadb:
            with _CHROMA_LOCK:
                file_ids += self._list_documents_chromadb()
        return list(dict.fromkeys(file_ids))

    def list_documents(
        self,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> list[str]:
        """Return the file IDs of the documents in a scope.

        Without a scope field, only documents without a scope are returned.
        """
        file_ids = sorted(self.list_stored_document_ids())

        if not has_scope(workspace_id, user_id, agent_id, session_id):
            return [file_id for file_id in file_ids if scope_matches(file_id)]

        return [
            display_file_id(file_id)
            for file_id in file_ids
            if scope_matches(
                file_id,
                workspace_id=workspace_id,
                user_id=user_id,
                agent_id=agent_id,
                session_id=session_id,
            )
        ]

    def _list_documents_json(self) -> list[str]:
        """Return the identifiers of the documents in JSON and pickle files."""
        try:
            file_ids = set()
            if self._is_reparse_or_symlink(self.storage_dir) or self._is_reparse_or_symlink(
                self.documents_dir
            ):
                return []
            base_dir = self.documents_dir.resolve()

            def _confined_rel(f: Path) -> Path | None:
                try:
                    raw_parts = f.relative_to(self.documents_dir).parts
                    if any(
                        self._is_reparse_or_symlink(
                            self.documents_dir.joinpath(*raw_parts[: i + 1])
                        )
                        for i in range(len(raw_parts))
                    ):
                        return None
                    resolved_f = f.resolve()
                    return resolved_f if resolved_f.is_relative_to(base_dir) else None
                except (OSError, ValueError):
                    return None

            for f in self.documents_dir.rglob("*.json"):
                if _REVISION_GRAPH.fullmatch(f.name):
                    continue
                resolved_f = _confined_rel(f)
                if resolved_f is None:
                    continue
                if f.stem.lower().startswith("sc_"):
                    try:
                        payload = read_json(resolved_f)
                        if not isinstance(payload, dict):
                            continue
                        stored_id = payload.get("file_id")
                        if not isinstance(stored_id, str) or not stored_id:
                            continue
                        parse_scoped_file_id_strict(stored_id)
                        if storage_key_for_canonical_id(stored_id) != f.stem:
                            continue
                        file_ids.add(stored_id)
                    except (OSError, ValueError, TypeError):
                        continue
                else:
                    try:
                        payload = read_json(resolved_f)
                        if not isinstance(payload, dict):
                            continue
                    except (OSError, ValueError, TypeError):
                        continue
                    key = resolved_f.relative_to(base_dir).with_suffix("").as_posix()
                    if f.stem.lower().endswith(_SIDECAR_SUFFIXES):
                        if payload.get("file_id") != key or "chunks" not in payload:
                            continue
                    if key.startswith(SCOPE_PREFIX):
                        try:
                            parse_scoped_file_id_strict(key)
                        except ValueError:
                            continue
                        if payload.get("file_id") != key:
                            continue
                    stored_id = str(payload.get("file_id"))
                    file_ids.add(stored_id if self._is_stored_in(stored_id, resolved_f) else key)

            # Pickle files are listed so that loading them reports how to convert them.
            for f in self.documents_dir.rglob("*.pkl"):
                if f.stem.endswith("_graph"):
                    continue
                resolved_f = _confined_rel(f)
                if resolved_f is not None:
                    file_ids.add(resolved_f.relative_to(base_dir).with_suffix("").as_posix())

            return list(file_ids)
        except Exception as e:
            logger.error(f"Failed to list JSON documents: {e}")
            return []

    def has_persisted_document(self, file_id: str) -> bool:
        """Tell whether the storage contains a file or collection of a document.

        The document is not loaded, so a document that was only partly deleted is found as well.
        """
        canonical_id, key = self._resolve_document_identity(file_id)
        if canonical_id is None:
            raise ValueError(key)
        if self.use_chromadb:
            with _CHROMA_LOCK:
                if self.is_in_chromadb(canonical_id):
                    return True
        return bool(self._stored_json_files(canonical_id))

    def delete_document(
        self,
        file_id: str,
        workspace_id: str | None = None,
        user_id: str | None = None,
        agent_id: str | None = None,
        session_id: str | None = None,
    ) -> bool:
        """Delete a document. Return False if it does not exist or cannot be deleted."""
        # Check file_id before it becomes part of a path, as in save_document.
        canonical_id, storage_key_or_err = self._resolve_document_identity(
            file_id,
            workspace_id=workspace_id,
            user_id=user_id,
            agent_id=agent_id,
            session_id=session_id,
        )
        if canonical_id is None:
            logger.error(f"Rejected unsafe file_id for delete_document: {storage_key_or_err}")
            return False

        try:
            if self.use_chromadb:
                with _CHROMA_LOCK:
                    if self.is_in_chromadb(canonical_id):
                        if not self._delete_document_chromadb(canonical_id):
                            return False
                        if not self._stored_json_files(canonical_id):
                            return True
            return self._delete_document_json(canonical_id)
        except Exception as e:
            logger.error(f"Failed to delete document {storage_key_or_err}: {e}")
            return False

    def _json_document_files(self, storage_key: str) -> list[Path]:
        # Separate graph files belong to ChromaDB. A JSON document contains its graph.
        paths = [
            self._json_document_path(storage_key),
            self._confine_path(self.documents_dir, Path(f"{storage_key}.pkl")),
            self._confine_path(self.documents_dir, Path(f"{storage_key}_chunks.npz")),
        ]
        # In documents of earlier versions this file contains a list of node IDs. A document can
        # also have this name.
        ids = self._confine_path(self.documents_dir, Path(f"{storage_key}_chunks.ids.json"))
        if ids.exists() and isinstance(read_json(ids), list):
            paths.append(ids)
        return paths

    def _delete_document_json(self, file_id: str) -> bool:
        """Delete the files of a document, including files of earlier versions."""
        deleted = False
        storage_key = storage_key_for_canonical_id(file_id)

        try:
            files_to_delete = self._json_document_files(storage_key)
            files_to_delete += self._unhashed_scoped_files(file_id)
            json_file = files_to_delete[0]
            if storage_key.startswith("sc_") and not file_id.startswith(SCOPE_PREFIX):
                if json_file.exists():
                    try:
                        payload = read_json(json_file)
                        if isinstance(payload.get("file_id"), str) and payload[
                            "file_id"
                        ].startswith(SCOPE_PREFIX):
                            logger.error(
                                f"Did not delete {storage_key}: it belongs to a scoped document"
                            )
                            return False
                    except (OSError, ValueError, TypeError):
                        return False

            for f in files_to_delete:
                if f.exists():
                    f.unlink()
                    deleted = True

            if deleted:
                logger.info(f"Deleted document {storage_key} from JSON storage")

            return deleted

        except Exception as e:
            logger.error(f"JSON delete failed for {storage_key}: {e}")
            return False

    def save_file_sync_metadata(self, metadata_dict: dict[str, dict]) -> bool:
        """Save the file sync metadata, given by file ID. Return False if this fails."""
        sync_file = self.storage_dir / "file_sync_metadata.json"

        try:
            write_json(sync_file, metadata_dict, indent=2)
            logger.info(f"Saved file sync metadata ({len(metadata_dict)} files)")
            return True

        except Exception as e:
            logger.error(f"Failed to save file sync metadata: {e}")
            return False

    def load_file_sync_metadata(self) -> dict[str, dict] | None:
        """Return the file sync metadata by file ID, or None if it does not exist or cannot be read."""
        sync_file = self.storage_dir / "file_sync_metadata.json"

        if not sync_file.exists():
            return None

        try:
            data = read_json(sync_file)

            logger.info(f"Loaded file sync metadata ({len(data)} files)")
            return data

        except Exception as e:
            logger.error(f"Failed to load file sync metadata: {e}")
            return None

    def get_storage_stats(self) -> dict[str, Any]:
        """Return the backend, the number of documents and conversations, and the disk usage in MB."""
        stats: dict[str, Any] = {
            "storage_dir": str(self.storage_dir),
            "backend": "ChromaDB" if self.use_chromadb else "JSON",
            "chromadb_available": CHROMADB_AVAILABLE,
            "documents_count": len(self.list_stored_document_ids()),
            "afm_sessions_count": len(self.list_afm_sessions()),
        }

        try:
            total_size = sum(f.stat().st_size for f in self.storage_dir.rglob("*") if f.is_file())
            stats["disk_usage_mb"] = total_size / (1024 * 1024)
        except Exception as e:
            logger.error(f"Failed to calculate disk usage: {e}")
            stats["disk_usage_mb"] = 0

        return stats

    def clear_all(self) -> bool:
        """Delete all documents, conversations and file sync metadata. This cannot be undone.

        Returns:
            False if an error occurred. In this case some files can remain
        """
        try:
            if self.use_chromadb and self.chroma_client:
                self._clear_chromadb()

            for pattern in ["*.pkl", "*.json", "*.npz", "*.chroma"]:
                for directory in (self.documents_dir, self.afm_dir):
                    for f in directory.rglob(pattern):
                        f.unlink()
            (self.storage_dir / "file_sync_metadata.json").unlink(missing_ok=True)

            logger.warning("Cleared all persistent storage")
            return True

        except Exception as e:
            logger.error(f"Failed to clear storage: {e}")
            return False
