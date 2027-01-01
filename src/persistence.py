"""
Persistent storage for documents, AFM conversations and file sync metadata.

Documents are stored in ChromaDB when it is installed and in JSON files otherwise. Files written
by older versions as JSON with NumPy arrays can still be read. Pickle files are rejected because
loading them can run arbitrary code.
"""

import hashlib
import json
import logging
import threading
from uuid import uuid4
from pathlib import Path
from typing import Dict, List, Optional, Any, Iterator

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
from .persistence_files import ConfinedFiles
from .safe_identifier import validate_safe_storage_id, validate_scope_value

# JSON documents: one file that contains the text, the graph and the vectors.
DOCUMENT_FORMAT_VERSION = 3
_CHROMA_LOCK = threading.Lock()
_SIDECAR_SUFFIXES = ("_graph", "_chunks", "_chunks.ids", "_embeddings.ids")

try:
    import chromadb
    from chromadb.config import Settings

    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logging.warning("ChromaDB is not installed. Documents are stored as JSON files.")


logger = logging.getLogger("persistence")


class PersistenceManager(ConfinedFiles, AFMHistoryFiles):
    """Stores documents in ChromaDB or JSON files, and conversations and metadata in JSON files."""

    def __init__(self, storage_dir: str | Path | None = None):
        """
        Args:
            storage_dir: Directory for persistent storage (default: the data directory)
        """
        self.storage_dir = Path(storage_dir) if storage_dir is not None else data_path()
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.use_chromadb = CHROMADB_AVAILABLE
        self.chroma_client = None

        if self.use_chromadb:
            try:
                self.chroma_client = chromadb.PersistentClient(
                    path=str(self.storage_dir / "chromadb"),
                    settings=Settings(anonymized_telemetry=False, allow_reset=True),
                )
                logger.info(f"ChromaDB initialized at {self.storage_dir}/chromadb")
            except Exception as e:
                logger.warning(f"Could not initialize ChromaDB, using JSON files instead: {e}")
                self.use_chromadb = False
                self.chroma_client = None

        self.documents_dir = self.storage_dir / "documents"
        self.documents_dir.mkdir(exist_ok=True)

        self.afm_dir = self.storage_dir / "afm_history"
        self.afm_dir.mkdir(exist_ok=True)

        logger.info(f"Persistence manager initialized (ChromaDB: {self.use_chromadb})")

    @staticmethod
    def _collection_name_for_key(canonical_id: str) -> str:
        digest = hashlib.sha256(canonical_id.encode("utf-8")).hexdigest()[:48]
        return f"doc_{digest}"

    def _resolve_document_identity(
        self,
        file_id: str,
        *,
        workspace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> tuple[Optional[str], str]:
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
            if any(part.lower().startswith("sc_") for part in Path(file_id).parts):
                return None, "file_id must not use reserved 'sc_' storage prefix"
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

    # --- Graph files of the ChromaDB backend ---

    _serialize_chunks_safe = staticmethod(serialize_chunks)
    _deserialize_chunks_safe = staticmethod(deserialize_chunks)

    # --- Documents ---

    def save_document(
        self,
        file_id: str,
        chunks: Dict[str, Any],
        graph_data: Dict[str, Any],
        metadata: Dict[str, Any],
        workspace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """
        Save document to persistent storage.

        Args:
            file_id: Document identifier
            chunks: Dictionary of SemanticNode objects
            graph_data: NetworkX graph data
            metadata: Document metadata

        Returns:
            True if saved successfully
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
                    return self._save_document_chromadb(canonical_id, chunks, graph_data, metadata)
            else:
                return self._save_document_json(canonical_id, chunks, graph_data, metadata)
        except Exception as e:
            logger.error(f"Failed to save document {storage_key_or_err}: {e}", exc_info=True)
            return False

    @property
    def _chroma(self) -> Any:
        if self.chroma_client is None:
            raise RuntimeError("ChromaDB client is unavailable")
        return self.chroma_client

    def _chroma_manifest(self, file_id: str) -> Path:
        return self._confine_path(
            self.documents_dir, Path(f"{self._collection_name_for_key(file_id)}.chroma")
        )

    @staticmethod
    def _revision_name(file_id: str, revision: str) -> str:
        # Derive the collection and graph key locally, never from a stored path.
        return "rev_" + hashlib.sha256(f"{file_id}\0{revision}".encode()).hexdigest()[:48]

    def _active_revision(self, file_id: str) -> str | None:
        manifest = self._chroma_manifest(file_id)
        if not manifest.exists():
            return None
        data = read_json(manifest)
        if data["file_id"] != file_id or not isinstance(data["revision"], str):
            raise ValueError("Inconsistent ChromaDB revision manifest")
        return self._revision_name(file_id, data["revision"])

    def _chroma_sidecars(self, key: str) -> list[Path]:
        return [
            self._confine_path(self.documents_dir, Path(f"{key}{suffix}"))
            for suffix in ("_graph.json", "_graph.pkl", "_embeddings.npz", "_embeddings.ids.json")
        ]

    def _chroma_target(self, file_id: str) -> tuple[str, str]:
        """Resolve an active revision or an older hashed or unscoped collection."""
        name = self._active_revision(file_id)
        if name:
            return name, name
        key = storage_key_for_canonical_id(file_id)
        name = self._collection_name_for_key(file_id)
        try:
            self._chroma.get_collection(name=name)
        except Exception:
            if file_id.startswith(SCOPE_PREFIX):
                raise
            legacy = f"doc_{file_id}".replace("-", "_").replace(".", "_")
            if legacy == name:
                raise
            coll = self._chroma.get_collection(name=legacy)
            if (coll.metadata or {}).get("file_id") != file_id:
                raise ValueError("Legacy ChromaDB collection file_id mismatch")
            return legacy, key
        return name, key

    def _remove_chroma_target(self, name: str, key: str) -> None:
        paths = self._chroma_sidecars(key)
        try:
            self._chroma.delete_collection(name=name)
        except Exception:
            # A retry can find the manifest after the collection was already removed.
            if not name.startswith("rev_") or any(
                getattr(c, "name", c) == name for c in self._chroma.list_collections()
            ):
                raise
        for path in paths:
            if path.suffix == ".json" and path.exists() and name.startswith("doc_"):
                # A graph file name can also be the name of a complete JSON document.
                payload = read_json(path)
                if isinstance(payload, dict) and "chunks" in payload and "file_id" in payload:
                    continue
            path.unlink(missing_ok=True)

    def _save_document_chromadb(
        self,
        file_id: str,
        chunks: Dict[str, Any],
        graph_data: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> bool:
        """Publish only complete, immutable collection and graph pairs."""
        storage_key = storage_key_for_canonical_id(file_id)
        revision = uuid4().hex
        name = self._revision_name(file_id, revision)
        cleanup = None
        try:
            self._chroma_sidecars(storage_key)
            manifest = self._chroma_manifest(file_id)
            try:
                previous = self._chroma_target(file_id)
            except Exception:
                if manifest.exists():
                    raise
                previous = None
            collection = self._chroma.create_collection(
                name=name, metadata={**metadata, "file_id": file_id}
            )
            cleanup = (name, name)

            node_ids = []
            embeddings = []
            documents = []
            metadatas = []

            for node_id, node in chunks.items():
                node_ids.append(node_id)
                embeddings.append(node.embedding.tolist())
                documents.append(node.text)
                metadatas.append(
                    {
                        "importance": float(node.importance),
                        "position": node.metadata.get("position", 0),
                        "tokens": node.metadata.get("tokens", 0),
                        "entities": json.dumps(node.metadata.get("entities", [])),
                    }
                )

            if node_ids:
                collection.add(
                    ids=node_ids, embeddings=embeddings, documents=documents, metadatas=metadatas
                )

            if not self._save_graph_data_safe(name, graph_data):
                return False
            self._atomic_write_json(
                manifest, {"file_id": file_id, "revision": revision}, base_dir=self.documents_dir
            )
            cleanup = previous
            logger.info(f"Saved document {storage_key} to ChromaDB ({len(chunks)} nodes)")
            return True

        except Exception as e:
            logger.error(f"ChromaDB save failed for {storage_key}: {e}")
            return False
        finally:
            if cleanup is not None:
                try:
                    self._remove_chroma_target(*cleanup)
                except Exception as exc:
                    logger.warning(
                        f"Could not remove inactive ChromaDB revision for {storage_key}: {exc}"
                    )

    def _unhashed_scoped_files(self, file_id: str) -> list[Path]:
        """Files of a scoped document whose names contain the full canonical ID, not its hash."""
        if not file_id.startswith(SCOPE_PREFIX) or len(file_id) > 255 - len("_chunks.ids.json"):
            return []
        return [
            self._confine_path(self.documents_dir, Path(f"{file_id}{suffix}"))
            for suffix in (".json", "_chunks.npz", "_chunks.ids.json")
        ]

    def _json_read_key(self, file_id: str) -> str:
        """Return the name a stored JSON document has on disk."""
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
                raise ValueError(f"Document name {storage_key} is occupied by a legacy sidecar")
        return path

    def _save_document_json(
        self,
        file_id: str,
        chunks: Dict[str, Any],
        graph_data: Dict[str, Any],
        metadata: Dict[str, Any],
    ) -> bool:
        """Publish text, graph and vectors with one atomic replacement."""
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
        workspace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Load document from persistent storage.

        Args:
            file_id: Document identifier

        Returns:
            Dictionary with chunks, graph_data, metadata, or None if not found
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
                    return self._load_document_chromadb(canonical_id)
            else:
                return self._load_document_json(canonical_id)
        except Exception as e:
            logger.error(f"Failed to load document {storage_key_or_err}: {e}", exc_info=True)
            return None

    def _load_document_chromadb(self, file_id: str) -> Optional[Dict[str, Any]]:
        """Load document from ChromaDB."""
        storage_key = storage_key_for_canonical_id(file_id)
        try:
            collection_name, graph_key = self._chroma_target(file_id)
            collection = self._chroma.get_collection(name=collection_name)
            if (collection.metadata or {}).get("file_id") != file_id:
                raise ValueError("ChromaDB collection file_id mismatch")

            results = collection.get(include=["embeddings", "documents", "metadatas"])

            from .semantic_compressor import SemanticNode

            chunks = {}

            for i, node_id in enumerate(results["ids"]):
                chunks[node_id] = SemanticNode(
                    node_id=node_id,
                    text=results["documents"][i],
                    embedding=np.array(results["embeddings"][i]),
                    importance=results["metadatas"][i]["importance"],
                    metadata={
                        "position": results["metadatas"][i]["position"],
                        "tokens": results["metadatas"][i]["tokens"],
                        "entities": json.loads(results["metadatas"][i]["entities"]),
                    },
                )

            graph_data = self._load_graph_data_safe(graph_key)
            if graph_data is None and collection_name.startswith("rev_"):
                raise ValueError("Missing graph for the current ChromaDB revision")
            if graph_data is None:
                logger.warning(f"No graph data found for {storage_key}")
                graph_data = {}

            logger.info(f"Loaded document {storage_key} from ChromaDB ({len(chunks)} nodes)")

            return {
                "chunks": chunks,
                "graph_data": graph_data,
                "metadata": collection.metadata,
            }

        except Exception as e:
            logger.debug(f"ChromaDB load failed for {storage_key}: {e}")
            return None

    def _load_document_json(self, file_id: str) -> Optional[Dict[str, Any]]:
        """Load a document from its JSON file.

        Raises ValueError if only a pickle file exists for the document.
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
                    logger.error(f"Scoped document identity mismatch for {storage_key}")
                    return None

                # Only older documents keep vectors in separate files. Such files can remain
                # after the document was saved again, so the format version decides.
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
                        raise ValueError("Mismatched legacy document embeddings and IDs")
                    for node_id, embedding in zip(ids, embeddings):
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
            # The caller has to see why a file was rejected.
            raise
        except Exception as e:
            logger.error(f"JSON load failed for {file_id}: {e}")
            return None

    def _list_all_internal_document_ids(self) -> List[str]:
        """Return all canonical document IDs (scoped and unscoped) for internal use."""
        if self.use_chromadb:
            with _CHROMA_LOCK:
                return self._list_documents_chromadb()
        return self._list_documents_json()

    def list_documents(
        self,
        workspace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> List[str]:
        """
        List all persisted document IDs.

        Returns:
            List of file_ids
        """
        file_ids = sorted(self._list_all_internal_document_ids())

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

    def _chroma_documents(self) -> Iterator[tuple[str, str]]:
        for collection in self._chroma.list_collections():
            if isinstance(collection, str):
                collection = self._chroma.get_collection(name=collection)
            if collection.name.startswith(("doc_", "rev_")):
                file_id = (collection.metadata or {}).get("file_id")
                if file_id:
                    yield collection.name, file_id

    def _list_documents_chromadb(self) -> List[str]:
        """Only the published revision of each document is visible."""
        try:
            file_ids = []
            for name, file_id in self._chroma_documents():
                try:
                    current = self._active_revision(file_id)
                except (ValueError, KeyError, TypeError, OSError):
                    continue
                if name == current or (not current and name.startswith("doc_")):
                    file_ids.append(file_id)
            return file_ids
        except Exception as e:
            logger.error(f"Failed to list ChromaDB documents: {e}")
            return []

    def _list_documents_json(self) -> List[str]:
        """List the documents in the JSON and pickle files of the storage directory."""
        try:
            file_ids = set()
            if self._is_reparse_or_symlink(self.storage_dir) or self._is_reparse_or_symlink(
                self.documents_dir
            ):
                return []
            base_dir = self.documents_dir.resolve()

            def _confined_rel(f: Path) -> Optional[Path]:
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
                    file_ids.add(key)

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
        """Distinguish an unsaved document from an interrupted delete without loading vectors."""
        canonical_id, key = self._resolve_document_identity(file_id)
        if canonical_id is None:
            raise ValueError(key)
        if self.use_chromadb:
            with _CHROMA_LOCK:
                return self._active_revision(canonical_id) is not None or any(
                    owner == canonical_id for _, owner in self._chroma_documents()
                )
        for path in self._json_document_files(key) + self._unhashed_scoped_files(canonical_id):
            try:
                path.stat()
                return True
            except FileNotFoundError:
                continue
        return False

    def delete_document(
        self,
        file_id: str,
        workspace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """Return true on deletion, false if absent or if cleanup failed."""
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
                    return self._delete_document_chromadb(canonical_id)
            else:
                return self._delete_document_json(canonical_id)
        except Exception as e:
            logger.error(f"Failed to delete document {storage_key_or_err}: {e}")
            return False

    def _delete_document_chromadb(self, file_id: str) -> bool:
        """Delete every stored revision of a document from ChromaDB."""
        storage_key = storage_key_for_canonical_id(file_id)
        try:
            name, key = self._chroma_target(file_id)
            if name.startswith("rev_"):
                # Remove inactive revisions before the manifest that identifies them.
                for other, owner in self._chroma_documents():
                    if owner == file_id and other != name:
                        self._remove_chroma_target(
                            other, other if other.startswith("rev_") else storage_key
                        )
            self._remove_chroma_target(name, key)
            self._chroma_manifest(file_id).unlink(missing_ok=True)

            logger.info(f"Deleted document {storage_key} from ChromaDB")
            return True

        except Exception as e:
            logger.error(f"ChromaDB delete failed for {storage_key}: {e}")
            return False

    def _json_document_files(self, storage_key: str) -> list[Path]:
        # Graph sidecars belong to the Chroma backend. JSON embeds its graph.
        paths = [
            self._json_document_path(storage_key),
            self._confine_path(self.documents_dir, Path(f"{storage_key}.pkl")),
            self._confine_path(self.documents_dir, Path(f"{storage_key}_chunks.npz")),
        ]
        # The IDs file of an older document is a list. Another document can have the same name.
        ids = self._confine_path(self.documents_dir, Path(f"{storage_key}_chunks.ids.json"))
        if ids.exists() and isinstance(read_json(ids), list):
            paths.append(ids)
        return paths

    def _delete_document_json(self, file_id: str) -> bool:
        """Delete a document from JSON storage, including files in older formats."""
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
                            logger.error(f"Refused cross-tenant delete for {storage_key}")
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

    # --- AFM conversations ---

    # --- File sync metadata ---

    def save_file_sync_metadata(self, metadata_dict: Dict[str, Dict]) -> bool:
        """
        Save file sync metadata.

        Args:
            metadata_dict: Dictionary of file_id -> metadata

        Returns:
            True if saved successfully
        """
        sync_file = self.storage_dir / "file_sync_metadata.json"

        try:
            write_json(sync_file, metadata_dict, indent=2)
            logger.info(f"Saved file sync metadata ({len(metadata_dict)} files)")
            return True

        except Exception as e:
            logger.error(f"Failed to save file sync metadata: {e}")
            return False

    def load_file_sync_metadata(self) -> Optional[Dict[str, Dict]]:
        """
        Load file sync metadata.

        Returns:
            Dictionary of file_id -> metadata, or None if not found
        """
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

    # --- Maintenance ---

    def get_storage_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics.

        Returns:
            Dictionary with storage stats
        """
        stats: dict[str, Any] = {
            "storage_dir": str(self.storage_dir),
            "backend": "ChromaDB" if self.use_chromadb else "JSON",
            "chromadb_available": CHROMADB_AVAILABLE,
            "documents_count": len(self._list_all_internal_document_ids()),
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
        """
        Delete the stored documents and conversations. This cannot be undone.

        Returns:
            True if cleared successfully
        """
        try:
            if self.use_chromadb and self.chroma_client:
                self.chroma_client.reset()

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
