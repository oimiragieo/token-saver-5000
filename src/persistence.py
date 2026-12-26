"""
Persistent Storage Layer for Semantic Modulator

Provides persistent storage for semantic graphs using ChromaDB.
Automatically saves and loads document state across server restarts.

Features:
- Persistent vector storage with ChromaDB
- Automatic save on document ingestion
- Automatic load on server start
- Metadata preservation
- Node and edge persistence
- Graceful degradation if ChromaDB unavailable

Security Notes (v0.8.0):
- Migrated from pickle to JSON + numpy for security (CWE-502 fix)
- numpy.load(allow_pickle=False) used explicitly to prevent code execution
- Legacy pickle files are loaded with warning but new saves use safe format
- File format version tracking for backward compatibility
"""

import base64
import hashlib
import io
import json
import logging
import stat
import threading
from uuid import uuid4
from pathlib import Path, PureWindowsPath
from typing import Dict, List, Optional, Any, Iterator

import numpy as np

from .account_registry import account_digest, registry_account
from .atomic_io import read_json, replacing, write_json
from .data_dir import data_path
from .identity_scope import (
    SCOPE_PREFIX,
    compose_scoped_file_id,
    display_file_id,
    has_scope,
    parse_scoped_file_id_strict,
    scope_matches,
    storage_key_for_canonical_id,
)
from .safe_identifier import validate_safe_storage_id

# File format version for migration tracking
PERSISTENCE_FORMAT_VERSION = 2  # v1 = pickle, v2 = JSON + numpy
DOCUMENT_FORMAT_VERSION = 3  # Single atomic JSON snapshot with inline vectors
_CHROMA_LOCK = threading.Lock()
_SIDECAR_SUFFIXES = ("_graph", "_chunks", "_chunks.ids", "_embeddings.ids")

try:
    import chromadb
    from chromadb.config import Settings

    CHROMADB_AVAILABLE = True
except ImportError:
    CHROMADB_AVAILABLE = False
    logging.warning("ChromaDB not available, using fallback JSON persistence")


logger = logging.getLogger("persistence")


class PersistenceManager:
    """
    Manages persistent storage for semantic graphs and dialogue history.

    Storage backends:
    1. ChromaDB (preferred) - Vector database for embeddings
    2. JSON/Pickle fallback - File-based storage if ChromaDB unavailable
    """

    def __init__(self, storage_dir: str | Path | None = None):
        """
        Initialize persistence manager.

        Args:
            storage_dir: Directory for persistent storage (default: the data directory)
        """
        self.storage_dir = Path(storage_dir) if storage_dir is not None else data_path()
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        # Initialize ChromaDB if available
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
                logger.warning(f"Failed to initialize ChromaDB: {e}, using JSON fallback")
                self.use_chromadb = False
                self.chroma_client = None

        # Fallback storage paths
        self.documents_dir = self.storage_dir / "documents"
        self.documents_dir.mkdir(exist_ok=True)

        self.afm_dir = self.storage_dir / "afm_history"
        self.afm_dir.mkdir(exist_ok=True)

        logger.info(f"Persistence manager initialized (ChromaDB: {self.use_chromadb})")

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

    @staticmethod
    def _confine_path_with_root(
        base_dir: Path, relative_path: Path, root_dir: Optional[Path] = None
    ) -> Path:
        if not isinstance(relative_path, Path):
            relative_path = Path(relative_path)
        raw_rel = str(relative_path)
        if not raw_rel or raw_rel == ".":
            raise ValueError("Relative storage path must not be empty")
        if relative_path.is_absolute() or PureWindowsPath(raw_rel).is_absolute():
            raise ValueError("Storage path must be relative")
        raw_segments = raw_rel.replace("\\", "/").split("/")
        if any(seg in ("..", ".") for seg in raw_segments if seg != ""):
            raise ValueError("Traversal segment not allowed in storage path")
        if root_dir is not None:
            if PersistenceManager._is_reparse_or_symlink(root_dir):
                raise ValueError("Storage root directory cannot be a symlink or reparse point")
            if base_dir.is_relative_to(root_dir):
                current_root = root_dir
                for part in base_dir.relative_to(root_dir).parts:
                    current_root = current_root / part
                    if PersistenceManager._is_reparse_or_symlink(current_root):
                        raise ValueError("Symlink or reparse point detected in storage base path")
        if PersistenceManager._is_reparse_or_symlink(base_dir):
            raise ValueError("Storage base directory cannot be a symlink or reparse point")
        current = base_dir
        for part in relative_path.parts:
            current = current / part
            if PersistenceManager._is_reparse_or_symlink(current):
                raise ValueError("Symlink or reparse point detected in storage path")
        resolved_base = base_dir.resolve()
        resolved_candidate = (base_dir / relative_path).resolve()
        if (
            not resolved_candidate.is_relative_to(resolved_base)
            or resolved_candidate == resolved_base
        ):
            raise ValueError("Resolved path escapes storage base directory")
        if root_dir is not None and not resolved_candidate.is_relative_to(root_dir.resolve()):
            raise ValueError("Resolved path escapes storage root directory")
        return resolved_candidate

    def _confine_path(self, base_dir: Path, relative_path: Path) -> Path:
        return self._confine_path_with_root(
            base_dir, relative_path, root_dir=getattr(self, "storage_dir", None)
        )

    @staticmethod
    def _confine_target_filepath(filepath: Path, base_dir: Optional[Path]) -> Path:
        if base_dir is not None:
            resolved_base = base_dir.resolve()
            if filepath.is_relative_to(resolved_base):
                rel = filepath.relative_to(resolved_base)
            elif filepath.is_relative_to(base_dir):
                rel = filepath.relative_to(base_dir)
            else:
                raise ValueError("Target filepath is outside storage base directory")
            return PersistenceManager._confine_path_with_root(base_dir, rel)
        if PersistenceManager._is_reparse_or_symlink(filepath):
            raise ValueError("Target filepath cannot be a symlink or reparse point")
        return filepath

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
                    scope_err = validate_safe_storage_id(
                        val, field_name, allow_subdirs=False, allow_empty=False
                    )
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

    @staticmethod
    def _atomic_write_json(filepath: Path, data: dict, *, base_dir: Optional[Path] = None) -> None:
        """Write JSON atomically via temp file + rename to prevent corruption.

        F8 (2026-05-23 dogfood Sentry GOTCONTEXT-API-G): ensure parent dir
        exists before mkstemp. Without this, callers passing a file_id with
        forward slashes (e.g. ``docs/audits/foo/bar.md`` — the canonical
        relative-path pattern customers are told to use) hit ENOENT because
        the segment subdirs under .semantic_modulator_data/documents/ don't
        exist on first write. parents=True + exist_ok=True is idempotent +
        safe under concurrent writes.
        """
        filepath = PersistenceManager._confine_target_filepath(filepath, base_dir)
        write_json(filepath, data, indent=2, default=str)

    @staticmethod
    def _atomic_write_npz(filepath: Path, *, base_dir: Optional[Path] = None, **arrays) -> None:
        """Write numpy arrays atomically via temp file + rename.

        F8 (same root cause as _atomic_write_json): pre-create parent dir.
        """
        filepath = PersistenceManager._confine_target_filepath(filepath, base_dir)
        with replacing(filepath) as stream:
            np.savez(stream, **arrays)

    # =========================================================================
    # Safe Serialization Helpers (v0.8.0 - CWE-502 fix)
    # =========================================================================

    def _save_graph_data_safe(self, file_id: str, graph_data: Dict[str, Any]) -> bool:
        """
        Save graph data using safe JSON + numpy format (v0.8.0 security fix).

        Uses JSON for structure and numpy.save for embeddings.
        This prevents CWE-502 (Deserialization of Untrusted Data) vulnerabilities.

        Args:
            file_id: Document identifier
            graph_data: NetworkX graph data (nodes, edges, metadata)

        Returns:
            True if saved successfully
        """
        storage_key = storage_key_for_canonical_id(file_id)

        try:
            graph_file = self._confine_path(self.documents_dir, Path(f"{storage_key}_graph.json"))
            embeddings_file = self._confine_path(
                self.documents_dir, Path(f"{storage_key}_embeddings.npz")
            )
            graph_file.parent.mkdir(parents=True, exist_ok=True)
            # Separate embeddings from graph structure
            embeddings_dict = {}
            safe_graph_data = {"nodes": [], "edges": [], "metadata": graph_data.get("metadata", {})}
            for key in ("directed", "multigraph", "graph"):
                if key in graph_data:
                    safe_graph_data[key] = graph_data[key]

            # Process nodes - extract embeddings separately
            for node_data in graph_data.get("nodes", []):
                node_copy = dict(node_data)
                node_id = node_copy.get("id", node_copy.get("node_id", "unknown"))

                # Extract embedding if present
                if "embedding" in node_copy:
                    emb = node_copy.pop("embedding")
                    if isinstance(emb, np.ndarray):
                        embeddings_dict[node_id] = emb
                    elif isinstance(emb, list):
                        embeddings_dict[node_id] = np.array(emb)

                safe_graph_data["nodes"].append(node_copy)

            # Copy edges (support both NetworkX "links" and legacy "edges")
            edges = graph_data.get("links", graph_data.get("edges", []))
            safe_graph_data["edges"] = edges
            if "links" in graph_data:
                safe_graph_data["links"] = edges

            # Add format version marker
            safe_graph_data["_format_version"] = PERSISTENCE_FORMAT_VERSION

            # Save JSON structure
            self._atomic_write_json(graph_file, safe_graph_data, base_dir=self.documents_dir)

            # Save embeddings as numpy array (allow_pickle=False by default for .npy)
            if embeddings_dict:
                # Stack embeddings into single array with ID mapping
                ids = list(embeddings_dict.keys())
                embeddings = np.array([embeddings_dict[id_] for id_ in ids])
                # Save both the embeddings array and ID mapping
                self._atomic_write_npz(
                    embeddings_file,
                    base_dir=self.documents_dir,
                    embeddings=embeddings,
                    ids=np.array(ids, dtype=str),
                )

            logger.debug(f"Saved graph data safely for {storage_key}")
            return True

        except Exception as e:
            logger.error(f"Failed to save graph data safely for {storage_key}: {e}")
            return False

    def _load_graph_data_safe(self, file_id: str) -> Optional[Dict[str, Any]]:
        """
        Load graph data from safe JSON + numpy format (v0.8.0 security fix).

        Falls back to legacy pickle with warning if new format not found.

        Args:
            file_id: Document identifier

        Returns:
            Graph data dictionary or None if not found
        """
        storage_key = storage_key_for_canonical_id(file_id)
        try:
            graph_file = self._confine_path(self.documents_dir, Path(f"{storage_key}_graph.json"))
            embeddings_file = self._confine_path(
                self.documents_dir, Path(f"{storage_key}_embeddings.npz")
            )
            ids_file = self._confine_path(
                self.documents_dir, Path(f"{storage_key}_embeddings.ids.json")
            )
            legacy_pickle = self._confine_path(self.documents_dir, Path(f"{storage_key}_graph.pkl"))
        except ValueError as e:
            logger.error(f"Rejected unsafe graph path for {storage_key}: {e}")
            return None

        try:
            # Try new safe format first
            if graph_file.exists():
                graph_data = read_json(graph_file)
                if (
                    isinstance(graph_data, dict)
                    and "chunks" in graph_data
                    and "file_id" in graph_data
                ):
                    return None

                # Load embeddings if available
                if embeddings_file.exists():
                    with np.load(embeddings_file, allow_pickle=False) as vectors:
                        embeddings = vectors["embeddings"]
                        if ids_file.exists():
                            ids = read_json(ids_file)
                        elif "ids" in vectors.files:
                            ids = vectors["ids"].tolist()
                        else:
                            ids = [
                                n.get("id", n.get("node_id")) for n in graph_data.get("nodes", [])
                            ]

                    # Reconstruct embedding mapping
                    emb_map = {str(ids[i]): embeddings[i] for i in range(len(ids))}

                    # Attach embeddings back to nodes
                    for node_data in graph_data.get("nodes", []):
                        node_id = node_data.get("id", node_data.get("node_id"))
                        if node_id and str(node_id) in emb_map:
                            node_data["embedding"] = emb_map[str(node_id)]

                logger.debug(f"Loaded graph data (safe format) for {file_id}")
                return graph_data

            # v0.8.0 SECURITY FIX: Fail hard on legacy pickle files (CWE-502)
            # pickle.load() can execute arbitrary code, so we refuse to load these
            elif legacy_pickle.exists():
                raise ValueError(
                    f"SECURITY: Legacy pickle file detected for '{file_id}'.\n"
                    f"  File: {legacy_pickle}\n"
                    f"\n"
                    f"Pickle files are a security risk (CWE-502: arbitrary code execution).\n"
                    f"Please run the migration script to convert to safe format:\n"
                    f"\n"
                    f"  python scripts/migrate_pickle.py\n"
                    f"\n"
                    f"Or delete the legacy file and re-ingest the document."
                )

            return None

        except ValueError:
            # Re-raise security-related ValueError (legacy pickle rejection)
            raise
        except Exception as e:
            logger.error(f"Failed to load graph data for {file_id}: {e}")
            return None

    def _serialize_chunks_safe(self, chunks: Dict[str, Any]) -> Dict[str, Any]:
        """
        Serialize SemanticNode chunks to JSON-safe format.

        Preserve vector dtype and shape without converting thousands of floats to strings.

        Args:
            chunks: Dictionary of node_id -> SemanticNode

        Returns:
            JSON-serializable dictionary
        """
        safe_chunks = {}

        for node_id, node in chunks.items():
            safe_node = {
                "node_id": node.node_id,
                "text": node.text,
                "importance": float(node.importance),
                "metadata": node.metadata,
            }
            if hasattr(node, "embedding") and node.embedding is not None:
                if isinstance(node.embedding, np.ndarray):
                    vector = io.BytesIO()
                    np.save(vector, node.embedding, allow_pickle=False)
                    safe_node["embedding_npy"] = base64.b64encode(vector.getbuffer()).decode(
                        "ascii"
                    )
                else:
                    safe_node["embedding"] = list(node.embedding)

            safe_chunks[node_id] = safe_node

        return safe_chunks

    def _deserialize_chunks_safe(self, safe_chunks: Dict[str, Any]) -> Dict[str, Any]:
        """
        Deserialize JSON chunks back to SemanticNode format.

        Converts embedding lists back to numpy arrays.

        Args:
            safe_chunks: JSON-loaded chunk dictionary

        Returns:
            Dictionary of node_id -> SemanticNode-like dict (or actual SemanticNode)
        """
        from .semantic_compressor import SemanticNode

        chunks = {}

        for node_id, node_data in safe_chunks.items():
            embedding = None
            if "embedding_npy" in node_data:
                vector = io.BytesIO(base64.b64decode(node_data["embedding_npy"], validate=True))
                embedding = np.lib.format.read_array(vector, allow_pickle=False)
            elif "embedding" in node_data:
                embedding = np.array(node_data["embedding"])

            chunks[node_id] = SemanticNode(
                node_id=node_data["node_id"],
                text=node_data["text"],
                embedding=embedding,
                importance=node_data["importance"],
                metadata=node_data.get("metadata", {}),
            )

        return chunks

    # =========================================================================
    # Document Persistence
    # =========================================================================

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
        # CWE-22 defense-in-depth: reject a file_id that could escape
        # `documents_dir` BEFORE it is ever joined onto a storage Path.
        # compose_scoped_file_id() percent-encodes file_id when a
        # workspace/user/agent/session scope is present, but returns it
        # UNCHANGED when no scope is given -- this check must not rely on
        # that encoding, since the unscoped call path is the one that was
        # exploitable.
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
        self._chroma.delete_collection(name=name)
        for path in paths:
            if path.suffix == ".json" and path.exists() and name.startswith("doc_"):
                # A legacy graph filename can also be a complete JSON document.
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

            # Prepare data for ChromaDB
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

            # Add to collection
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
            logger.info(f"[OK] Saved document {storage_key} to ChromaDB ({len(chunks)} nodes)")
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
            logger.info(f"[OK] Saved document {storage_key} to JSON ({len(chunks)} nodes)")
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
        # CWE-22 defense-in-depth -- see the matching check in save_document.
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

            # Reconstruct chunks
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

            logger.info(f"[OK] Loaded document {storage_key} from ChromaDB ({len(chunks)} nodes)")

            return {
                "chunks": chunks,
                "graph_data": graph_data,
                "metadata": collection.metadata,
            }

        except Exception as e:
            logger.debug(f"ChromaDB load failed for {storage_key}: {e}")
            return None

    def _load_document_json(self, file_id: str) -> Optional[Dict[str, Any]]:
        """Load document from safe JSON format (v0.8.0 - CWE-502 fix).

        Tries new JSON format first, falls back to legacy pickle with warning.
        """
        storage_key = storage_key_for_canonical_id(file_id)
        try:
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
            # Try new safe JSON format first
            if json_file.exists():
                data = read_json(json_file)

                if (file_id.startswith(SCOPE_PREFIX) or storage_key.startswith("sc_")) and (
                    data.get("file_id") != file_id
                ):
                    logger.error(f"Scoped document identity mismatch for {storage_key}")
                    return None

                # Only legacy documents use sidecars. A previous revision may have
                # left them behind even when the new document has no vectors.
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
                    f"[OK] Loaded document {file_id} from JSON ({len(data.get('chunks', {}))} nodes)"
                )
                return data

            # v0.8.0 SECURITY FIX: Fail hard on legacy pickle files (CWE-502)
            # pickle.load() can execute arbitrary code, so we refuse to load these
            elif legacy_pickle.exists():
                raise ValueError(
                    f"SECURITY: Legacy pickle file detected for document '{file_id}'.\n"
                    f"  File: {legacy_pickle}\n"
                    f"\n"
                    f"Pickle files are a security risk (CWE-502: arbitrary code execution).\n"
                    f"Please run the migration script to convert to safe format:\n"
                    f"\n"
                    f"  python scripts/migrate_pickle.py\n"
                    f"\n"
                    f"Or delete the legacy file and re-ingest the document."
                )

            return None

        except ValueError:
            # Re-raise security-related ValueError (legacy pickle rejection)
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
        file_ids = self._list_all_internal_document_ids()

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
        """List documents from JSON storage (v0.8.0 - supports both new and legacy formats)."""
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

            # Find new JSON format files recursively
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
                    file_ids.add(key)

            # Find legacy pickle files (for backward compatibility)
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

    def delete_document(
        self,
        file_id: str,
        workspace_id: Optional[str] = None,
        user_id: Optional[str] = None,
        agent_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> bool:
        """
        Delete document from persistent storage.

        Args:
            file_id: Document identifier

        Returns:
            True if deleted successfully
        """
        # CWE-22 defense-in-depth -- see the matching check in save_document.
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
        """Delete document from ChromaDB (v0.8.0 - cleans up all file formats)."""
        storage_key = storage_key_for_canonical_id(file_id)
        try:
            name, key = self._chroma_target(file_id)
            if name.startswith("rev_"):
                # Retire leftovers before removing the manifest that hides them.
                for other, owner in self._chroma_documents():
                    if owner == file_id and other != name:
                        self._remove_chroma_target(
                            other, other if other.startswith("rev_") else storage_key
                        )
            self._remove_chroma_target(name, key)
            self._chroma_manifest(file_id).unlink(missing_ok=True)

            logger.info(f"[OK] Deleted document {storage_key} from ChromaDB")
            return True

        except Exception as e:
            logger.error(f"ChromaDB delete failed for {storage_key}: {e}")
            return False

    def _delete_document_json(self, file_id: str) -> bool:
        """Delete document from JSON storage (v0.8.0 - cleans up all file formats)."""
        deleted = False
        storage_key = storage_key_for_canonical_id(file_id)

        try:
            json_file = self._json_document_path(storage_key)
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

            # Graph sidecars belong to the Chroma backend. JSON embeds its graph.
            files_to_delete = [
                json_file,
                self._confine_path(self.documents_dir, Path(f"{storage_key}.pkl")),
                self._confine_path(self.documents_dir, Path(f"{storage_key}_chunks.npz")),
            ]
            # A v2 IDs file is a list. An independent document can use exactly this name.
            ids_file = self._confine_path(
                self.documents_dir, Path(f"{storage_key}_chunks.ids.json")
            )
            if ids_file.exists() and isinstance(read_json(ids_file), list):
                files_to_delete.append(ids_file)

            for f in files_to_delete:
                if f.exists():
                    f.unlink()
                    deleted = True

            if deleted:
                logger.info(f"[OK] Deleted document {storage_key} from JSON storage")

            return deleted

        except Exception as e:
            logger.error(f"JSON delete failed for {storage_key}: {e}")
            return False

    # =========================================================================
    # AFM Dialogue History Persistence
    # =========================================================================

    def _serialize_message_safe(self, msg: Any) -> Dict[str, Any]:
        """Serialize a Message object to JSON-safe format (v0.8.0 - CWE-502 fix)."""
        # Handle ImportanceLevel enum - store as string value
        importance_val = msg.importance
        if hasattr(importance_val, "value"):
            importance_val = importance_val.value  # Enum.value -> "critical", "relevant", etc.

        # Handle FidelityLevel enum - store as string value
        fidelity_val = getattr(msg, "intended_fidelity", None)
        if fidelity_val is not None and hasattr(fidelity_val, "value"):
            fidelity_val = fidelity_val.value

        safe_msg = {
            "role": msg.role,
            "content": msg.content,
            "importance": importance_val,
            "turn_index": msg.turn_index,
            "timestamp": getattr(msg, "timestamp", 0.0),
            "message_id": getattr(msg, "message_id", None),
            "relevance_score": getattr(msg, "relevance_score", 0.0),
            "intended_fidelity": fidelity_val,
            "compressed_summary": getattr(msg, "compressed_summary", None),
            "placeholder_stub": getattr(msg, "placeholder_stub", None),
            "tool_key": getattr(msg, "tool_key", None),
            "workspace_id": getattr(msg, "workspace_id", "default"),
            "session_id": getattr(msg, "session_id", "default"),
        }
        # Handle embedding
        if hasattr(msg, "embedding") and msg.embedding is not None:
            if isinstance(msg.embedding, np.ndarray):
                safe_msg["embedding"] = msg.embedding.tolist()
            else:
                safe_msg["embedding"] = list(msg.embedding)
        return safe_msg

    def _deserialize_message_safe(self, msg_data: Dict[str, Any]) -> Any:
        """Deserialize JSON message back to Message object (v0.8.0 - CWE-502 fix)."""
        from .afm import Message, ImportanceLevel, FidelityLevel

        embedding = None
        if "embedding" in msg_data and msg_data["embedding"] is not None:
            embedding = np.array(msg_data["embedding"])

        # Reconstruct ImportanceLevel enum from string value
        importance_val = msg_data.get("importance", "trivial")
        if isinstance(importance_val, str):
            # Map string values to ImportanceLevel enum
            importance_map = {
                "critical": ImportanceLevel.CRITICAL,
                "relevant": ImportanceLevel.RELEVANT,
                "trivial": ImportanceLevel.TRIVIAL,
            }
            importance_val = importance_map.get(importance_val, ImportanceLevel.TRIVIAL)

        # Reconstruct FidelityLevel enum from string value
        fidelity_val = msg_data.get("intended_fidelity", "placeholder")
        if isinstance(fidelity_val, str):
            fidelity_map = {
                "full": FidelityLevel.FULL,
                "compressed": FidelityLevel.COMPRESSED,
                "placeholder": FidelityLevel.PLACEHOLDER,
            }
            fidelity_val = fidelity_map.get(fidelity_val, FidelityLevel.PLACEHOLDER)

        return Message(
            role=msg_data["role"],
            content=msg_data["content"],
            importance=importance_val,
            turn_index=msg_data["turn_index"],
            timestamp=msg_data.get("timestamp", 0.0),
            message_id=msg_data.get("message_id"),
            embedding=embedding,
            relevance_score=msg_data.get("relevance_score", 0.0),
            intended_fidelity=fidelity_val,
            compressed_summary=msg_data.get("compressed_summary"),
            placeholder_stub=msg_data.get("placeholder_stub"),
            tool_key=msg_data.get("tool_key"),
            workspace_id=msg_data.get("workspace_id", "default"),
            session_id=msg_data.get("session_id", "default"),
        )

    def _afm_storage_dir(self) -> Path:
        """Return AFM storage directory, isolated per active ``registry_account``."""
        owner = registry_account.get()
        if owner is None:
            return self.afm_dir
        acct_dir = self.afm_dir / "accounts" / account_digest(owner)
        acct_dir.mkdir(parents=True, exist_ok=True)
        return acct_dir

    def save_afm_history(
        self,
        session_id: str,
        messages: List[Any],
        turn_counter: int,
        metadata: Optional[Dict] = None,
    ) -> bool:
        """
        Save AFM dialogue history using safe JSON format (v0.8.0 - CWE-502 fix).

        Args:
            session_id: Session identifier
            messages: List of Message objects
            turn_counter: Current turn counter
            metadata: Optional session metadata

        Returns:
            True if saved successfully
        """
        if not session_id or not isinstance(session_id, str):
            logger.error("Rejected empty or non-string session_id for save_afm_history")
            return False
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            logger.error(f"Rejected unsafe session_id for save_afm_history: {id_error}")
            return False

        try:
            afm_dir = self._afm_storage_dir()
            history_file = afm_dir / f"{session_id}.json"
            embeddings_file = afm_dir / f"{session_id}_embeddings.npz"

            # Serialize messages to JSON-safe format
            safe_messages = [self._serialize_message_safe(msg) for msg in messages]

            # Extract embeddings for numpy storage
            embeddings_list = []
            for i, msg_data in enumerate(safe_messages):
                if "embedding" in msg_data and msg_data["embedding"]:
                    embeddings_list.append((i, msg_data.pop("embedding")))

            data = {
                "_format_version": PERSISTENCE_FORMAT_VERSION,
                "session_id": session_id,
                "messages": safe_messages,
                "turn_counter": turn_counter,
                "metadata": metadata or {},
            }

            # Atomic save: JSON structure
            self._atomic_write_json(history_file, data)

            # Atomic save: embeddings
            if embeddings_list:
                indices = np.array([e[0] for e in embeddings_list])
                embeddings = np.array([e[1] for e in embeddings_list])
                self._atomic_write_npz(embeddings_file, indices=indices, embeddings=embeddings)

            logger.info(f"[OK] Saved AFM history {session_id} ({len(messages)} messages)")
            return True

        except Exception as e:
            logger.error(f"Failed to save AFM history {session_id}: {e}")
            return False

    def load_afm_history(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Load AFM dialogue history (v0.8.0 - supports safe JSON and legacy pickle).

        Args:
            session_id: Session identifier

        Returns:
            Dictionary with messages, turn_counter, metadata, or None
        """
        if not session_id or not isinstance(session_id, str):
            logger.error("Rejected empty or non-string session_id for load_afm_history")
            return None
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            logger.error(f"Rejected unsafe session_id for load_afm_history: {id_error}")
            return None

        try:
            afm_dir = self._afm_storage_dir()
            json_file = afm_dir / f"{session_id}.json"
            embeddings_file = afm_dir / f"{session_id}_embeddings.npz"
            legacy_pickle = afm_dir / f"{session_id}.pkl"

            # Try new safe JSON format first
            if json_file.exists():
                data = read_json(json_file)

                # Load embeddings if available
                if embeddings_file.exists():
                    npz_data = np.load(embeddings_file, allow_pickle=False)
                    indices = npz_data["indices"]
                    embeddings = npz_data["embeddings"]

                    # Attach embeddings back to messages
                    for idx, emb in zip(indices, embeddings):
                        if idx < len(data["messages"]):
                            data["messages"][idx]["embedding"] = emb.tolist()

                # Deserialize messages to Message objects
                data["messages"] = [self._deserialize_message_safe(msg) for msg in data["messages"]]

                logger.info(
                    f"[OK] Loaded AFM history {session_id} ({len(data['messages'])} messages)"
                )
                return data

            # v0.8.0 SECURITY FIX: Fail hard on legacy pickle files (CWE-502)
            # pickle.load() can execute arbitrary code, so we refuse to load these
            elif legacy_pickle.exists():
                raise ValueError(
                    f"SECURITY: Legacy pickle file detected for AFM session '{session_id}'.\n"
                    f"  File: {legacy_pickle}\n"
                    f"\n"
                    f"Pickle files are a security risk (CWE-502: arbitrary code execution).\n"
                    f"Please run the migration script to convert to safe format:\n"
                    f"\n"
                    f"  python scripts/migrate_pickle.py\n"
                    f"\n"
                    f"Or delete the legacy file and restart the session."
                )

            return None

        except json.JSONDecodeError as e:
            # Handle corrupted JSON files gracefully (not a security issue)
            logger.warning(f"Corrupted JSON in AFM history {session_id}: {e}")
            return None
        except ValueError:
            # Re-raise security-related ValueError (legacy pickle rejection)
            raise
        except Exception as e:
            logger.error(f"Failed to load AFM history {session_id}: {e}")
            return None

    def list_afm_sessions(self) -> List[str]:
        """
        List all AFM session IDs (v0.8.0 - supports both new and legacy formats).

        Returns:
            List of session_ids
        """
        try:
            afm_dir = self._afm_storage_dir()
            session_ids = set()

            # Find new JSON format files
            for f in afm_dir.glob("*.json"):
                session_ids.add(f.stem)

            # Find legacy pickle files
            for f in afm_dir.glob("*.pkl"):
                session_ids.add(f.stem)

            return list(session_ids)
        except Exception as e:
            logger.error(f"Failed to list AFM sessions: {e}")
            return []

    def delete_afm_history(self, session_id: str) -> bool:
        """
        Delete AFM dialogue history (v0.8.0 - cleans up all file formats).

        Args:
            session_id: Session identifier

        Returns:
            True if deleted successfully
        """
        if not session_id or not isinstance(session_id, str):
            logger.error("Rejected empty or non-string session_id for delete_afm_history")
            return False
        id_error = validate_safe_storage_id(session_id, "session_id", allow_subdirs=False)
        if id_error:
            logger.error(f"Rejected unsafe session_id for delete_afm_history: {id_error}")
            return False

        deleted = False

        try:
            afm_dir = self._afm_storage_dir()
            files_to_delete = [
                afm_dir / f"{session_id}.json",
                afm_dir / f"{session_id}.pkl",
                afm_dir / f"{session_id}_embeddings.npz",
            ]

            for f in files_to_delete:
                if f.exists():
                    f.unlink()
                    deleted = True

            if deleted:
                logger.info(f"[OK] Deleted AFM history {session_id}")

            return deleted

        except Exception as e:
            logger.error(f"Failed to delete AFM history {session_id}: {e}")
            return False

    # =========================================================================
    # File Sync Metadata Persistence (NEW in v0.4.0)
    # =========================================================================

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
            logger.info(f"[OK] Saved file sync metadata ({len(metadata_dict)} files)")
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

            logger.info(f"[OK] Loaded file sync metadata ({len(data)} files)")
            return data

        except Exception as e:
            logger.error(f"Failed to load file sync metadata: {e}")
            return None

    # =========================================================================
    # Utility Methods
    # =========================================================================

    def get_storage_stats(self) -> Dict[str, Any]:
        """
        Get storage statistics.

        Returns:
            Dictionary with storage stats
        """
        stats: dict[str, Any] = {
            "storage_dir": str(self.storage_dir),
            "backend": "ChromaDB" if self.use_chromadb else "JSON/Pickle",
            "chromadb_available": CHROMADB_AVAILABLE,
            "documents_count": len(self._list_all_internal_document_ids()),
            "afm_sessions_count": len(self.list_afm_sessions()),
        }

        # Calculate disk usage
        try:
            total_size = sum(f.stat().st_size for f in self.storage_dir.rglob("*") if f.is_file())
            stats["disk_usage_mb"] = total_size / (1024 * 1024)
        except Exception as e:
            logger.error(f"Failed to calculate disk usage: {e}")
            stats["disk_usage_mb"] = 0

        return stats

    def clear_all(self) -> bool:
        """
        Clear all persistent storage (DANGEROUS!).

        v0.8.0: Updated to clean up all file formats (JSON, pickle, numpy).

        Returns:
            True if cleared successfully
        """
        try:
            if self.use_chromadb and self.chroma_client:
                self.chroma_client.reset()

            # Clear all document files (new and legacy formats)
            for pattern in ["*.pkl", "*.json", "*.npz", "*.chroma"]:
                for f in self.documents_dir.glob(pattern):
                    f.unlink()
                for f in self.afm_dir.glob(pattern):
                    f.unlink()

            logger.warning("[WARN]  Cleared all persistent storage")
            return True

        except Exception as e:
            logger.error(f"Failed to clear storage: {e}")
            return False
