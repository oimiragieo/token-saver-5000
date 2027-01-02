"""Store documents in ChromaDB."""

import hashlib
import json
import logging
import re
import shutil
import sqlite3
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from .atomic_io import read_json
from .identity_scope import SCOPE_PREFIX, storage_key_for_canonical_id
from .persistence_files import ConfinedFiles

logger = logging.getLogger("persistence")

# SQLite limits the number of values in a statement, and ChromaDB rejects larger batches. This
# number is accepted by every version.
_BATCH_SIZE = 150

# ChromaDB names the folder of an index after the ID of its segment.
_INDEX_FOLDER_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}")


def _node_metadata(stored: dict[str, Any]) -> dict[str, Any]:
    """Return the metadata of a node. Earlier versions stored only three values of it."""
    if "metadata_json" in stored:
        return json.loads(stored["metadata_json"])
    return {
        "position": stored["position"],
        "tokens": stored["tokens"],
        "entities": json.loads(stored["entities"]),
    }


class ChromaDocuments(ConfinedFiles):
    """ChromaDB storage of ``PersistenceManager``.

    Each version of a document has its own collection and graph file. A manifest with the extension
    ``.chroma`` in the documents directory names the current version.
    """

    chroma_client: Any

    @staticmethod
    def _collection_name_for_key(canonical_id: str) -> str:
        digest = hashlib.sha256(canonical_id.encode("utf-8")).hexdigest()[:48]
        return f"doc_{digest}"

    @property
    def _chroma(self) -> Any:
        if self.chroma_client is None:
            raise RuntimeError("ChromaDB is not available")
        return self.chroma_client

    def _chroma_manifest(self, file_id: str) -> Path:
        return self._confine_path(
            self.documents_dir, Path(f"{self._collection_name_for_key(file_id)}.chroma")
        )

    @staticmethod
    def _revision_name(file_id: str, revision: str) -> str:
        # The name of the collection and the graph is calculated, because a stored path is not
        # trusted.
        return "rev_" + hashlib.sha256(f"{file_id}\0{revision}".encode()).hexdigest()[:48]

    def _active_revision(self, file_id: str) -> str | None:
        manifest = self._chroma_manifest(file_id)
        if not manifest.exists():
            return None
        data = read_json(manifest)
        if data["file_id"] != file_id or not isinstance(data["revision"], str):
            raise ValueError("The ChromaDB revision manifest is invalid")
        return self._revision_name(file_id, data["revision"])

    def _chroma_sidecars(self, key: str) -> list[Path]:
        return [
            self._confine_path(self.documents_dir, Path(f"{key}{suffix}"))
            for suffix in ("_graph.json", "_graph.pkl", "_embeddings.npz", "_embeddings.ids.json")
        ]

    def _chroma_target(self, file_id: str) -> tuple[str, str]:
        """Return the names of the collection and the graph file of a document.

        The revision in the manifest is used first. Without a manifest, the name of the collection
        is the hash of the identifier or the identifier itself.
        """
        name = self._active_revision(file_id)
        if name:
            return name, name
        key = storage_key_for_canonical_id(file_id)
        name = self._collection_name_for_key(file_id)
        try:
            self._chroma.get_collection(name=name)
        except Exception as error:
            if file_id.startswith(SCOPE_PREFIX):
                raise
            legacy = f"doc_{file_id}".replace("-", "_").replace(".", "_")
            if legacy == name:
                raise
            coll = self._chroma.get_collection(name=legacy)
            if (coll.metadata or {}).get("file_id") != file_id:
                raise ValueError(
                    "The ChromaDB collection belongs to a different document"
                ) from error
            return legacy, key
        return name, key

    def _remove_chroma_target(self, name: str, key: str) -> None:
        paths = self._chroma_sidecars(key)
        try:
            self._delete_collection(name)
        except Exception:
            # A retry can find the manifest after the collection was already removed.
            if not name.startswith("rev_") or any(
                (c if isinstance(c, str) else c.name) == name
                for c in self._chroma.list_collections()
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
        chunks: dict[str, Any],
        graph_data: dict[str, Any],
        metadata: dict[str, Any],
    ) -> bool:
        """Save a document as a new revision and remove the previous one.

        The manifest refers to the new revision only after its collection and graph are complete. If
        the save is interrupted, the previous revision remains in use.
        """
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
            # ChromaDB accepts only simple values as metadata, so the complete metadata is one
            # JSON string.
            collection = self._chroma.create_collection(
                name=name,
                metadata={"file_id": file_id, "metadata_json": json.dumps(metadata, default=str)},
            )
            cleanup = (name, name)

            nodes = list(chunks.items())
            for start in range(0, len(nodes), _BATCH_SIZE):
                batch = nodes[start : start + _BATCH_SIZE]
                collection.add(
                    ids=[node_id for node_id, _ in batch],
                    embeddings=[node.embedding.tolist() for _, node in batch],
                    documents=[node.text for _, node in batch],
                    metadatas=[
                        {
                            "importance": float(node.importance),
                            "metadata_json": json.dumps(node.metadata, default=str),
                        }
                        for _, node in batch
                    ],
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
                self._remove_unused_indexes()

    def _load_document_chromadb(self, file_id: str) -> dict[str, Any] | None:
        """Return a document from ChromaDB, or None if it cannot be loaded."""
        storage_key = storage_key_for_canonical_id(file_id)
        try:
            collection_name, graph_key = self._chroma_target(file_id)
            collection = self._chroma.get_collection(name=collection_name)
            if (collection.metadata or {}).get("file_id") != file_id:
                raise ValueError("The ChromaDB collection belongs to a different document")

            results = collection.get(include=["embeddings", "documents", "metadatas"])

            from .semantic_compressor import SemanticNode

            chunks = {}

            for i, node_id in enumerate(results["ids"]):
                stored = results["metadatas"][i]
                chunks[node_id] = SemanticNode(
                    node_id=node_id,
                    text=results["documents"][i],
                    embedding=np.array(results["embeddings"][i]),
                    importance=stored["importance"],
                    metadata=_node_metadata(stored),
                )

            graph_data = self._load_graph_data_safe(graph_key)
            if graph_data is None and collection_name.startswith("rev_"):
                raise ValueError("The graph of the current ChromaDB revision is missing")
            if graph_data is None:
                logger.warning(f"No graph data found for {storage_key}")
                graph_data = {}

            logger.info(f"Loaded document {storage_key} from ChromaDB ({len(chunks)} nodes)")

            return {
                "chunks": chunks,
                "graph_data": graph_data,
                "metadata": (
                    json.loads(collection.metadata["metadata_json"])
                    if "metadata_json" in collection.metadata
                    else collection.metadata
                ),
            }

        except Exception as e:
            logger.debug(f"ChromaDB load failed for {storage_key}: {e}")
            return None

    def _chroma_documents(self) -> Iterator[tuple[str, str]]:
        for collection in self._chroma.list_collections():
            if isinstance(collection, str):
                collection = self._chroma.get_collection(name=collection)
            if collection.name.startswith(("doc_", "rev_")):
                file_id = (collection.metadata or {}).get("file_id")
                if file_id:
                    yield collection.name, file_id

    def _list_documents_chromadb(self) -> list[str]:
        """Return the identifiers of the documents in ChromaDB.

        Revisions to which no manifest refers are left out.
        """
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

    def is_in_chromadb(self, file_id: str) -> bool:
        """Whether ChromaDB contains the document, including one that was only partly deleted."""
        return self._active_revision(file_id) is not None or any(
            owner == file_id for _, owner in self._chroma_documents()
        )

    def _delete_document_chromadb(self, file_id: str) -> bool:
        """Delete all revisions of a document from ChromaDB."""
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
            self._erase_deleted_rows()
            self._remove_unused_indexes()

            logger.info(f"Deleted document {storage_key} from ChromaDB")
            return True

        except Exception as e:
            logger.error(f"ChromaDB delete failed for {storage_key}: {e}")
            return False

    def _clear_chromadb(self) -> None:
        """Delete all collections.

        ``reset`` of the client is not used. It can fail and leave a database without tables after
        the database file was rewritten.
        """
        for item in self._chroma.list_collections():
            self._delete_collection(item if isinstance(item, str) else item.name)
        self._erase_deleted_rows()
        self._remove_unused_indexes()

    def _delete_collection(self, name: str) -> None:
        # ChromaDB 1.0 keeps the texts if only the collection is deleted.
        collection = self._chroma.get_collection(name=name)
        ids = collection.get(include=[])["ids"]
        for start in range(0, len(ids), _BATCH_SIZE):
            collection.delete(ids=ids[start : start + _BATCH_SIZE])
        self._chroma.delete_collection(name=name)

    def _erase_deleted_rows(self) -> None:
        """Rewrite the database file, because deleted rows stay readable in its unused pages."""
        database = self.storage_dir / "chromadb" / "chroma.sqlite3"
        try:
            with closing(sqlite3.connect(database, timeout=5)) as connection:
                connection.execute("VACUUM")
        except sqlite3.Error as error:
            logger.warning(
                "Deleted text can still be in the ChromaDB file, because it could not be "
                f"rewritten: {error}"
            )

    def _remove_unused_indexes(self) -> None:
        """Delete the index folders of deleted collections.

        ChromaDB leaves these folders behind. They contain embeddings and can contain parts of the
        text. Nothing is deleted if collections exist but none of them has a folder with the
        expected name, because another version of ChromaDB could use other names.
        """
        root = self.storage_dir / "chromadb"
        try:
            # The folders are listed first, because ChromaDB stores a segment before its folder.
            folders = [
                path
                for path in root.iterdir()
                if _INDEX_FOLDER_RE.fullmatch(path.name) and path.is_dir() and not path.is_symlink()
            ]
            if not folders:
                return
            with closing(sqlite3.connect(root / "chroma.sqlite3", timeout=5)) as connection:
                segments = {row[0] for row in connection.execute("SELECT id FROM segments")}
            unused = [path for path in folders if path.name not in segments]
            if segments and len(unused) == len(folders):
                return
            for path in unused:
                shutil.rmtree(path)
        except (OSError, sqlite3.Error) as error:
            logger.warning(f"Unused ChromaDB index files could not be deleted: {error}")
