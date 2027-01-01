"""Write files only inside the storage directory, and store graphs as JSON and NumPy files."""

import logging
import stat
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, Optional

import numpy as np

from .atomic_io import read_json, replacing, write_json
from .identity_scope import storage_key_for_canonical_id

# Graph files of the ChromaDB backend: a JSON structure with a NumPy file for the vectors.
PERSISTENCE_FORMAT_VERSION = 2

logger = logging.getLogger("persistence")


class ConfinedFiles:
    """File access of ``PersistenceManager``."""

    storage_dir: Path
    documents_dir: Path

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
            if ConfinedFiles._is_reparse_or_symlink(root_dir):
                raise ValueError("Storage root directory cannot be a symlink or reparse point")
            if base_dir.is_relative_to(root_dir):
                current_root = root_dir
                for part in base_dir.relative_to(root_dir).parts:
                    current_root = current_root / part
                    if ConfinedFiles._is_reparse_or_symlink(current_root):
                        raise ValueError("Symlink or reparse point detected in storage base path")
        if ConfinedFiles._is_reparse_or_symlink(base_dir):
            raise ValueError("Storage base directory cannot be a symlink or reparse point")
        current = base_dir
        for part in relative_path.parts:
            current = current / part
            if ConfinedFiles._is_reparse_or_symlink(current):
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
            return ConfinedFiles._confine_path_with_root(base_dir, rel)
        if ConfinedFiles._is_reparse_or_symlink(filepath):
            raise ValueError("Target filepath cannot be a symlink or reparse point")
        return filepath

    @staticmethod
    def _atomic_write_json(filepath: Path, data: dict, *, base_dir: Optional[Path] = None) -> None:
        """Write JSON to a temporary file and rename it, so a reader never sees a partial file.

        Document identifiers can contain slashes, so missing parent directories are created.
        """
        filepath = ConfinedFiles._confine_target_filepath(filepath, base_dir)
        write_json(filepath, data, indent=2, default=str)

    @staticmethod
    def _atomic_write_npz(filepath: Path, *, base_dir: Optional[Path] = None, **arrays) -> None:
        """Write NumPy arrays to a temporary file and rename it.

        Missing parent directories are created.
        """
        filepath = ConfinedFiles._confine_target_filepath(filepath, base_dir)
        with replacing(filepath) as stream:
            np.savez(stream, **arrays)

    def _save_graph_data_safe(self, file_id: str, graph_data: Dict[str, Any]) -> bool:
        """
        Save the graph structure as JSON and the vectors as a NumPy file.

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
            embeddings_dict = {}
            safe_graph_data = {"nodes": [], "edges": [], "metadata": graph_data.get("metadata", {})}
            for key in ("directed", "multigraph", "graph"):
                if key in graph_data:
                    safe_graph_data[key] = graph_data[key]

            for node_data in graph_data.get("nodes", []):
                node_copy = dict(node_data)
                node_id = node_copy.get("id", node_copy.get("node_id", "unknown"))

                if "embedding" in node_copy:
                    emb = node_copy.pop("embedding")
                    if isinstance(emb, np.ndarray):
                        embeddings_dict[node_id] = emb
                    elif isinstance(emb, list):
                        embeddings_dict[node_id] = np.array(emb)

                safe_graph_data["nodes"].append(node_copy)

            # NetworkX writes edges under "links". Older files use "edges".
            edges = graph_data.get("links", graph_data.get("edges", []))
            safe_graph_data["edges"] = edges
            if "links" in graph_data:
                safe_graph_data["links"] = edges

            safe_graph_data["_format_version"] = PERSISTENCE_FORMAT_VERSION

            self._atomic_write_json(graph_file, safe_graph_data, base_dir=self.documents_dir)

            if embeddings_dict:
                ids = list(embeddings_dict.keys())
                embeddings = np.array([embeddings_dict[id_] for id_ in ids])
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
        Load a graph that was saved by ``_save_graph_data_safe``.

        Args:
            file_id: Document identifier

        Returns:
            Graph data dictionary or None if not found

        Raises:
            ValueError: If only a pickle file exists for the document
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
            if graph_file.exists():
                graph_data = read_json(graph_file)
                if (
                    isinstance(graph_data, dict)
                    and "chunks" in graph_data
                    and "file_id" in graph_data
                ):
                    return None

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

                    emb_map = {str(ids[i]): embeddings[i] for i in range(len(ids))}

                    for node_data in graph_data.get("nodes", []):
                        node_id = node_data.get("id", node_data.get("node_id"))
                        if node_id and str(node_id) in emb_map:
                            node_data["embedding"] = emb_map[str(node_id)]

                logger.debug(f"Loaded graph data for {file_id}")
                return graph_data

            # Loading a pickle file can run arbitrary code (CWE-502), so it is rejected.
            elif legacy_pickle.exists():
                raise ValueError(
                    f"The graph of '{file_id}' is stored as a pickle file.\n"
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
            logger.error(f"Failed to load graph data for {file_id}: {e}")
            return None
