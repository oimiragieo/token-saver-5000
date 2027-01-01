#!/usr/bin/env python3
"""
Convert pickle files written before version 0.8.0 to the current storage format.

The server refuses to read pickle files because unpickling can execute code. This script reads
them with an allow-list of the classes the old versions stored, writes each document or dialogue
with the server's own persistence layer, reads the result back and then renames the pickle file
to ``*.pkl.bak``.

Usage:
    python scripts/migrate_pickle.py [--dry-run] [--no-backup] [--storage-dir PATH]

Converted files, relative to the storage directory:
    documents/<document>.pkl         document with text, graph and vectors
    documents/<document>_graph.pkl   graph of a document stored in ChromaDB
    afm_history/<session>.pkl        dialogue history

A pickle file is skipped when the storage directory already holds a current copy of the same
document or session. Stop the server before you run the script.
"""

import argparse
import pickle
import sys
from pathlib import Path
from typing import Any, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data_dir import data_path
from src.persistence import PersistenceManager

GRAPH_SUFFIX = "_graph"

# Everything that versions before 0.8.0 stored, and nothing else.
ALLOWED_GLOBALS = {
    ("src.semantic_compressor", "SemanticNode"),
    ("src.afm", "Message"),
    ("src.afm", "ImportanceLevel"),
    ("src.afm", "FidelityLevel"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy.core.multiarray", "scalar"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "scalar"),
    ("_codecs", "encode"),
}


class LegacyUnpickler(pickle.Unpickler):
    """Load only the classes in ``ALLOWED_GLOBALS``."""

    def find_class(self, module: str, name: str) -> Any:
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"{module}.{name} is not allowed in a storage file")
        return super().find_class(module, name)


def find_pickle_files(storage_dir: Path) -> List[Path]:
    """Return the pickle files that versions before 0.8.0 wrote below ``storage_dir``."""
    documents = (storage_dir / "documents").rglob("*.pkl")
    sessions = (storage_dir / "afm_history").glob("*.pkl")
    return sorted([*documents, *sessions])


def convert(path: Path, manager: PersistenceManager) -> bool:
    """Write the current format for one pickle file.

    Returns False if a current copy exists, which is then left unchanged. Raises ValueError if
    the file cannot be stored or does not read back.
    """
    if path.parent == manager.afm_dir:
        session_id = path.name.removesuffix(".pkl")
        if (manager.afm_dir / f"{session_id}.json").exists():
            return False
        data = _read(path)
        stored = manager.save_afm_history(
            session_id, data["messages"], data["turn_counter"], data.get("metadata")
        )
        copy = manager.load_afm_history(session_id) if stored else None
        complete = copy is not None and len(copy["messages"]) == len(data["messages"])
    else:
        name = path.relative_to(manager.documents_dir).as_posix().removesuffix(".pkl")
        data = _read(path)
        if "chunks" in data:
            if (manager.documents_dir / f"{name}.json").exists() or (
                manager.use_chromadb and manager.has_persisted_document(name)
            ):
                return False
            stored = manager.save_document(
                name, data["chunks"], data["graph_data"], data.get("metadata") or {}
            )
            copy = manager.load_document(name) if stored else None
            complete = copy is not None and copy["chunks"].keys() == data["chunks"].keys()
        elif "nodes" in data and name.endswith(GRAPH_SUFFIX):
            if (manager.documents_dir / f"{name}.json").exists():
                return False
            file_id = name.removesuffix(GRAPH_SUFFIX)
            stored = manager._save_graph_data_safe(file_id, data)
            copy = manager._load_graph_data_safe(file_id) if stored else None
            complete = copy is not None and len(copy["nodes"]) == len(data["nodes"])
        else:
            raise ValueError("the file contains neither a document nor a graph")
    if not complete:
        raise ValueError("the converted data could not be stored and read back")
    return True


def _read(path: Path) -> dict:
    with path.open("rb") as stream:
        data = LegacyUnpickler(stream).load()
    if not isinstance(data, dict):
        raise ValueError(f"expected a dictionary, found {type(data).__name__}")
    return data


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Convert pickle files written before version 0.8.0 to the current format"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="list the files without changing anything"
    )
    parser.add_argument(
        "--backup",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="keep each converted file as *.pkl.bak (default); --no-backup deletes it",
    )
    parser.add_argument(
        "--storage-dir",
        type=Path,
        default=None,
        help="storage directory (default: GOTCONTEXT_DATA_DIR or .semantic_modulator_data)",
    )
    args = parser.parse_args()

    storage_dir = args.storage_dir or data_path()
    print(f"Storage directory: {storage_dir.absolute()}")
    files = find_pickle_files(storage_dir)
    if not files:
        print("No pickle files found.")
        return 0

    print(f"Pickle files found: {len(files)}")
    for path in files:
        print(f"  {path}")
    if args.dry_run:
        print("Dry run: no files were changed.")
        return 0

    print("\nConvert only files that this server created.")
    if input("Continue? [y/N]: ").strip().lower() != "y":
        print("Cancelled.")
        return 1

    manager = PersistenceManager(storage_dir)
    converted = skipped = failed = 0
    for path in files:
        try:
            if not convert(path, manager):
                skipped += 1
                print(f"[SKIP] {path}: a current copy exists")
                continue
            if args.backup:
                path.replace(path.with_name(f"{path.name}.bak"))
            else:
                path.unlink()
        except Exception as error:
            failed += 1
            print(f"[FAIL] {path}: {error}")
        else:
            converted += 1
            print(f"[OK] {path}")

    print(f"\nConverted: {converted}, skipped: {skipped}, failed: {failed}")
    if failed:
        print("The server cannot read the failed files. Re-ingest those documents.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
