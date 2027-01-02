"""An interrupted save must leave the previous state file readable."""

from contextlib import contextmanager

import numpy as np
import pytest

from src.persistence import PersistenceManager
from src.version_manager import VersionManager

resource = pytest.importorskip("resource", reason="needs POSIX file size limits")

BIG = "x" * 200_000


@contextmanager
def full_disk(after_bytes=4096):
    """Set the file size limit of the process so that no file can grow beyond ``after_bytes``."""
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (after_bytes, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def _files(root):
    return sorted(path.relative_to(root) for path in root.rglob("*") if path.is_file())


def test_interrupted_version_save_keeps_the_earlier_history(tmp_path):
    manager = VersionManager(str(tmp_path / "versions"))
    manager.add_version("doc", "first", "c1")
    files = _files(tmp_path)

    with full_disk(), pytest.raises(OSError):
        manager.add_version("doc", BIG, "c2")

    reloaded = VersionManager(str(tmp_path / "versions"))
    assert reloaded.get_latest_content("doc") == "first"
    assert _files(tmp_path) == files


def test_interrupted_sync_save_keeps_the_earlier_metadata(tmp_path):
    persistence = PersistenceManager(str(tmp_path / "data"))
    assert persistence.save_file_sync_metadata({"doc": {"checksum": "c1"}})
    files = _files(tmp_path)

    with full_disk():
        assert persistence.save_file_sync_metadata({"doc": {"checksum": BIG}}) is False

    assert persistence.load_file_sync_metadata() == {"doc": {"checksum": "c1"}}
    assert _files(tmp_path) == files


@pytest.mark.parametrize(
    "bigger", [{"text": BIG}, {"embedding": np.ones(50_000)}], ids=["structure", "vectors"]
)
def test_interrupted_graph_save_keeps_the_earlier_graph(tmp_path, bigger):
    persistence = PersistenceManager(str(tmp_path / "data"))
    node = {"id": "doc_n0", "text": "old", "embedding": np.array([1.0, 2.0])}
    assert persistence._save_graph_data_safe("doc", {"nodes": [node], "links": []})
    files = _files(tmp_path)
    graph_file, vectors_file = (
        next(tmp_path.rglob(pattern)) for pattern in ("*_graph.json", "*_embeddings.npz")
    )

    with full_disk():
        saved = persistence._save_graph_data_safe("doc", {"nodes": [{**node, **bigger}]})

    assert saved is False
    assert '"old"' in graph_file.read_text(encoding="utf-8")
    assert np.load(vectors_file)["embeddings"].tolist() == [[1.0, 2.0]]
    assert _files(tmp_path) == files
