"""Every store must follow GOTCONTEXT_DATA_DIR, or containers lose data outside their volume."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from src.export_paths import export_dir
from src.health import HealthChecker, HealthStatus
from src.knowledge_compiler import KnowledgeCompiler
from src.persistence import PersistenceManager
from src.savings_dashboard import SavingsDashboard
from src.savings_tracker import SavingsTracker
from src.session_journal import SessionJournal
from src.team_export import TeamExporter
from src.tee_recovery import get_default_tee_dir
from src.version_manager import VersionManager

SRC = Path(__file__).resolve().parents[1] / "src"


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """A working directory that must stay empty, like /app in a read-only container."""
    path = tmp_path / "app"
    path.mkdir()
    monkeypatch.chdir(path)
    monkeypatch.delenv("GOTCONTEXT_EXPORT_DIR", raising=False)
    return path


def _default_store_paths() -> dict[str, Path]:
    return {
        "documents": PersistenceManager().documents_dir,
        "versions": VersionManager().storage_dir,
        "journal": SessionJournal("session")._storage_dir,
        "tracker": SavingsTracker("tracked")._journal._storage_dir,
        "dashboard": SavingsDashboard()._storage_dir,
        "team export": TeamExporter()._data_dir,
        "recovery": Path(get_default_tee_dir()),
        "exports": export_dir(),
        "knowledge": KnowledgeCompiler()._output_dir,
    }


def test_every_store_uses_the_configured_directory(workdir, tmp_path, monkeypatch):
    # Nested, so that missing parents have to be created too.
    data = tmp_path / "volume" / "gotcontext"
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(data))

    outside = {
        name: path
        for name, path in _default_store_paths().items()
        if data != path and data not in path.parents
    }
    persistence = HealthChecker()._check_persistence()

    assert not outside
    assert persistence.status is HealthStatus.HEALTHY
    assert not list(workdir.iterdir())


@pytest.mark.parametrize("value", [None, ""])
def test_the_default_location_is_unchanged(workdir, monkeypatch, value):
    if value is None:
        monkeypatch.delenv("GOTCONTEXT_DATA_DIR", raising=False)
    else:
        monkeypatch.setenv("GOTCONTEXT_DATA_DIR", value)

    data = workdir / ".semantic_modulator_data"
    for name, path in _default_store_paths().items():
        resolved = path.resolve()
        assert resolved == data or data in resolved.parents, name


def test_disk_space_is_measured_where_the_data_is(workdir, tmp_path, monkeypatch):
    """The data volume can be full while the disk behind the working directory is not."""
    volume = tmp_path / "volume"
    volume.mkdir()
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(volume / "not-created-yet"))
    measured = []
    real = shutil.disk_usage
    monkeypatch.setattr(
        shutil, "disk_usage", lambda path: measured.append(Path(path).resolve()) or real(path)
    )

    HealthChecker()._check_disk_space()
    HealthChecker()._get_disk_usage()

    assert measured == [volume.resolve()] * 2


def test_home_shorthand_is_expanded(workdir, tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", "~/gotcontext")

    assert VersionManager().storage_dir == tmp_path / "home" / "gotcontext" / "versions"
    assert not list(workdir.iterdir())


def test_no_module_hard_codes_the_data_directory():
    literal = re.compile(r"""["']\.semantic_modulator_data""")
    # savings_discover lists directory names to skip while scanning a project.
    allowed = {"data_dir.py", "savings_discover.py"}

    offenders = [
        path.relative_to(SRC).as_posix()
        for path in SRC.rglob("*.py")
        if path.name not in allowed and literal.search(path.read_text(encoding="utf-8"))
    ]
    assert not offenders
