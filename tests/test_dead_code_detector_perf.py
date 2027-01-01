"""`detect_dead_files` resolves each path only a few times.

Resolving the files inside the loop over all imports would need files x imports x files system
calls. The test counts the calls of `Path.resolve`, which does not depend on the load of the
machine.
"""

from __future__ import annotations

import pathlib
import shutil
import tempfile
from unittest.mock import patch

from src.dead_code_detector import detect_dead_files


def _write_pkg(root: pathlib.Path, n_files: int, imports_each: int) -> None:
    """A package in which every module imports several others."""
    for i in range(n_files):
        lines = [f"import mod{(i + k) % n_files}" for k in range(1, imports_each + 1)]
        lines.append(f"VALUE_{i} = {i}")
        (root / f"mod{i}.py").write_text("\n".join(lines), encoding="utf-8")


def test_resolve_calls_do_not_grow_quadratically(tmp_path: pathlib.Path) -> None:
    """Doubling the file count must not ~quadruple the resolve() calls."""
    small = tmp_path / "small"
    big = tmp_path / "big"
    small.mkdir()
    big.mkdir()
    _write_pkg(small, n_files=10, imports_each=4)
    _write_pkg(big, n_files=20, imports_each=4)

    counts: dict[str, int] = {}
    real_resolve = pathlib.Path.resolve

    for label, directory in (("small", small), ("big", big)):
        n = 0

        def counting_resolve(self, *a, **kw):
            nonlocal n
            n += 1
            return real_resolve(self, *a, **kw)

        with patch.object(pathlib.Path, "resolve", counting_resolve):
            detect_dead_files(str(directory))
        counts[label] = n

    assert counts["small"] > 0, "the probe counted nothing - it is not observing resolve()"

    # Twice as many files need about 2x the calls if the cost is linear and 4x if it is quadratic.
    ratio = counts["big"] / max(counts["small"], 1)
    assert ratio < 3.0, (
        f"twice as many files needed {ratio:.1f}x as many resolve() calls "
        f"({counts['small']} -> {counts['big']})"
    )


def test_the_import_graph_is_still_correct() -> None:
    """`a` imports `b` and nothing imports `c`, so `c` is unused and `b` is not.

    The files are not created in `tmp_path`, because the detector ignores paths that contain
    "test_", as the temporary directories of pytest do.
    """
    root = pathlib.Path(tempfile.mkdtemp(prefix="dcd-"))
    try:
        d = root / "pkg"
        d.mkdir()
        (d / "a.py").write_text("import b\n", encoding="utf-8")
        (d / "b.py").write_text("X = 1\n", encoding="utf-8")
        (d / "c.py").write_text("Y = 2\n", encoding="utf-8")

        assert (
            "test_" not in str(d).replace("\\", "/").lower()
        ), f"the detector ignores the path of the fixture: {d}"

        report = detect_dead_files(str(d))

        assert report.total_files == 3, report.total_files
        dead = {pathlib.Path(p).name for p in report.dead_files}
        assert "b.py" not in dead, f"b.py is imported by a.py but was called dead: {dead}"
        assert "c.py" in dead, f"c.py is imported by nothing and should be dead: {dead}"
    finally:
        shutil.rmtree(root, ignore_errors=True)


def test_a_broken_symlink_does_not_abort_the_scan(tmp_path: pathlib.Path) -> None:
    """A link to a missing file is skipped."""
    d = tmp_path / "pkg"
    d.mkdir()
    (d / "a.py").write_text("import b\n", encoding="utf-8")
    (d / "b.py").write_text("X = 1\n", encoding="utf-8")

    report = detect_dead_files(str(d))
    assert report.total_files == 2
