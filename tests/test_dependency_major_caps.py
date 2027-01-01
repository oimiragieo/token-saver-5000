"""Dependencies whose API this package calls directly have an upper version limit.

A new major version can remove functions, and an installation without a lock file would select
it. The list below names the packages to which this applies.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIREMENTS = REPO_ROOT / "requirements.txt"
PYPROJECT = REPO_ROOT / "pyproject.toml"

# Each package with its limit and the reason. Add packages whose API the code calls directly.
MUST_BE_CAPPED: dict[str, tuple[str, str]] = {
    "mcp": (
        "<2",
        "router_binding.py uses Server.list_tools and call_tool; mcp 2.0.0 " "removed list_tools",
    ),
}


def _requirement_lines(path: Path) -> list[str]:
    """Return the lines that contain a requirement, without comments."""
    out = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip().strip(",").strip('"').strip("'")
        if line:
            out.append(line)
    return out


@pytest.mark.parametrize("package", sorted(MUST_BE_CAPPED))
def test_the_pin_carries_a_major_cap(package: str) -> None:
    cap, why = MUST_BE_CAPPED[package]

    found = []
    for path in (REQUIREMENTS, PYPROJECT):
        for line in _requirement_lines(path):
            if re.match(rf"^{re.escape(package)}\s*[><=~!]", line):
                found.append((path.name, line))

    assert found, (
        f"{package} is not declared in requirements.txt or pyproject.toml. "
        f"If it was removed, remove it from MUST_BE_CAPPED as well."
    )

    for filename, line in found:
        assert cap in line, f"{filename}: `{line}` needs the limit `{cap}`: {why}"


def test_both_manifests_agree_on_every_capped_package() -> None:
    """requirements.txt and pyproject.toml both contain the limit.

    CI installs from requirements.txt, users install the package from pyproject.toml.
    """
    for package, (cap, _why) in MUST_BE_CAPPED.items():
        in_req = [ln for ln in _requirement_lines(REQUIREMENTS) if ln.startswith(package)]
        in_toml = [ln for ln in _requirement_lines(PYPROJECT) if ln.startswith(package)]
        if in_req and in_toml:
            assert (cap in in_req[0]) == (cap in in_toml[0]), (
                f"{package} cap disagrees between manifests:\n"
                f"  requirements.txt: {in_req[0]}\n"
                f"  pyproject.toml:   {in_toml[0]}"
            )


def test_the_parser_finds_requirements() -> None:
    """The check above would pass if the parser found no requirements."""
    lines = _requirement_lines(REQUIREMENTS)
    assert lines, "no requirements found"

    assert any(re.match(r"^mcp\s*[><=~!]", ln) for ln in lines), "the mcp requirement was not found"

    # A comment about a package is not a requirement.
    fake = "# mcp>=0.9.0 has no upper limit"
    assert not [x for x in _requirement_lines_from_text(fake) if x.startswith("mcp")]


def _requirement_lines_from_text(text: str) -> list[str]:
    out = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip().strip(",").strip('"').strip("'")
        if line:
            out.append(line)
    return out
