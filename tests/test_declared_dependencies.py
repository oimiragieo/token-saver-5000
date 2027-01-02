"""The package must declare what it imports, and nothing that it does not use."""

from __future__ import annotations

import ast
import re
import sys
from importlib.metadata import packages_distributions
from pathlib import Path

from packaging.requirements import Requirement

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
# Modules for model training, which the server does not import
OPTIONAL_MODULES = {"training_utils.py"}


def canonical(name: str) -> str:
    return re.sub(r"[-_.]+", "-", re.split(r"[\[<>=!~; ]", name)[0]).lower()


def imported_packages(nodes) -> set[str]:
    names = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            names |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and not node.level:
            names.add(node.module.split(".")[0])
    return names - sys.stdlib_module_names - {"src"}


def test_the_image_installs_exact_versions_of_its_requirements():
    def lines(name):
        text = (ROOT / name).read_text(encoding="utf-8").replace("\\\n", " ")
        return [line for line in text.splitlines() if line and not line.startswith("#")]

    pinned = {}
    for line in lines("requirements-docker-runtime.txt"):
        requirement, *hashes = line.split("--hash=sha256:")
        assert hashes, line
        name, version = requirement.strip().split("==")
        pinned[canonical(name)] = version
    for line in lines("requirements-docker-runtime.in"):
        requirement = Requirement(line.split("#")[0])
        assert requirement.specifier.contains(pinned[canonical(requirement.name)]), line


def test_imports_and_declared_dependencies_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    declared = {canonical(entry) for entry in project["dependencies"]}
    required, used = set(), set()
    for path in (ROOT / "src").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        used |= imported_packages(ast.walk(tree))
        if path.name not in OPTIONAL_MODULES:
            required |= imported_packages(tree.body)

    distributions = packages_distributions()
    assert {canonical(distributions[name][0]) for name in required} <= declared
    used_distributions = {
        canonical(distribution) for name in used for distribution in distributions.get(name, [])
    }
    assert declared - used_distributions - {"tomli"} == set()
