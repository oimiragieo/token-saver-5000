"""Check the version, the license and the legal files in the archives for PyPI."""

import os
import sys
import tarfile
import zipfile
from email.parser import BytesParser
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]
PROJECT = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def _check_metadata(data: bytes) -> None:
    metadata = BytesParser().parsebytes(data, headersonly=True)
    for header, key in (
        ("Name", "name"),
        ("Version", "version"),
        ("License-Expression", "license"),
    ):
        if metadata.get_all(header) != [PROJECT[key]]:
            raise ValueError(f"The field {header} differs from pyproject.toml")
    if sorted(metadata.get_all("License-File", [])) != sorted(PROJECT["license-files"]):
        raise ValueError("The list of license files differs from pyproject.toml")


def check_distribution(dist: Path, tag: str) -> None:
    version = PROJECT["version"]
    if tag and tag not in {f"v{version}", f"pypi-{version}"}:
        raise ValueError(f"The release tag {tag!r} does not match version {version}")

    stem = f"gotcontext_server-{version}"
    wheel = dist / f"{stem}-py3-none-any.whl"
    source = dist / f"{stem}.tar.gz"
    if set(dist.iterdir()) != {wheel, source}:
        raise ValueError(
            f"The directory must contain {wheel.name} and {source.name} and no other file"
        )

    with zipfile.ZipFile(wheel) as whl, tarfile.open(source) as sdist:
        _check_metadata(whl.read(f"{stem}.dist-info/METADATA"))
        _check_metadata(sdist.extractfile(f"{stem}/PKG-INFO").read())
        for name in PROJECT["license-files"]:
            original = (ROOT / name).read_bytes()
            if not original.strip() or whl.read(f"{stem}.dist-info/licenses/{name}") != original:
                raise ValueError(f"{name} in the wheel is empty or differs from the repository")
            if sdist.extractfile(f"{stem}/{name}").read() != original:
                raise ValueError(f"{name} in the source archive differs from the repository")


if __name__ == "__main__":
    check_distribution(ROOT / "dist", os.environ.get("RELEASE_TAG", ""))
    print(
        f"Verified {PROJECT['name']} {PROJECT['version']} {PROJECT['license']} in wheel and sdist"
    )
