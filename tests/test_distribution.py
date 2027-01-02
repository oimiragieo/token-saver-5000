"""The files accepted here are the files published to PyPI."""

import io
import tarfile
import zipfile

import pytest

from scripts.check_distribution import PROJECT, ROOT, check_distribution


def _archives(tmp_path, *, license_name="BUSL-1.1", bad_sdist=False):
    version = PROJECT["version"]
    stem = f"gotcontext_server-{version}"
    files = {name: (ROOT / name).read_bytes() for name in PROJECT["license-files"]}
    metadata = (
        f"Name: gotcontext-server\nVersion: {version}\nLicense-Expression: {license_name}\n"
        + "".join(f"License-File: {name}\n" for name in files)
    ).encode()
    with zipfile.ZipFile(tmp_path / f"{stem}-py3-none-any.whl", "w") as wheel:
        wheel.writestr(f"{stem}.dist-info/METADATA", metadata)
        for name, data in files.items():
            wheel.writestr(f"{stem}.dist-info/licenses/{name}", data)
    if bad_sdist:
        files["NOTICE"] = b"stale notice"
    with tarfile.open(tmp_path / f"{stem}.tar.gz", "w:gz") as archive:
        for name, data in {**files, "PKG-INFO": metadata}.items():
            member = tarfile.TarInfo(f"{stem}/{name}")
            member.size = len(data)
            archive.addfile(member, io.BytesIO(data))
    return version


def test_check_accepts_both_tags_and_rejects_surplus_files(tmp_path):
    version = _archives(tmp_path)
    for tag in ("", f"v{version}", f"pypi-{version}"):
        check_distribution(tmp_path, tag)
    with pytest.raises(ValueError, match="tag"):
        check_distribution(tmp_path, "v0.11.0")
    (tmp_path / "stale.whl").touch()
    with pytest.raises(ValueError, match="no other file"):
        check_distribution(tmp_path, "")


@pytest.mark.parametrize(
    "options, expected",
    [({"license_name": "MIT"}, "License-Expression"), ({"bad_sdist": True}, "NOTICE")],
)
def test_check_rejects_changed_license_metadata_or_notice(tmp_path, options, expected):
    _archives(tmp_path, **options)
    with pytest.raises(ValueError, match=expected):
        check_distribution(tmp_path, "")
