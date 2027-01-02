"""Files with a byte order mark, as written by Windows editors and PowerShell."""

import pytest

from src.code_budget_knapsack import partition_ast_blocks
from src.code_flow_graph import extract_code_flow
from src.dead_code_detector import detect_dead_files
from src.file_sync_manager import FileSyncManager
from src.filter_rules import FilterRuleEngine
from src.handlers.compression_handlers_extended import _read_matching_files
from src.structural_summary import generate_structural_summary
from src.text_files import read_text_file, without_byte_order_mark
from src.version_manager import VersionManager

TEXT = "# Größe\r\n\r\n- 30 €\r\n"


class _AnyPath:
    def validate(self, path):
        return path


@pytest.mark.parametrize(
    "encoding",
    ["utf-8", "utf-8-sig", "utf-16", "utf-32"],  # Python writes a mark for the last three.
)
def test_the_byte_order_mark_selects_the_encoding(tmp_path, encoding):
    path = tmp_path / "notes.md"
    path.write_bytes(TEXT.encode(encoding))
    assert read_text_file(path) == TEXT.replace("\r\n", "\n")
    assert read_text_file(path, newline="") == TEXT
    (document,) = _read_matching_files(tmp_path, _AnyPath(), {"patterns": ["*.md"]})[2]
    assert document.text == TEXT.replace("\r\n", "\n")


def test_big_endian_text_and_short_files(tmp_path):
    path = tmp_path / "notes.md"
    path.write_bytes(b"\xfe\xff" + TEXT.encode("utf-16-be"))
    assert read_text_file(path, newline="") == TEXT
    for content, expected in ((b"", ""), (b"a", "a"), (b"\xef\xbb\xbf", ""), (b"\xff\xfe", "")):
        path.write_bytes(content)
        assert read_text_file(path) == expected


def test_invalid_bytes_are_replaced_or_reported(tmp_path):
    path = tmp_path / "notes.md"
    path.write_bytes(b"caf\xe9")
    assert read_text_file(path) == "caf\ufffd"
    with pytest.raises(UnicodeDecodeError):
        read_text_file(path, errors="strict")


def test_an_imported_file_is_not_dead_if_the_importing_file_starts_with_a_mark(tmp_path):
    (tmp_path / "main.py").write_text("import helper\n\nhelper.run()\n", encoding="utf-8-sig")
    (tmp_path / "helper.py").write_text("def run(): ...\n")
    assert detect_dead_files(str(tmp_path)).dead_files == []


def test_code_with_a_mark_is_parsed():
    code = "\ufeffimport os\n\n\ndef load(path: str) -> str:\n    return os.fspath(path)\n"
    assert list(extract_code_flow(code)) == ["load"]
    assert (
        "def load(path: str) -> str: ..." in generate_structural_summary(code, "a.py").summary_text
    )
    assert [block.kind for block in partition_ast_blocks(code)] == ["import", "signature", "return"]
    assert without_byte_order_mark(code) == code[1:]


def test_filter_rules_with_a_mark_are_used(tmp_path):
    path = tmp_path / "filters.toml"
    path.write_text('[filters.short]\nmatch_command = "^make"\nhead_lines = 1\n', "utf-8-sig")
    assert list(FilterRuleEngine._load_file(str(path)).rules) == ["short"]


def test_a_mark_is_not_a_change_of_the_file(tmp_path):
    path = tmp_path / "notes.md"
    path.write_text("# Title\n", encoding="utf-8-sig")
    for text in ("# Title\n", "\ufeff# Title\n"):
        manager = FileSyncManager()
        manager.register_file("doc", str(path), text)
        assert manager.check_file_sync("doc")["in_sync"]
        versions = VersionManager(storage_dir=str(tmp_path / f"versions{len(text)}"))
        versions.add_version("doc", text, "checksum", file_path=str(path))
        assert "No differences" in versions.diff_with_current_file("doc")
