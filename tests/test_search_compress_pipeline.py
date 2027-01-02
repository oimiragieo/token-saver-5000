"""Search and compression of the files in benchmarks/corpus/code.

The tests use tensor-grep if it is installed and a search by file content otherwise.
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import pytest

from src.search_compress_pipeline import SearchCompressResult, _glob_search, search_then_compress

_REPO_ROOT = Path(__file__).resolve().parents[1]
CODE_CORPUS = _REPO_ROOT / "benchmarks" / "corpus" / "code"
CORPUS_DIR = _REPO_ROOT / "benchmarks"


def _corpus_exists() -> bool:
    return CODE_CORPUS.exists() and any(CODE_CORPUS.glob("*.py"))


pytestmark = pytest.mark.skipif(
    not _corpus_exists(),
    reason="Code corpus not found at benchmarks/corpus/code/",
)


def test_search_finds_auth_files():
    matched = _glob_search("authentication", str(CODE_CORPUS))
    basenames = [os.path.basename(p) for p in matched]
    assert "auth.py" in basenames, f"Expected auth.py in {basenames}"


def test_search_finds_database_files():
    matched = _glob_search("database connection", str(CODE_CORPUS))
    basenames = [os.path.basename(p) for p in matched]
    assert "database.py" in basenames, f"Expected database.py in {basenames}"


def test_search_finds_api_files():
    matched = _glob_search("rate limiting", str(CODE_CORPUS))
    basenames = {os.path.basename(p) for p in matched}
    assert basenames & {
        "middleware.py",
        "api.py",
    }, f"Expected middleware.py or api.py in {basenames}"


def test_search_compress_result_fields():
    result = search_then_compress(str(CODE_CORPUS), "authentication")

    assert isinstance(result.query, str)
    assert isinstance(result.files_scanned, int)
    assert isinstance(result.files_matched, int)
    assert isinstance(result.search_method, str)
    assert isinstance(result.matched_files, list)
    assert isinstance(result.total_original_tokens, int)
    assert isinstance(result.total_compressed_tokens, int)
    assert isinstance(result.compression_ratio, float)
    assert isinstance(result.document_savings_pct, float)
    assert isinstance(result.naive_all_tokens, int)
    assert isinstance(result.naive_compressed_tokens, int)
    assert isinstance(result.search_compress_tokens, int)
    assert isinstance(result.search_vs_naive_savings_pct, float)
    assert isinstance(result.search_vs_compress_all_savings_pct, float)
    assert isinstance(result.stages, list)


def test_search_compress_fewer_than_naive():
    result = search_then_compress(str(CODE_CORPUS), "authentication token JWT")
    assert result.search_compress_tokens < result.naive_all_tokens, (
        f"search_compress_tokens={result.search_compress_tokens} "
        f"should be < naive_all_tokens={result.naive_all_tokens}"
    )


def test_search_compress_fewer_than_compress_all():
    result = search_then_compress(str(CODE_CORPUS), "database connection pool")
    assert result.search_compress_tokens <= result.naive_compressed_tokens, (
        f"search_compress_tokens={result.search_compress_tokens} "
        f"should be <= naive_compressed_tokens={result.naive_compressed_tokens}"
    )


def test_search_vs_naive_savings_positive():
    result = search_then_compress(str(CODE_CORPUS), "authentication token JWT")
    assert (
        result.search_vs_naive_savings_pct > 0
    ), f"Expected positive savings vs naive, got {result.search_vs_naive_savings_pct}%"


def test_search_vs_compress_all_savings_nonneg():
    result = search_then_compress(str(CODE_CORPUS), "database connection pool")
    assert result.search_vs_compress_all_savings_pct >= 0, (
        f"Expected non-negative savings vs compress-all, "
        f"got {result.search_vs_compress_all_savings_pct}%"
    )


def test_max_files_limit():
    max_files = 3
    result = search_then_compress(str(CODE_CORPUS), "class", max_files=max_files)
    assert (
        len(result.matched_files) <= max_files
    ), f"Expected <= {max_files} matched files, got {len(result.matched_files)}"


def test_stages_populated():
    result = search_then_compress(str(CODE_CORPUS), "authentication")
    assert result.stages, "stages list should not be empty"
    assert "scan" in result.stages


def test_search_method_is_string():
    result = search_then_compress(str(CODE_CORPUS), "authentication")
    valid_methods = {"tensor_grep", "glob_fallback"}
    assert (
        result.search_method in valid_methods
    ), f"search_method={result.search_method!r} not in {valid_methods}"


def test_empty_directory(tmp_path: Path):
    """An empty directory gives an empty result without an error."""
    result = search_then_compress(str(tmp_path), "authentication")
    assert result.files_scanned == 0
    assert result.files_matched == 0
    assert result.naive_all_tokens == 0
    assert result.search_compress_tokens == 0
    assert "scan" in result.stages


def test_nonexistent_directory():
    result = search_then_compress("/nonexistent/path/that/does/not/exist", "query")
    assert result.files_scanned == 0
    assert result.search_compress_tokens == 0


def test_glob_fallback_works():
    with patch("src.search_compress_pipeline.tg_available", return_value=False):
        result = search_then_compress(str(CODE_CORPUS), "authentication token JWT")

    assert result.search_method == "glob_fallback"
    assert result.files_matched > 0
    assert "auth.py" in [os.path.basename(p) for p in result.matched_files]


def test_compression_ratio_reasonable():
    """The accepted range is wide because the ratio depends on the embedding model."""
    result = search_then_compress(str(CODE_CORPUS), "authentication token JWT")
    if result.total_original_tokens > 0:
        assert (
            1.0 <= result.compression_ratio <= 50.0
        ), f"compression_ratio={result.compression_ratio} out of expected range"


def test_files_scanned_matches_directory():
    import glob as glob_mod

    expected = len(sorted(glob_mod.glob(str(CODE_CORPUS / "**" / "*.py"), recursive=True)))
    result = search_then_compress(str(CODE_CORPUS), "authentication")
    assert (
        result.files_scanned == expected
    ), f"files_scanned={result.files_scanned} != expected={expected}"


def test_run_benchmark_function():
    from src.cli_benchmark.runner import run_search_compress_benchmark

    results = run_search_compress_benchmark(corpus_dir=CORPUS_DIR, verbose=False)
    assert isinstance(results, list)
    assert len(results) > 0, "Expected at least one result"
    for r in results:
        assert isinstance(r, SearchCompressResult)
        assert r.query


def test_directory_without_python_files_is_searched(tmp_path):
    (tmp_path / "main.go").write_text("func authenticate() {}\n" * 50)
    (tmp_path / "util.go").write_text("func format() {}\n" * 50)

    with patch("src.search_compress_pipeline.tg_available", return_value=False):
        result = search_then_compress(str(tmp_path), "authenticate")

    assert result.files_scanned == 2
    assert [Path(path).name for path in result.matched_files] == ["main.go"]
    assert 0 < result.total_original_tokens < result.naive_all_tokens
