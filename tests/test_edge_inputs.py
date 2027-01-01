"""Empty and unusual input gives a result instead of an exception."""

import json
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from src.benchmark_harness import run_benchmark_cases
from src.code_budget_knapsack import partition_ast_blocks
from src.code_compression_adapter import _excerpt
from src.code_compressor import CodeLanguage, CodeSemanticCompressor
from src.code_flow_graph import verify_code_flow_delta
from src.compression_advisor import CompressionAdvisor
from src.compression_verifier import CompressionContract
from src.context_advisor import advise_context
from src.context_decay import MAX_ACCESS_EVENTS, AccessTracker
from src.embedding_cache import LRUEmbeddingCache


def test_estimate_for_an_empty_text():
    estimate = CompressionAdvisor().estimate_compression("")
    assert estimate.original_tokens == 0
    assert estimate.token_savings_pct == 0


def test_benchmark_without_cases():
    summary = run_benchmark_cases([])
    assert (summary.total_cases, summary.avg_compression_ratio) == (0, 0.0)


@pytest.mark.parametrize(
    ("document", "failed"),
    [("\ud800", "valid_utf8"), (b"bytes", "document_is_string"), (None, "document_is_string")],
)
def test_invalid_documents_fail_a_check(document, failed):
    result = CompressionContract.check_preconditions(document, "BALANCED")
    assert not result.overall_passed
    assert failed in str(result.to_dict())


def test_function_that_must_not_change():
    before, after = "def f():\n    return 1\n", "def f():\n    return 2\n"

    for code, expected in ((before, []), (after, ["unexpected_change:f"])):
        report = verify_code_flow_delta(before, code, expected_changes={"f": False})
        assert report.missing_expected_changes == expected


def test_blocks_contain_every_line_of_the_code_once():
    code = (
        "@decorator\ndef f(): return 1\n\n"
        "@dataclass(frozen=True)\nclass Point:\n    x: int\n\n"
        "    @property\n    def y(self):\n        return 2\n"
    )
    blocks = partition_ast_blocks(code)
    assert [line for block in blocks for line in block.code.splitlines()] == [
        line for line in code.splitlines() if line
    ]


@pytest.mark.parametrize(
    ("path", "language"),
    [
        ("module.PY", CodeLanguage.PYTHON),
        ("window.pyw", CodeLanguage.PYTHON),
        ("module.mjs", CodeLanguage.JAVASCRIPT),
        ("module.cjs", CodeLanguage.JAVASCRIPT),
        ("module.mts", CodeLanguage.TYPESCRIPT),
        ("module.cts", CodeLanguage.TYPESCRIPT),
        ("notes.txt", CodeLanguage.UNKNOWN),
    ],
)
def test_language_of_a_file(path, language):
    assert CodeSemanticCompressor.detect_language(SimpleNamespace(), path) is language


def test_access_events_are_limited():
    tracker = AccessTracker()
    for number in range(MAX_ACCESS_EVENTS + 5):
        tracker.record_access("doc", timestamp=number)

    events = tracker.get_access_timeline(limit=None)
    assert len(events) == MAX_ACCESS_EVENTS
    assert events[0]["timestamp"] == MAX_ACCESS_EVENTS + 4


def test_embedding_cache_keeps_type_and_limit_when_it_is_loaded(tmp_path):
    path = str(tmp_path / "cache.msgpack")
    cache = LRUEmbeddingCache(max_entries=10, persist_path=path)
    for number in range(4):
        cache.put(f"text {number}", np.ones(3, dtype=np.float32) * number)
    cache.persist()

    loaded = LRUEmbeddingCache(max_entries=2, persist_path=path)

    assert loaded.get_stats()["entries"] == 2
    assert loaded.get("text 0") is None
    assert loaded.get("text 3").dtype == np.float32


@pytest.mark.asyncio
async def test_hidden_key_of_another_workspace_looks_like_an_unknown_key():
    from src.context_visibility import ContextVisibilityManager
    from src.handlers.token_optimization_handlers import handle_manage_context

    manager = ContextVisibilityManager()
    manager.register("secret", "text " * 50, workspace_id="first")

    errors = []
    for key in ("secret", "absent"):
        result = await handle_manage_context(
            {"context_visibility": manager}, {"disable": [key], "workspace_id": "second"}
        )
        errors.append(json.loads(result)["error"].replace(key, "KEY"))
    assert errors[0] == errors[1]


@pytest.mark.parametrize(
    "model", ["claude-haiku-4-5", "claude-sonnet-4-6", "gpt-5.4", "gemini-3.5-flash"]
)
def test_cache_advice_matches_the_profile_of_the_model(model):
    from src.cache_strategy_advisor import advise_cache_strategy
    from src.provider_profiles import get_provider_profile

    advice, profile = advise_cache_strategy(model), get_provider_profile(model)

    price = profile.cached_input_cost_per_million / profile.input_cost_per_million
    assert advice.min_prefix_tokens == profile.minimum_cacheable_tokens
    assert advice.cache_discount_pct == round((1 - price) * 100)


@pytest.mark.parametrize(
    ("model", "cache_type"),
    [("gemini-2.0-flash", "explicit"), ("gemini-3.8-flash", "implicit"), ("gemini", "implicit")],
)
def test_gemini_version_decides_the_cache_type(model, cache_type):
    from src.cache_strategy_advisor import advise_cache_strategy

    assert advise_cache_strategy(model).cache_type == cache_type


@pytest.mark.asyncio
async def test_directory_is_not_scanned_without_a_path_validator(tmp_path):
    from src.handlers.token_optimization_handlers import handle_discover_savings

    with patch("src.savings_discover.ContextAnalyzer.scan_directory") as scan:
        result = json.loads(await handle_discover_savings({}, {"directory": str(tmp_path)}))

    assert result["status"] == "error"
    scan.assert_not_called()


@pytest.mark.asyncio
async def test_search_applies_the_scope_before_the_limit():
    """A compressor without typed results receives the filter as well."""
    from src.handlers.compression_handlers_read import handle_search_semantic
    from src.identity_scope import compose_scoped_file_id

    other = compose_scoped_file_id("doc", workspace_id="first")
    own = compose_scoped_file_id("doc", workspace_id="second")
    ranked = [(f"{other}_n{number}", 0.9) for number in range(5)] + [(f"{own}_n0", 0.5)]

    def search(query, file_id=None, top_k=5, file_filter=None):
        return [
            (node, score)
            for node, score in ranked
            if file_filter is None or file_filter(node.rsplit("_n", 1)[0])
        ][:top_k]

    node = SimpleNamespace(text="own text", importance=0.1, metadata={})
    compressor = SimpleNamespace(
        search_semantic_with_scores=search,
        chunks={f"{own}_n0": node},
        graphs={own: object()},
        _generate_summary=lambda text, **_: text,
    )
    result = await handle_search_semantic(
        {"compressor": compressor}, {"query": "text", "workspace_id": "second", "top_k": 5}
    )
    assert "own text" in result


@pytest.mark.asyncio
async def test_files_with_the_same_name_do_not_replace_each_other(tmp_path):
    from src.batch_manager import batch_ingest_from_files

    paths = []
    for folder in ("first", "second"):
        path = tmp_path / folder / "notes.txt"
        path.parent.mkdir()
        path.write_text(f"Text of the {folder} file.")
        paths.append(str(path))
    other = tmp_path / "other.txt"
    other.write_text("Another text.")

    documents = {}
    with patch("src.batch_manager.BatchCompressionManager") as manager:

        async def compress_batch(batch, on_progress):
            documents.update({document.file_id: document.text for document in batch})
            return []

        manager.return_value.compress_batch = compress_batch
        await batch_ingest_from_files(SimpleNamespace(), [*paths, str(other)])

    assert documents == {
        paths[0]: "Text of the first file.",
        paths[1]: "Text of the second file.",
        "other.txt": "Another text.",
    }


@pytest.mark.asyncio
async def test_matched_files_keep_the_order_of_the_matches(tmp_path):
    from src.handlers import compression_handlers_code_flow as module

    names = [f"file_{number}.py" for number in range(20, 0, -1)]
    search = SimpleNamespace(matches=[{"file": name} for name in names for _ in range(2)])
    repo_map = SimpleNamespace(files=sorted(names), symbols=[])
    with (
        patch("src.tensor_grep_integration.is_available", return_value=True),
        patch("src.tensor_grep_integration.get_repo_map", return_value=repo_map),
        patch("src.tensor_grep_integration.code_search", return_value=search),
    ):
        result = await module.handle_compress_codebase(
            {"path_validator": SimpleNamespace(validate=str)},
            {"directory": str(tmp_path), "query": "name", "max_files": 5},
        )
    assert json.loads(result)["selected_files"] == names[:5]


@pytest.mark.asyncio
async def test_stale_documents_have_the_same_keys_without_access_tracking():
    from src.handlers.compression_handlers import handle_evict_stale

    result = json.loads(await handle_evict_stale({"compressor": SimpleNamespace()}, {}))
    assert (result["stale_documents"], result["evictable"]) == ([], [])


def test_recommended_models_have_the_same_fields_without_documents():
    empty = advise_context([])["recommended_models"]
    small = advise_context([{"doc_id": "a", "tokens": 10, "importance": 0.5}])["recommended_models"]
    assert [set(model) for model in empty] == [set(model) for model in small]
    assert [model["model"] for model in empty] == [model["model"] for model in small]


@pytest.mark.parametrize("text, expected", [("Short.", "Short."), ("x" * 60, "x" * 50 + "...")])
def test_only_shortened_docstrings_end_with_an_ellipsis(text, expected):
    assert _excerpt(text, 50) == expected
