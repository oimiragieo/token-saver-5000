"""``cache_stable_prefix`` never depends on the query.

Clients cache this text. If the skeleton without a query is not in the in-process cache, for example
after a restart, it must be generated again. The skeleton for the query must not be returned in its
place.
"""

import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

import src.handlers.compression_handlers as ch
from tests.test_onnx_torch_free_path import _model_is_cached


class _FakeSkeletonResponse:
    """The fields of SkeletonResponse that the handler reads."""

    def __init__(self, skeleton_text: str):
        self.skeleton_text = skeleton_text
        self.total_nodes = 3
        self.total_tokens = 300
        self.skeleton_tokens = 30
        self.compression_ratio = 10.0
        self.node_map = {}


class _FakeCompressor:
    """A compressor whose skeleton text contains the query.

    ``_baseline_skeleton_cache`` is empty, as after a restart.
    """

    def __init__(self):
        self._baseline_skeleton_cache: dict = {}

    def _generate_skeleton(self, file_id, query=None, **kwargs):
        if query is None:
            return _FakeSkeletonResponse(f"BASELINE::{file_id}")
        return _FakeSkeletonResponse(f"QUERY::{file_id}::{query}")


def _context():
    compressor = _FakeCompressor()
    sync_manager = type("SM", (), {"file_metadata": {}})()
    return {"compressor": compressor, "sync_manager": sync_manager}, compressor


async def _read(context, query):
    args = {
        "file_id": "doc1",
        "selection_mode": "query_guided",
        "query": query,
        "cache_stable_prefix": True,
    }
    with patch("src.handlers.compression_handlers_read.validate_file_id"):
        result = await ch.handle_read_skeleton(context, args)
    return json.loads(result)


class TestCacheStablePrefixContract:
    @pytest.mark.asyncio
    async def test_queries_share_one_prefix_on_cache_miss(self):
        """Two queries get the same prefix when the cache is empty."""
        context, _ = _context()

        data_a = await _read(context, "query about topic A")
        data_b = await _read(context, "an entirely different query B")

        assert data_a["cache_stable_prefix"], "cache_stable_prefix must be non-empty"
        assert data_b["cache_stable_prefix"], "cache_stable_prefix must be non-empty"

        assert (
            data_a["cache_stable_prefix"] == data_b["cache_stable_prefix"]
        ), "cache_stable_prefix differs between two queries when the cache is empty"
        # This skeleton was generated without a query.
        assert data_a["cache_stable_prefix"] == "BASELINE::doc1"

    @pytest.mark.asyncio
    async def test_cache_hit_still_returns_cached_baseline(self):
        """A cached skeleton is returned unchanged."""
        context, compressor = _context()
        compressor._baseline_skeleton_cache["doc1"] = "CACHED-AT-INGEST::doc1"

        data = await _read(context, "some query")

        assert data["cache_stable_prefix"] == "CACHED-AT-INGEST::doc1"

    @pytest.mark.asyncio
    async def test_baseline_mode_path_is_unchanged(self):
        """In the baseline mode the prefix is the skeleton itself."""
        context, _ = _context()
        args = {"file_id": "doc1", "selection_mode": "baseline", "cache_stable_prefix": True}

        with patch("src.handlers.compression_handlers_read.validate_file_id"):
            result = await ch.handle_read_skeleton(context, args)
        data = json.loads(result)

        assert data["cache_stable_prefix"], "cache_stable_prefix must be non-empty"
        assert data["cache_stable_prefix"] == data["skeleton_text"] == "BASELINE::doc1"


class TestCacheStablePrefixContractRealCompressor:
    """The same case with a model, whose cached skeleton is removed after ingest."""

    @pytest.mark.skipif(not _model_is_cached(), reason="ONNX model not in the local cache")
    @pytest.mark.asyncio
    async def test_real_compressor_stable_prefix_survives_cache_miss(self):
        from src.semantic_compressor import SemanticCompressor

        compressor = SemanticCompressor()
        text = "\n\n".join(
            [
                "Authentication services validate access tokens and rotate refresh credentials.",
                "Billing services calculate invoices, credits, and payment retries.",
                "Session management tracks device activity and expiration windows.",
                "Audit logging stores privileged actions for compliance review.",
            ]
        )
        await compressor.ingest_file_async(text, "real_cache_doc")

        # Without the cached entry the handler must call `_generate_skeleton`.
        baseline_cache = getattr(compressor, "_baseline_skeleton_cache", None)
        assert (
            isinstance(baseline_cache, dict) and "real_cache_doc" in baseline_cache
        ), "the ingest must have filled the cache for this file_id"
        del baseline_cache["real_cache_doc"]
        assert "real_cache_doc" not in baseline_cache

        context = {
            "compressor": compressor,
            "sync_manager": SimpleNamespace(file_metadata={}),
        }

        with patch("src.handlers.compression_handlers_read.validate_file_id"):
            result_a = await ch.handle_read_skeleton(
                context,
                {
                    "file_id": "real_cache_doc",
                    "cache_stable_prefix": True,
                    "selection_mode": "query_guided",
                    "query": "how do refresh tokens get rotated",
                },
            )
            result_b = await ch.handle_read_skeleton(
                context,
                {
                    "file_id": "real_cache_doc",
                    "cache_stable_prefix": True,
                    "selection_mode": "query_guided",
                    "query": "what does the audit log record for compliance",
                },
            )

        data_a = json.loads(result_a)
        data_b = json.loads(result_b)

        assert data_a["cache_stable_prefix"], "cache_stable_prefix must be non-empty"
        assert data_a["cache_stable_prefix"] == data_b["cache_stable_prefix"], (
            "a real SemanticCompressor's recompute diverged across two "
            "different queries on a genuine cache miss"
        )
