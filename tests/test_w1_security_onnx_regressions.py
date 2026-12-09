"""Regression tests for Wave 1 security & ONNX batching fixes (Findings #1, #2, #5, #11)."""

from __future__ import annotations

import gzip
import json
import socket
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest

from src.account_registry import registry_account
from src.afm import AFMConfig, FocusManager, Message
from src.dataset_registry import DatasetRegistry
from src.embeddings_onnx import ONNXEmbeddingManager
from src.experiment_tracker import ExperimentTracker
from src.handlers import token_optimization_handlers as toh
from src.handlers.compression_handlers_common import validate_node_ids
from src.handlers.compression_handlers_extended import (
    handle_advise_context,
    handle_generate_rewrite_prompt,
)
from src.handlers.compression_handlers_ingest import (
    handle_ingest,
    handle_modulate_region,
)
from src.handlers.mcp_core import route_tool_call
from src.handlers.resource_handlers import handle_check_environment
from src.handlers.temporal_handlers import (
    handle_invalidate_fact,
    handle_list_fact_history,
)
from src.identity_scope import compose_scoped_file_id
from src.persistence import PersistenceManager
from src.semantic_modulator.app.ace_context_manager import ACEContextManager
from src.url_fetcher import (
    URLFetchError,
    _is_blocked_hostname,
    _is_private_ip,
    fetch_url,
)

# ===========================================================================
# Finding #1: Cross-tenant document isolation & siblings
# ===========================================================================


@pytest.mark.asyncio
async def test_advise_context_isolates_tenant_docs_and_explain_text(
    characterization_context_factory,
):
    ctx = characterization_context_factory()

    alice_text = "Alice confidential roadmap for alpha release and private milestones. " * 3
    bob_text = "Bob confidential budget for beta launch and secret contracts. " * 3
    unscoped_text = "Public baseline documentation for single-tenant legacy mode. " * 3

    await handle_ingest(ctx, {"text": alice_text, "file_id": "secret_doc", "user_id": "alice"})
    await handle_ingest(ctx, {"text": bob_text, "file_id": "secret_doc", "user_id": "bob"})
    await handle_ingest(ctx, {"text": unscoped_text, "file_id": "public_doc"})

    captured_combined: list[str] = []
    from src.compression_advisor import CompressionAdvisor as RealAdvisor

    class _SpyAdvisor:
        def advise_with_cache_economics(self, text, profile=None, expected_hit_rate=0.5):
            captured_combined.append(text)
            return RealAdvisor().advise_with_cache_economics(
                text, profile=profile, expected_hit_rate=expected_hit_rate
            )

    with patch("src.compression_advisor.CompressionAdvisor", _SpyAdvisor):
        alice_out = json.loads(
            await handle_advise_context(ctx, {"user_id": "alice", "explain": True})
        )
        unscoped_out = json.loads(await handle_advise_context(ctx, {"explain": True}))

    alice_doc_ids = [d["doc_id"] for d in alice_out["token_breakdown"]]
    assert alice_doc_ids == ["secret_doc"]
    assert all("scope__" not in doc_id for doc_id in alice_doc_ids)
    assert "alice confidential roadmap" in captured_combined[0].lower()
    assert "bob confidential budget" not in captured_combined[0].lower()
    assert "public baseline" not in captured_combined[0].lower()

    unscoped_doc_ids = [d["doc_id"] for d in unscoped_out["token_breakdown"]]
    assert unscoped_doc_ids == ["public_doc"]
    assert "bob confidential budget" not in captured_combined[1].lower()
    assert "alice confidential roadmap" not in captured_combined[1].lower()


@pytest.mark.asyncio
async def test_generate_rewrite_prompt_blocks_cross_tenant_doc_read(
    characterization_context_factory,
):
    ctx = characterization_context_factory()
    alice_secret = "ALICE_TOP_SECRET_TOKEN_XYZ " * 6
    await handle_ingest(ctx, {"text": alice_secret, "file_id": "secret_doc", "user_id": "alice"})

    scoped_alice_id = compose_scoped_file_id("secret_doc", user_id="alice")

    bob_attempt_raw = json.loads(
        await handle_generate_rewrite_prompt(ctx, {"doc_id": "secret_doc", "user_id": "bob"})
    )
    bob_attempt_forged = json.loads(
        await handle_generate_rewrite_prompt(ctx, {"doc_id": scoped_alice_id, "user_id": "bob"})
    )
    unscoped_attempt = json.loads(
        await handle_generate_rewrite_prompt(ctx, {"doc_id": scoped_alice_id})
    )
    alice_ok = json.loads(
        await handle_generate_rewrite_prompt(ctx, {"doc_id": "secret_doc", "user_id": "alice"})
    )

    assert "ALICE_TOP_SECRET_TOKEN_XYZ" not in bob_attempt_raw["user_prompt"]
    assert "ALICE_TOP_SECRET_TOKEN_XYZ" not in bob_attempt_forged["user_prompt"]
    assert "ALICE_TOP_SECRET_TOKEN_XYZ" not in unscoped_attempt["user_prompt"]
    assert "ALICE_TOP_SECRET_TOKEN_XYZ" in alice_ok["user_prompt"]


@pytest.mark.asyncio
async def test_modulate_region_and_validate_node_ids_block_cross_tenant_nodes(
    characterization_context_factory,
):
    ctx = characterization_context_factory()
    ctx["blind_spot_detector"] = MagicMock()
    ctx["halo_detector"] = MagicMock()
    await handle_ingest(
        ctx,
        {
            "text": "Alice private architectural notes for internal audit. " * 4,
            "file_id": "notes",
            "user_id": "alice",
        },
    )
    scoped_alice = compose_scoped_file_id("notes", user_id="alice")
    alice_nodes = [nid for nid in ctx["compressor"].chunks if nid.startswith(scoped_alice)]
    assert alice_nodes

    # Cross-tenant call must fail as not found without leaking foreign IDs or mutating history
    with pytest.raises(ValueError, match="not found"):
        await handle_modulate_region(
            ctx, {"node_ids": [alice_nodes[0]], "fidelity_level": "RAW", "user_id": "bob"}
        )
    assert ctx["retrieval_history"].get(scoped_alice, []) == []

    # Unscoped caller must also be rejected for scoped nodes
    with pytest.raises(ValueError, match="not found"):
        await handle_modulate_region(ctx, {"node_ids": [alice_nodes[0]], "fidelity_level": "RAW"})
    assert ctx["retrieval_history"].get(scoped_alice, []) == []

    # validate_node_ids with args must also reject without leaking foreign nodes
    with pytest.raises(ValueError) as exc_info:
        validate_node_ids([f"{scoped_alice}_n999"], ctx, args={"user_id": "bob"})
    assert alice_nodes[0] not in str(exc_info.value)

    # Same-tenant call succeeds and records retrieval_history
    out = await handle_modulate_region(
        ctx, {"node_ids": [alice_nodes[0]], "fidelity_level": "RAW", "user_id": "alice"}
    )
    assert "Alice private architectural notes" in out
    assert scoped_alice in ctx["retrieval_history"]


@pytest.mark.asyncio
async def test_temporal_fact_history_and_invalidate_fact_enforce_scope(
    characterization_context_factory,
):
    ctx = characterization_context_factory()
    ctx["blind_spot_detector"] = MagicMock()
    ctx["halo_detector"] = MagicMock()
    await handle_ingest(
        ctx,
        {"text": "Alice secret fact version one. " * 3, "file_id": "alice_doc", "user_id": "alice"},
    )
    await handle_ingest(
        ctx,
        {"text": "Bob secret fact version one. " * 3, "file_id": "bob_doc", "user_id": "bob"},
    )
    await handle_ingest(
        ctx,
        {"text": "Public unscoped fact version one. " * 3, "file_id": "public_doc"},
    )

    alice_history = json.loads(await handle_list_fact_history(ctx, {"user_id": "alice"}))
    assert alice_history["facts"]
    assert all(f["file_id"] == "alice_doc" for f in alice_history["facts"])

    unscoped_history = json.loads(await handle_list_fact_history(ctx, {}))
    assert unscoped_history["facts"]
    assert all(f["file_id"] == "public_doc" for f in unscoped_history["facts"])

    alice_fact_id = alice_history["facts"][0]["fact_id"]

    # Bob cannot invalidate Alice's fact
    with pytest.raises(ValueError, match="not found"):
        await handle_invalidate_fact(
            ctx, {"fact_id": alice_fact_id, "reason": "tamper", "user_id": "bob"}
        )
    # Unscoped caller cannot invalidate Alice's fact
    with pytest.raises(ValueError, match="not found"):
        await handle_invalidate_fact(ctx, {"fact_id": alice_fact_id, "reason": "tamper"})

    # Fact remains active for Alice
    still_active = json.loads(
        await handle_list_fact_history(ctx, {"user_id": "alice", "include_invalidated": False})
    )
    assert any(f["fact_id"] == alice_fact_id for f in still_active["facts"])

    # Alice can invalidate her own fact
    ok = json.loads(
        await handle_invalidate_fact(
            ctx, {"fact_id": alice_fact_id, "reason": "obsolete", "user_id": "alice"}
        )
    )
    assert ok["status"] == "success"


@pytest.mark.asyncio
async def test_check_environment_filters_counts_and_stale_documents_by_scope(tmp_path: Path):
    f_alice = tmp_path / "alice.txt"
    f_bob = tmp_path / "bob.txt"
    f_alice.write_text("alice", encoding="utf-8")
    f_bob.write_text("bob", encoding="utf-8")

    alice_id = compose_scoped_file_id("doc_a", user_id="alice")
    bob_id = compose_scoped_file_id("doc_b", user_id="bob")

    compressor = SimpleNamespace(
        graphs={alice_id: object(), bob_id: object(), "unscoped_doc": object()},
        chunks={
            f"{alice_id}_n0": object(),
            f"{alice_id}_n1": object(),
            f"{bob_id}_n0": object(),
            "unscoped_doc_n0": object(),
        },
        model=object(),
    )
    sync_manager = MagicMock()
    sync_manager.export_metadata.return_value = {
        alice_id: {"file_path": str(f_alice), "mtime": 0},
        bob_id: {"file_path": str(f_bob), "mtime": 0},
    }
    ctx = {"compressor": compressor, "sync_manager": sync_manager}

    alice_env = json.loads(await handle_check_environment(ctx, {"user_id": "alice"}))
    assert alice_env["total_documents"] == 1
    assert alice_env["total_chunks"] == 2
    assert alice_env["stale_documents"] == ["doc_a"]
    assert alice_env["stale_count"] == 1

    unscoped_env = json.loads(await handle_check_environment(ctx, {}))
    assert unscoped_env["total_documents"] == 1
    assert unscoped_env["total_chunks"] == 1
    assert unscoped_env["stale_documents"] == []


# ===========================================================================
# Finding #2: AFM path traversal & per-account state isolation
# ===========================================================================


def test_persistence_afm_history_rejects_path_traversal_and_isolates_accounts(tmp_path: Path):
    pm = PersistenceManager(storage_dir=str(tmp_path))
    msg = [Message(role="user", content="secret message", turn_index=0)]

    for bad_id in ("../escape", "..\\escape", "/etc/passwd", "sub/dir", "C:\\temp\\x", ""):
        assert pm.save_afm_history(bad_id, msg, 1) is False
        assert pm.load_afm_history(bad_id) is None
        assert pm.delete_afm_history(bad_id) is False

    tok_a = registry_account.set("acct-a")
    try:
        assert pm.save_afm_history("shared_sess", msg, 1) is True
        assert pm.list_afm_sessions() == ["shared_sess"]
    finally:
        registry_account.reset(tok_a)

    tok_b = registry_account.set("acct-b")
    try:
        assert pm.load_afm_history("shared_sess") is None
        assert pm.list_afm_sessions() == []
        assert pm.delete_afm_history("shared_sess") is False
    finally:
        registry_account.reset(tok_b)

    tok_a2 = registry_account.set("acct-a")
    try:
        loaded = pm.load_afm_history("shared_sess")
        assert loaded is not None
        assert loaded["messages"][0].content == "secret message"
    finally:
        registry_account.reset(tok_a2)


@pytest.mark.asyncio
async def test_afm_handlers_isolate_focus_manager_and_disk_across_accounts(tmp_path: Path):
    pm = PersistenceManager(storage_dir=str(tmp_path))
    fm = FocusManager(AFMConfig())

    ctx_a = {"_registry_account": "acct-a", "focus_manager": fm, "persistence": pm}
    ctx_b = {"_registry_account": "acct-b", "focus_manager": fm, "persistence": pm}

    await route_tool_call(
        "afm_add_message",
        {"role": "user", "content": "Alice peanut allergy critical secret"},
        ctx_a,
    )
    export_a = await route_tool_call("afm_export_history", {"session_id": "default"}, ctx_a)
    assert "AFM Export Complete" in export_a

    stats_b = await route_tool_call("afm_get_stats", {}, ctx_b)
    assert "Total messages: 0" in stats_b

    import_b = await route_tool_call("afm_import_history", {"session_id": "default"}, ctx_b)
    assert "AFM Import Failed" in import_b
    assert "(none)" in import_b


@pytest.mark.asyncio
async def test_ace_contexts_and_handlers_isolate_accounts():
    ace_contexts = ACEContextManager(max_contexts=2)
    from src.ace_framework import ACEFramework

    ace_framework = ACEFramework()
    ctx_a = {
        "_registry_account": "acct-a",
        "ace_framework": ace_framework,
        "ace_contexts": ace_contexts,
    }
    ctx_b = {
        "_registry_account": "acct-b",
        "ace_framework": ace_framework,
        "ace_contexts": ace_contexts,
    }

    await route_tool_call(
        "ace_grow_context",
        {
            "context_id": "shared_ctx",
            "bullets": [{"text": "Tenant A secret bullet", "bullet_type": "strategy"}],
        },
        ctx_a,
    )

    # Tenant B spamming contexts must not evict or read Tenant A
    for i in range(4):
        await route_tool_call(
            "ace_grow_context",
            {
                "context_id": f"b_ctx_{i}",
                "bullets": [{"text": f"B bullet {i}", "bullet_type": "tactic"}],
            },
            ctx_b,
        )

    b_shared = json.loads(
        await route_tool_call("ace_get_playbook", {"context_id": "shared_ctx"}, ctx_b)
    )
    assert b_shared["total_bullets"] == 0

    a_shared = json.loads(
        await route_tool_call("ace_get_playbook", {"context_id": "shared_ctx"}, ctx_a)
    )
    assert a_shared["total_bullets"] == 1
    assert "Tenant A secret bullet" in a_shared["bullets"][0]["text"]


@pytest.mark.asyncio
async def test_experiment_tracker_isolates_runs_across_accounts():
    ds_reg = DatasetRegistry(seed_defaults=False)
    tracker = ExperimentTracker(dataset_registry=ds_reg, max_runs=10)
    case = {
        "case_id": "c1",
        "name": "Case 1",
        "text": "Stable prefixes enable prompt cache hits across requests. " * 4,
        "min_compression_ratio": 0.0,
        "min_token_savings_pct": 0.0,
    }

    ctx_a = {
        "_registry_account": "acct-a",
        "dataset_registry": ds_reg,
        "experiment_tracker": tracker,
    }
    ctx_b = {
        "_registry_account": "acct-b",
        "dataset_registry": ds_reg,
        "experiment_tracker": tracker,
    }

    await route_tool_call(
        "create_dataset",
        {"name": "ds1", "description": "A dataset", "cases": [case]},
        ctx_a,
    )
    run_a = json.loads(await route_tool_call("run_experiment", {"dataset_name": "ds1"}, ctx_a))
    run_id_a = run_a["run"]["run_id"]

    await route_tool_call(
        "create_dataset",
        {"name": "ds1", "description": "B dataset", "cases": [case]},
        ctx_b,
    )
    run_b = json.loads(await route_tool_call("run_experiment", {"dataset_name": "ds1"}, ctx_b))
    run_id_b = run_b["run"]["run_id"]

    with pytest.raises(ValueError, match="Unknown experiment run"):
        await route_tool_call("get_experiment_run", {"run_id": run_id_a}, ctx_b)

    with pytest.raises(ValueError, match="Unknown experiment run"):
        await route_tool_call(
            "compare_experiment_runs",
            {"run_id_a": run_id_a, "run_id_b": run_id_b},
            ctx_b,
        )

    fetched_a = json.loads(await route_tool_call("get_experiment_run", {"run_id": run_id_a}, ctx_a))
    assert fetched_a["run"]["run_id"] == run_id_a


@pytest.mark.asyncio
async def test_token_optimization_stores_isolate_accounts(monkeypatch, tmp_path: Path):
    import src.tee_recovery as tr

    monkeypatch.setattr(
        tr,
        "get_default_tee_dir",
        lambda: str(tmp_path / "tee" / (registry_account.get() or "root")),
    )

    ctx_a = {"_registry_account": "acct-tok-a"}
    ctx_b = {"_registry_account": "acct-tok-b"}
    sess = "shared-opt-sess"

    try:
        await route_tool_call(
            "configure_for_client",
            {"model_id": "gpt-4o", "session_id": sess},
            ctx_a,
        )
        await route_tool_call(
            "set_compression_profile",
            {"profile_name": "minimal", "session_id": sess},
            ctx_a,
        )
        await route_tool_call(
            "check_budget",
            {"workspace_id": "ws-shared", "record_tokens": 5000, "session_limit": 10000},
            ctx_a,
        )

        # Tenant B must see defaults and 0 budget usage
        prof_b = json.loads(
            await route_tool_call("get_compression_profile", {"session_id": sess}, ctx_b)
        )
        assert prof_b["active_profile"]["name"] == "balanced"

        budget_b = json.loads(
            await route_tool_call(
                "check_budget", {"workspace_id": "ws-shared", "session_limit": 10000}, ctx_b
            )
        )
        assert budget_b["limits"][0]["current_tokens"] == 0

        tok_a = registry_account.set("acct-tok-a")
        try:
            assert toh._session_config_store.get_config(sess).model_id == "gpt-4o"
            store_a = toh._get_tee_store(sess)
            entry_id = store_a.store(
                "secret raw output " * 50,
                "short",
                80.0,
                source="pytest",
                workspace_id="ws-shared",
                session_id=sess,
            )
            assert entry_id is not None
        finally:
            registry_account.reset(tok_a)

        tok_b = registry_account.set("acct-tok-b")
        try:
            assert toh._session_config_store.get_config(sess).model_id == "default"
        finally:
            registry_account.reset(tok_b)

        tee_b = json.loads(
            await route_tool_call(
                "list_tee_entries",
                {"workspace_id": "ws-shared", "session_id": sess},
                ctx_b,
            )
        )
        assert tee_b["entries"] == []
    finally:
        for acct in ("acct-tok-a", "acct-tok-b"):
            tok = registry_account.set(acct)
            try:
                toh._tee_stores.pop(sess, None)
                toh._budget_monitors.pop("ws-shared", None)
                toh._session_journals.pop(sess, None)
                toh._savings_trackers.pop(sess, None)
            finally:
                registry_account.reset(tok)


# ===========================================================================
# Finding #5: url_fetcher.py SSRF & decompression bomb hardening
# ===========================================================================


@pytest.mark.parametrize(
    "ip_str",
    ["100.64.0.1", "100.100.100.200", "fec0::1", "::ffff:100.64.0.1"],
)
def test_is_private_ip_blocks_non_global_and_site_local(ip_str: str):
    assert _is_private_ip(ip_str) is True


@pytest.mark.parametrize(
    "host",
    ["metadata.google.internal.", "metadata.aws.internal.", "service.internal.", "INTERNAL."],
)
def test_is_blocked_hostname_normalizes_trailing_dot(host: str):
    assert _is_blocked_hostname(host) is True


@pytest.mark.asyncio
async def test_fetch_url_rejects_userinfo_and_fragments():
    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")
    )
    for bad_url in (
        "https://user:pass@example.com/doc.txt",
        "https://user@example.com/doc.txt",
        "https://example.com/doc.txt#section",
    ):
        with pytest.raises(URLFetchError) as exc_info:
            await fetch_url(bad_url, _transport=transport)
        assert exc_info.value.code == "invalid_url"


@pytest.mark.asyncio
async def test_fetch_url_bounds_dns_resolution_timeout(monkeypatch):
    import src.url_fetcher as uf

    monkeypatch.setattr(uf, "_DNS_RESOLVE_TIMEOUT_S", 0.05)

    def _hanging_getaddrinfo(*_args, **_kwargs):
        time.sleep(0.3)
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]

    with patch("src.url_fetcher.socket.getaddrinfo", side_effect=_hanging_getaddrinfo):
        with pytest.raises(URLFetchError) as exc_info:
            await fetch_url("https://example.com/doc.txt")
    assert exc_info.value.code == "timeout"


@pytest.mark.asyncio
async def test_fetch_url_passes_trust_env_false_and_accept_encoding_identity():
    captured_client_kwargs: dict = {}
    captured_headers: dict = {}

    orig_async_client = httpx.AsyncClient

    def _spy_client(**kwargs):
        captured_client_kwargs.update(kwargs)
        return orig_async_client(**kwargs)

    def handler(req: httpx.Request) -> httpx.Response:
        captured_headers.update(dict(req.headers))
        return httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")

    transport = httpx.MockTransport(handler)
    with patch("src.url_fetcher.httpx.AsyncClient", side_effect=_spy_client):
        result = await fetch_url("https://example.com/doc.txt", _transport=transport)

    assert result == "ok"
    assert captured_client_kwargs.get("trust_env") is False
    assert captured_headers.get("accept-encoding") == "identity"


@pytest.mark.asyncio
async def test_fetch_url_rejects_compressed_content_encoding_and_uses_aiter_raw():
    compressed_payload = gzip.compress(b"A" * (12 * 1024 * 1024))
    gzip_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/plain", "content-encoding": "gzip"},
            content=compressed_payload,
        )
    )
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/bomb.txt", _transport=gzip_transport)
    assert exc_info.value.code == "content_encoding_not_allowed"

    # Also verify raw streaming enforces _MAX_BYTES without calling aiter_bytes()
    oversized_chunk = b"x" * (6 * 1024 * 1024)

    async def _raw_stream():
        yield oversized_chunk
        yield oversized_chunk

    raw_transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/plain", "content-encoding": "identity"},
            content=_raw_stream(),
        )
    )
    with pytest.raises(URLFetchError) as exc_info2:
        await fetch_url("https://example.com/raw_big.txt", _transport=raw_transport)
    assert exc_info2.value.code == "too_large"


# ===========================================================================
# Finding #11: ONNX batch_size=32 + length-sorted bucketing
# ===========================================================================


def _build_heterogeneous_raw_manager():
    m = ONNXEmbeddingManager(model_name="BAAI/bge-small-en-v1.5")
    batch_sizes_seen: list[int] = []
    max_lens_seen: list[int] = []

    class _DynamicStubTokenizer:
        def encode_batch(self, texts):
            # Pad each micro-batch only to the longest text in THAT micro-batch.
            max_len = max(max(1, len(t)) for t in texts)
            max_lens_seen.append(max_len)
            out = []
            for t in texts:
                tok_len = max(1, len(t))
                ids = [ord(t[i]) if i < len(t) else 0 for i in range(tok_len)]
                pad = max_len - tok_len
                out.append(
                    SimpleNamespace(
                        ids=ids + [0] * pad,
                        attention_mask=[1] * tok_len + [0] * pad,
                        type_ids=[0] * max_len,
                    )
                )
            return out

    class _DeterministicStubSession:
        def run(self, _outputs, feed):
            ids = feed["input_ids"]
            batch_sizes_seen.append(ids.shape[0])
            b, s = ids.shape
            hidden = np.zeros((b, s, 4), dtype=np.float32)
            # Deterministic function of token ids so padding never alters unmasked slots.
            hidden[:, :, 0] = (ids % 17).astype(np.float32) + 1.0
            hidden[:, :, 1] = (ids % 13).astype(np.float32) + 0.5
            hidden[:, :, 2] = (ids % 7).astype(np.float32) + 0.25
            hidden[:, :, 3] = 1.0
            return [hidden]

    m._tokenizer = _DynamicStubTokenizer()
    m._session = _DeterministicStubSession()
    m._session_input_names = {"input_ids", "attention_mask"}
    m._raw_ort = True
    m._initialized = True
    return m, batch_sizes_seen, max_lens_seen


def test_onnx_raw_ort_microbatches_length_sorts_and_preserves_order_and_parity():
    m, batch_sizes_seen, max_lens_seen = _build_heterogeneous_raw_manager()

    # 63 short texts + 1 long outlier placed at index 0
    texts = ["X" * 400] + [f"s{i:02d}" for i in range(63)]
    batched = m.encode(texts, batch_size=32, normalize=True)

    assert batched.shape == (64, 4)
    assert batch_sizes_seen == [32, 32]
    assert max(batch_sizes_seen) <= 32
    # First micro-batch contains only short texts -> padded to <=4, NOT 400!
    assert max_lens_seen[0] <= 4
    assert max_lens_seen[1] == 400

    # Order & cosine parity against individual per-text encoding
    single = np.vstack([m.encode([t], batch_size=32, normalize=True) for t in texts])
    cosines = np.sum(batched * single, axis=1)
    assert np.allclose(cosines, 1.0, atol=1e-6)
    assert np.allclose(batched, single, atol=1e-6)


def test_onnx_optimum_fallback_microbatches_length_sorts_and_preserves_order():
    torch = pytest.importorskip("torch")

    m = ONNXEmbeddingManager(model_name="BAAI/bge-small-en-v1.5")
    batch_sizes_seen: list[int] = []
    max_lens_seen: list[int] = []

    def _stub_tokenizer(texts, **_kwargs):
        max_len = max(max(1, len(t)) for t in texts)
        max_lens_seen.append(max_len)
        ids = torch.zeros((len(texts), max_len), dtype=torch.long)
        mask = torch.zeros((len(texts), max_len), dtype=torch.long)
        for row, t in enumerate(texts):
            tok_len = max(1, len(t))
            for col in range(tok_len):
                ids[row, col] = ord(t[col]) if col < len(t) else 1
                mask[row, col] = 1
        return {"input_ids": ids, "attention_mask": mask}

    def _stub_session(**encoded):
        ids = encoded["input_ids"]
        batch_sizes_seen.append(int(ids.shape[0]))
        b, s = ids.shape
        hidden = torch.zeros((b, s, 4), dtype=torch.float32)
        hidden[:, :, 0] = (ids % 17).float() + 1.0
        hidden[:, :, 1] = (ids % 13).float() + 0.5
        hidden[:, :, 2] = (ids % 7).float() + 0.25
        hidden[:, :, 3] = 1.0
        return SimpleNamespace(last_hidden_state=hidden)

    m._tokenizer = _stub_tokenizer
    m._session = _stub_session
    m._raw_ort = False
    m._initialized = True

    texts = ["Y" * 350] + [f"t{i:02d}" for i in range(63)]
    batched = m.encode(texts, batch_size=32, normalize=True)

    assert batched.shape == (64, 4)
    assert batch_sizes_seen == [32, 32]
    assert max(batch_sizes_seen) <= 32
    assert max_lens_seen[0] <= 4
    assert max_lens_seen[1] == 350

    single = np.vstack([m.encode([t], batch_size=32, normalize=True) for t in texts])
    assert np.allclose(batched, single, atol=1e-6)


# ===========================================================================
# Round-1 Audit Fixes: Regressions for all 6 findings
# ===========================================================================


@pytest.mark.asyncio
async def test_fetch_url_uses_dedicated_dns_executor_and_catches_asyncio_timeout(monkeypatch):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import src.url_fetcher as uf

    assert isinstance(uf._DNS_EXECUTOR, ThreadPoolExecutor)
    assert uf._DNS_EXECUTOR._max_workers == 8
    assert uf._DNS_EXECUTOR._thread_name_prefix == "url-dns"

    seen_threads: list[str] = []

    def _dns_recording_thread(*_args, **_kwargs):
        seen_threads.append(threading.current_thread().name)
        return [(socket.AF_INET, socket.SOCK_STREAM, 0, "", ("93.184.216.34", 0))]

    transport = httpx.MockTransport(
        lambda req: httpx.Response(200, headers={"content-type": "text/plain"}, content=b"ok")
    )
    with patch("src.url_fetcher.socket.getaddrinfo", side_effect=_dns_recording_thread):
        out = await fetch_url("https://example.com/doc.txt", _transport=transport, _skip_dns=False)
    assert out == "ok"
    assert seen_threads and all(name.startswith("url-dns") for name in seen_threads)

    # Explicitly raise asyncio.TimeoutError (distinct from TimeoutError on Python 3.10)
    # on both first DNS resolution and rebind DNS check.
    async def _raise_asyncio_timeout(awaitable, timeout=None):
        close = getattr(awaitable, "close", None)
        if callable(close):
            close()
        raise asyncio.TimeoutError()

    monkeypatch.setattr(uf.asyncio, "wait_for", _raise_asyncio_timeout)
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/doc.txt", _transport=transport, _skip_dns=False)
    assert exc_info.value.code == "timeout"


@pytest.mark.asyncio
async def test_fetch_url_enforces_single_total_wall_clock_deadline_on_slow_drip(monkeypatch):
    import asyncio
    import src.url_fetcher as uf

    monkeypatch.setattr(uf, "_FETCH_TOTAL_TIMEOUT_S", 0.08)

    async def _slow_drip():
        for _ in range(10):
            await asyncio.sleep(0.03)
            yield b"x"

    transport = httpx.MockTransport(
        lambda req: httpx.Response(
            200,
            headers={"content-type": "text/plain", "content-encoding": "identity"},
            content=_slow_drip(),
        )
    )
    start = time.monotonic()
    with pytest.raises(URLFetchError) as exc_info:
        await fetch_url("https://example.com/slow.txt", _transport=transport)
    elapsed = time.monotonic() - start
    assert exc_info.value.code == "timeout"
    assert elapsed < 0.25


@pytest.mark.asyncio
async def test_afm_owner_ignores_untrusted_user_id_argument(tmp_path: Path):
    from src.handlers.afm_handlers import _resolve_afm_owner

    assert _resolve_afm_owner({}, {"user_id": "victim"}) is None
    assert _resolve_afm_owner({"_registry_account": None}, {"user_id": "victim"}) is None
    assert _resolve_afm_owner({"_registry_account": "acct-a"}, {"user_id": "victim"}) == "acct-a"

    tok = registry_account.set("acct-ctx")
    try:
        assert _resolve_afm_owner({}, {"user_id": "victim"}) == "acct-ctx"
    finally:
        registry_account.reset(tok)

    pm = PersistenceManager(storage_dir=str(tmp_path))
    fm = FocusManager(AFMConfig())
    ctx_victim = {"_registry_account": "acct-victim", "focus_manager": fm, "persistence": pm}
    ctx_unauth = {"focus_manager": fm, "persistence": pm}

    await route_tool_call(
        "afm_add_message",
        {"role": "user", "content": "Victim secret medical record"},
        ctx_victim,
    )
    await route_tool_call("afm_export_history", {"session_id": "s1"}, ctx_victim)

    # Caller passing user_id="acct-victim" without server-bound _registry_account cannot read victim
    spoof_stats = await route_tool_call("afm_get_stats", {"user_id": "acct-victim"}, ctx_unauth)
    assert "Total messages: 0" in spoof_stats
    spoof_import = await route_tool_call(
        "afm_import_history", {"session_id": "s1", "user_id": "acct-victim"}, ctx_unauth
    )
    assert "AFM Import Failed" in spoof_import


@pytest.mark.asyncio
async def test_validate_file_id_and_detection_never_enumerate_foreign_tenants(
    characterization_context_factory,
):
    from src.handlers.compression_handlers_common import validate_file_id
    from src.handlers.compression_handlers_ingest import handle_read_skeleton
    from src.handlers.detection_handlers import (
        _validate_file_id as detection_validate_file_id,
        handle_check_blind_spots,
        handle_detect_hallucination,
    )

    ctx = characterization_context_factory()
    ctx["blind_spot_detector"] = MagicMock()
    ctx["halo_detector"] = MagicMock()
    await handle_ingest(
        ctx,
        {
            "text": "Alice private blueprint data for validation test. " * 3,
            "file_id": "alice_secret",
            "user_id": "alice",
        },
    )
    await handle_ingest(
        ctx,
        {
            "text": "Bob own blueprint data for validation test. " * 3,
            "file_id": "bob_own",
            "user_id": "bob",
        },
    )
    await handle_ingest(
        ctx,
        {
            "text": "Public unscoped blueprint data for validation test. " * 3,
            "file_id": "public_doc",
        },
    )

    # 1. compression_handlers_common.validate_file_id + handle_read_skeleton
    with pytest.raises(ValueError) as bob_exc:
        await handle_read_skeleton(ctx, {"file_id": "missing", "user_id": "bob"})
    bob_msg = str(bob_exc.value)
    assert "alice_secret" not in bob_msg
    assert "public_doc" not in bob_msg
    assert "scope__" not in bob_msg
    assert "bob_own" in bob_msg

    with pytest.raises(ValueError) as unscoped_exc:
        await handle_read_skeleton(ctx, {"file_id": "missing"})
    unscoped_msg = str(unscoped_exc.value)
    assert "alice_secret" not in unscoped_msg
    assert "bob_own" not in unscoped_msg
    assert "scope__" not in unscoped_msg
    assert "public_doc" in unscoped_msg

    # Forging Alice's scoped ID without Alice's scope must fail without leaking Alice's doc
    forged_alice = compose_scoped_file_id("alice_secret", user_id="alice")
    forged_other = compose_scoped_file_id("missing_forged", user_id="alice")
    with pytest.raises(ValueError) as forged_exc:
        validate_file_id(forged_alice, ctx, must_exist=True, args={})
    assert "scope__" not in str(forged_exc.value)
    assert "public_doc" in str(forged_exc.value)
    with pytest.raises(ValueError) as forged_other_exc:
        validate_file_id(forged_other, ctx, must_exist=True, args={})
    assert "alice_secret" not in str(forged_other_exc.value)
    assert "scope__" not in str(forged_other_exc.value)

    # 2. detection_handlers._validate_file_id + handlers
    with pytest.raises(ValueError) as det_bob_exc:
        await handle_check_blind_spots(
            ctx,
            {
                "ai_response": "test response",
                "file_id": "missing",
                "user_id": "bob",
                "retrieved_nodes": [],
            },
        )
    det_bob_msg = str(det_bob_exc.value)
    assert "alice_secret" not in det_bob_msg
    assert "public_doc" not in det_bob_msg
    assert "scope__" not in det_bob_msg
    assert "bob_own" in det_bob_msg

    with pytest.raises(ValueError) as det_hallu_exc:
        await handle_detect_hallucination(
            ctx,
            {"ai_response": "test response", "file_id": "missing", "user_id": "bob"},
        )
    assert "alice_secret" not in str(det_hallu_exc.value)
    assert "scope__" not in str(det_hallu_exc.value)

    with pytest.raises(ValueError) as det_forged_exc:
        detection_validate_file_id(forged_alice, ctx["compressor"], args={"user_id": "bob"})
    assert "scope__" not in str(det_forged_exc.value)
    assert "bob_own" in str(det_forged_exc.value)


@pytest.mark.asyncio
async def test_evict_stale_check_env_and_replay_insights_isolate_tenants(
    characterization_context_factory,
):
    from src.compression_replay import CompressionReplayLog
    from src.handlers.compression_handlers_extended import (
        handle_evict_stale,
        handle_get_compression_insights,
    )

    ctx = characterization_context_factory()
    ctx["blind_spot_detector"] = MagicMock()
    ctx["halo_detector"] = MagicMock()
    await handle_ingest(
        ctx,
        {
            "text": "Alice stale candidate document text content. " * 4,
            "file_id": "alice_stale",
            "user_id": "alice",
            "content_type": "code",
        },
    )
    await handle_ingest(
        ctx,
        {
            "text": "Bob stale candidate document text content. " * 4,
            "file_id": "bob_stale",
            "user_id": "bob",
            "content_type": "prose",
        },
    )
    await handle_ingest(
        ctx,
        {
            "text": "Public stale candidate document text content. " * 4,
            "file_id": "public_stale",
            "content_type": "general",
        },
    )

    alice_scoped = compose_scoped_file_id("alice_stale", user_id="alice")
    bob_scoped = compose_scoped_file_id("bob_stale", user_id="bob")
    tracker = ctx["compressor"]._access_tracker
    for doc_id in (alice_scoped, bob_scoped, "public_stale"):
        tracker._access_log[doc_id]["last_accessed"] = time.time() - 7200

    evict_alice = json.loads(
        await handle_evict_stale(ctx, {"user_id": "alice", "max_age_hours": 1.0})
    )
    assert evict_alice["stale_documents"] == ["alice_stale"]
    assert evict_alice["evictable"] == ["alice_stale"]

    evict_unscoped = json.loads(await handle_evict_stale(ctx, {"max_age_hours": 1.0}))
    assert evict_unscoped["stale_documents"] == ["public_stale"]
    assert evict_unscoped["evictable"] == ["public_stale"]

    # handle_get_compression_insights scoped by user_id
    alice_insights = json.loads(await handle_get_compression_insights(ctx, {"user_id": "alice"}))
    assert list(alice_insights["insights"].keys()) == ["code"]

    bob_insights = json.loads(await handle_get_compression_insights(ctx, {"user_id": "bob"}))
    assert list(bob_insights["insights"].keys()) == ["prose"]

    unscoped_insights = json.loads(await handle_get_compression_insights(ctx, {}))
    assert list(unscoped_insights["insights"].keys()) == ["general"]

    # CompressionReplayLog isolated by _registry_account even with same doc_id/content_type
    replay = CompressionReplayLog()
    ctx_a = {
        "_registry_account": "acct-a",
        "compressor": SimpleNamespace(_compression_replay=replay),
    }
    ctx_b = {
        "_registry_account": "acct-b",
        "compressor": SimpleNamespace(_compression_replay=replay),
    }
    tok = registry_account.set("acct-a")
    try:
        replay.record("shared_doc", "code", 1234, 120, 10.0, 0.95)
    finally:
        registry_account.reset(tok)

    b_insights = json.loads(await handle_get_compression_insights(ctx_b, {}))
    assert b_insights["insights"] == {}
    a_insights = json.loads(await handle_get_compression_insights(ctx_a, {}))
    assert a_insights["insights"]["code"]["count"] == 1
    assert a_insights["insights"]["code"]["avg_input_tokens"] == 1234

    # handle_check_environment omits global embedding cache totals when scoped
    fake_cache = MagicMock()
    fake_cache.get_stats.return_value = {
        "entries": 42,
        "max_entries": 1000,
        "hits": 99,
        "misses": 11,
        "evictions": 3,
        "hit_rate": 0.9,
        "memory_mb": 12.5,
        "utilization": 0.042,
    }
    env_compressor = SimpleNamespace(
        graphs={},
        chunks={},
        _text_compressor=SimpleNamespace(model=object(), embedding_cache=fake_cache),
        _code_compressor=None,
    )
    sync_mgr = MagicMock()
    sync_mgr.export_metadata.return_value = {}

    scoped_user_env = json.loads(
        await handle_check_environment(
            {"compressor": env_compressor, "sync_manager": sync_mgr},
            {"user_id": "alice"},
        )
    )
    assert "cache_stats" not in scoped_user_env
    assert "cache_hit_ratio" not in scoped_user_env

    scoped_acct_env = json.loads(
        await handle_check_environment(
            {"_registry_account": "acct-a", "compressor": env_compressor, "sync_manager": sync_mgr},
            {},
        )
    )
    assert "cache_stats" not in scoped_acct_env
    assert "cache_hit_ratio" not in scoped_acct_env

    unscoped_env = json.loads(
        await handle_check_environment(
            {"compressor": env_compressor, "sync_manager": sync_mgr},
            {},
        )
    )
    assert unscoped_env["cache_stats"]["hits"] == 99
    assert unscoped_env["cache_hit_ratio"] == 0.9


def test_persistence_afm_history_handles_storage_dir_oserror(tmp_path: Path, monkeypatch):
    pm = PersistenceManager(storage_dir=str(tmp_path))
    msg = [Message(role="user", content="hello", turn_index=0)]

    def _raise_oserror():
        raise PermissionError("read-only filesystem")

    monkeypatch.setattr(pm, "_afm_storage_dir", _raise_oserror)

    assert pm.save_afm_history("sess_1", msg, 1) is False
    assert pm.load_afm_history("sess_1") is None
    assert pm.delete_afm_history("sess_1") is False


def test_onnx_encode_batched_empty_input_derives_embedding_dim():
    # 1. Explicit embedding_dim attribute
    m1 = ONNXEmbeddingManager()
    m1._initialized = True
    m1._raw_ort = True
    m1.embedding_dim = 768
    assert m1.encode([]).shape == (0, 768)

    # 2. Initialized model config.hidden_size (Optimum path)
    m2 = ONNXEmbeddingManager()
    m2._initialized = True
    m2._raw_ort = False
    m2._session = SimpleNamespace(config=SimpleNamespace(hidden_size=1024))
    assert m2.encode([]).shape == (0, 1024)

    # 3. Raw ORT session get_outputs() shape
    m3 = ONNXEmbeddingManager()
    m3._initialized = True
    m3._raw_ort = True
    m3._session = SimpleNamespace(
        get_outputs=lambda: [SimpleNamespace(shape=["batch", "seq", 512])]
    )
    assert m3.encode([]).shape == (0, 512)

    # 4. Fallback to 384 when no dimension metadata exists
    m4 = ONNXEmbeddingManager()
    m4._initialized = True
    m4._raw_ort = True
    assert m4.encode([]).shape == (0, 384)
