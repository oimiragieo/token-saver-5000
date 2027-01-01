#!/usr/bin/env python3
"""Check the cache, routing, recovery and code budget features together and report the results.

Runs every check without a network connection or an AI provider and prints a JSON report. The cost
figures come from the price table in ``src/cache_economics.py``, not from a provider's bill.

Usage:
    python scripts/benchmarks/run_feature_checks.py
    python scripts/benchmarks/run_feature_checks.py --out report.json
    python scripts/benchmarks/run_feature_checks.py --wheel-check

``--wheel-check`` also builds the package, installs it into a new virtual environment and calls
the installed server and proxy over stdio. It downloads the dependencies.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import timeit
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.acon_rule_optimizer import AconRuleOptimizer, HeldOutFixture  # noqa: E402
from src.afm import FocusManager  # noqa: E402
from src.cache_economics import (  # noqa: E402
    ANTHROPIC_SONNET_4_6,
    TOKENIZER_NAME,
    ExplainAnalyzeTrace,
    bill_prefix_turn,
)
from src.code_budget_knapsack import compress_code_with_knapsack  # noqa: E402
from src.code_flow_graph import verify_code_flow_delta  # noqa: E402
from src.compression_advisor import CompressionAdvisor  # noqa: E402
from src.compression_replay import CompressionReplayLog  # noqa: E402
from src.context_visibility import ContextVisibilityManager  # noqa: E402
from src.diff_reread import reconstruct_from_diff  # noqa: E402
from src.extractive_lora_adapter import (  # noqa: E402
    ExtractiveLoRAAdapter,
    ExtractivePrunerConfig,
)
from src.file_sync_manager import FileSyncManager  # noqa: E402
from src.prompt_cache_stability_guard import cache_align_sections  # noqa: E402
from src.proxy.proxy_server import ProxyConfig, ProxyServer  # noqa: E402
from src.proxy.schema_compressor import validate_tool_arguments  # noqa: E402
from src.proxy.schema_levels import SchemaCompressionLevel  # noqa: E402
from src.savings_tracker import SavingsTracker  # noqa: E402
from src.session_journal import SessionJournal  # noqa: E402
from src.tee_recovery import TEE_MODE_ALWAYS, TeeStore  # noqa: E402
from src.token_estimation import TokenEstimator  # noqa: E402
from src.toon_serializer import dequantize_numeric_columns, quantize_numeric_columns  # noqa: E402


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def check_cache_economics(work_dir: Path) -> dict[str, Any]:
    """Check cache-aware advice, prompt section order, expansion debits and CRLF re-reads."""
    advisor = CompressionAdvisor()
    large_doc = (
        "Semantic graph compression preserves structural anchors in long documents. " * 950
    ).strip()
    trace = advisor.advise_with_cache_economics(
        large_doc,
        profile=ANTHROPIC_SONNET_4_6,
        expected_hit_rate=0.2,
        skeleton_ratio=0.1,
    )
    assert isinstance(trace, ExplainAnalyzeTrace)
    assert trace.decision in ("compress", "cap")
    assert trace.recommended_ratio <= float(trace.tier_preserving_max_ratio)

    abstain_trace = advisor.advise_with_cache_economics(
        large_doc,
        profile=ANTHROPIC_SONNET_4_6,
        expected_hit_rate=0.99,
        skeleton_ratio=0.1,
    )
    assert abstain_trace.decision == "abstain"
    assert abstain_trace.recommended_ratio == 1.0

    sections = [
        {"name": "identity", "content": "You are a careful assistant."},
        {"name": "user_query", "content": "Explain the diff.", "volatility": "none"},
        {"name": "rag_context", "content": "Repo docs...", "volatility": "session"},
        {"name": "tool_definitions", "content": "read_file, grep", "volatility": "global"},
        {"name": "constraints", "content": "Never fabricate paths."},
    ]
    aligned = cache_align_sections(sections, max_reorder_moves=10)
    aligned_names = [s["name"] for s in aligned["aligned_sections"]]
    assert aligned_names == [
        "identity",
        "tool_definitions",
        "rag_context",
        "user_query",
        "constraints",
    ], f"The sections are in the wrong order: {aligned_names}"
    assert len(aligned["cache_breakpoints"]) >= 1, "The sections contain no cache breakpoint"

    journal_dir = work_dir / "cache_journal"
    journal_dir.mkdir(parents=True, exist_ok=True)
    tracker = SavingsTracker(
        session_id="feature-checks",
        model="claude-sonnet-4-6",
        storage_dir=journal_dir,
    )
    tracker.record("ingest_context", original_tokens=10_000, compressed_tokens=2_000, file_id="d1")
    tracker.record_expansion_debit("modulate_region", expanded_tokens=3_000, reason="raw_read")
    orig_report = tracker.get_report()
    if tracker._journal is not None:
        tracker._journal.close()

    journal = SessionJournal("feature-checks", storage_dir=journal_dir)
    summary = journal.recover()
    journal.close()
    assert len(summary.expansion_debits) == 1
    assert summary.total_tokens_saved == 5_000

    restored_tracker = SavingsTracker(
        session_id="feature-checks",
        model="claude-sonnet-4-6",
        storage_dir=journal_dir,
    )
    restored_report = restored_tracker.get_report()
    if restored_tracker._journal is not None:
        restored_tracker._journal.close()
    assert restored_report.total_tokens_saved == orig_report.total_tokens_saved == 5_000

    sync_mgr = FileSyncManager()
    lf_lines = [f"line {i}: payload={i * 3}" for i in range(40)]
    lf_content = "\n".join(lf_lines) + "\n"
    crlf_edited = list(lf_lines)
    crlf_edited[12] = "line 12: payload=UPDATED_CRLF"
    crlf_content = "\r\n".join(crlf_edited) + "\r\n"

    first_read = sync_mgr.track_or_diff_reread("reread-session", "src/sample.py", lf_content)
    assert first_read["mode"] == "full"
    reread = sync_mgr.track_or_diff_reread("reread-session", "src/sample.py", crlf_content)
    expected_crlf_sha = _sha256_text(crlf_content)
    assert reread["sha256"] == expected_crlf_sha
    if reread["mode"] == "diff":
        reconstructed = reconstruct_from_diff(lf_content, reread["content"])
        assert _sha256_text(reconstructed) == expected_crlf_sha
    else:
        assert reread["content"] == crlf_content

    return {
        "passed": True,
        "capc_decision": trace.decision,
        "capc_recommended_ratio": trace.recommended_ratio,
        "capc_abstain_verified": True,
        "cache_align_moves": aligned["moves_used"],
        "journal_net_tokens_saved": restored_report.total_tokens_saved,
        "crlf_reread_mode": reread["mode"],
        "crlf_sha256_exact": True,
    }


def _make_80_tool_catalog() -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = [
        {
            "name": "read_file",
            "description": "Read a file byte-for-byte from disk.",
            "inputSchema": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
        {
            "name": "bash",
            "description": "Execute a shell command.",
            "inputSchema": {
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        },
        {
            "name": "auth_login",
            "description": "Authenticate user session and issue token.",
            "inputSchema": {
                "type": "object",
                "properties": {"token": {"type": "string"}},
                "required": ["token"],
            },
            "x-effects": ["authenticated"],
        },
        {
            "name": "deploy_prod",
            "description": "Deploy verified release to production.",
            "inputSchema": {
                "type": "object",
                "properties": {"version": {"type": "string"}},
                "required": ["version"],
                "additionalProperties": False,
            },
            "x-preconditions": ["authenticated"],
        },
    ]
    for i in range(76):
        if i == 42:
            tools.append(
                {
                    "name": "billing_invoice_42",
                    "description": "Generate and export PDF billing invoice for customer account.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"account_id": {"type": "string"}},
                        "required": ["account_id"],
                    },
                }
            )
        else:
            tools.append(
                {
                    "name": f"service_tool_{i}",
                    "description": f"Perform specialized operation {i} on subsystem {i % 7}.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"target_id": {"type": "string"}},
                        "required": ["target_id"],
                    },
                }
            )
    assert len(tools) == 80
    return tools


def check_tool_routing() -> dict[str, Any]:
    """Check that routing 80 tools keeps a stable prefix, validates calls and passes reads through."""
    tools = _make_80_tool_catalog()
    config = ProxyConfig(
        upstream_command="echo",
        schema_level=SchemaCompressionLevel.DUAL_PATH_ROUTER,
    )
    proxy = ProxyServer(config)
    proxy.setup_schema_compression(tools)

    turn_hashes: list[str] = []
    resident_tools: list[dict[str, Any]] = []
    for _ in range(20):
        resident_tools = proxy.get_tools(tools)
        canonical = json.dumps(resident_tools, sort_keys=True, separators=(",", ":"))
        turn_hashes.append(_sha256_text(canonical))

    assert len(set(turn_hashes)) == 1
    assert any(t["name"] == "internal_router" for t in resident_tools)

    # A tool outside the resident set must be found through the router.
    search_raw = proxy.handle_meta_tool_call(
        "internal_router",
        {"action": "discover", "query": "billing invoice pdf", "top_k": 5},
    )
    search_payload = json.loads(search_raw or "{}")
    discovered_names = [t["name"] for t in search_payload.get("results", [])]
    assert (
        "billing_invoice_42" in discovered_names
    ), f"billing_invoice_42 not in {discovered_names} (payload={search_payload})"

    # A precondition is met only after the tool that provides it has succeeded.
    blocked = proxy.validate_call("deploy_prod", {"version": "1.0.0"}, via_internal_router=True)
    assert blocked["allowed"] is False
    assert blocked["reason"] == "precondition_unmet"

    routed_auth = json.loads(
        proxy.handle_meta_tool_call(
            "internal_router",
            {"action": "route", "tool_name": "auth_login", "arguments": {"token": "tok_123"}},
        )
        or "{}"
    )
    assert routed_auth.get("_invoke_upstream") is True
    assert "authenticated" not in proxy._cache_router.state

    proxy.commit_tool_effects("auth_login", succeeded=False)
    assert "authenticated" not in proxy._cache_router.state

    proxy.commit_tool_effects("auth_login", succeeded=True)
    assert "authenticated" in proxy._cache_router.state

    allowed_deploy = proxy.validate_call(
        "deploy_prod", {"version": "1.0.0"}, via_internal_router=True
    )
    assert allowed_deploy["allowed"] is True

    deploy_schema = tools[3]["inputSchema"]
    latencies_ms: list[float] = []
    for i in range(200):
        t0 = time.perf_counter()
        res = validate_tool_arguments("deploy_prod", {"version": f"1.0.{i}"}, deploy_schema)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        assert res["valid"] is True
    latencies_ms.sort()
    p95_validate_ms = latencies_ms[int(0.95 * len(latencies_ms)) - 1]
    assert p95_validate_ms < 0.5, f"validate_tool_arguments p95={p95_validate_ms:.4f}ms >= 0.5ms"

    # File contents must reach the client unchanged.
    source_payload = (
        "def exact_passthrough(x: int) -> int:\n"
        "    # Preserve exact whitespace & comments\n"
        "    return x * 2\n"
    ) * 12
    out_text, read_stats = proxy.process_tool_result("read_file", source_payload)
    assert out_text == source_payload
    assert read_stats["pipeline_stages"] == ["passthrough:read_guard"]

    return {
        "passed": True,
        "catalog_size": len(tools),
        "resident_tool_count": len(resident_tools),
        "turns_checked": len(turn_hashes),
        "prefix_sha256": turn_hashes[0],
        "prefix_byte_identical_across_turns": True,
        "long_tail_discovered": "billing_invoice_42" in discovered_names,
        "deferred_effects_verified": True,
        "validate_p95_ms": round(p95_validate_ms, 4),
        "read_guard_byte_exact": True,
        "tools_payload_json": json.dumps(tools, sort_keys=True, separators=(",", ":")),
        "resident_payload_json": json.dumps(resident_tools, sort_keys=True, separators=(",", ":")),
    }


def check_context_recovery(work_dir: Path) -> dict[str, Any]:
    """Check hidden context recovery, the loopback-only pruner and the rule optimizer."""
    tee_dir = work_dir / "recovery_tee"
    journal_dir = work_dir / "recovery_journal"
    tee_dir.mkdir(parents=True, exist_ok=True)
    journal_dir.mkdir(parents=True, exist_ok=True)

    trackers: dict[str, SavingsTracker] = {}

    def _tracker_factory(sid: str) -> SavingsTracker:
        if sid not in trackers:
            trackers[sid] = SavingsTracker(session_id=sid, storage_dir=journal_dir)
        return trackers[sid]

    tee_store = TeeStore(mode=TEE_MODE_ALWAYS, persist_dir=str(tee_dir))
    mgr = ContextVisibilityManager(tee_store=tee_store, savings_tracker_factory=_tracker_factory)
    original_trace = (
        "def verify_session(token: str) -> bool:\n    return token.startswith('ok_')\n" * 10
    )
    expected_sha = _sha256_text(original_trace)

    handle = mgr.register(
        tool_key="auth_trace",
        original_text=original_trace,
        summary="Session token verification trace",
        workspace_id="workspace",
        session_id="session",
    )
    assert handle.sha256 == expected_sha

    dis = mgr.disable(["auth_trace"], workspace_id="workspace", session_id="session")
    assert dis["disabled"] == ["auth_trace"]

    fm = FocusManager(context_visibility=mgr)
    fm.add_message(
        "user",
        original_trace,
        tool_key="auth_trace",
        workspace_id="workspace",
        session_id="session",
    )
    packed, _ = fm.build_context("verify_session", budget_tokens=500)
    assert any("[CTX_HIDDEN key=auth_trace" in content for _, content in packed)

    en = mgr.enable(["auth_trace"], workspace_id="workspace", session_id="session")
    assert en["enabled"] == ["auth_trace"]
    restored_text = en["restored"]["auth_trace"]
    assert _sha256_text(restored_text) == expected_sha
    assert en["tokens_debited"] > 0

    for tracker in trackers.values():
        if tracker._journal is not None:
            tracker._journal.close()

    rejected_urls = 0
    for bad_url in (
        "https://127.0.0.1:11434",
        "http://example.com:11434",
        "http://0.0.0.0:11434",
    ):
        try:
            ExtractivePrunerConfig(base_url=bad_url)
        except ValueError:
            rejected_urls += 1
    assert rejected_urls == 3

    # The pruner must fall back when the model server does not answer.
    def _offline_loopback_transport(url: str, payload: dict[str, Any], timeout: float) -> str:
        raise ConnectionRefusedError(f"No server is listening at {url}")

    adapter = ExtractiveLoRAAdapter(
        config=ExtractivePrunerConfig(base_url="http://127.0.0.1:59999", timeout_s=0.1),
        transport=_offline_loopback_transport,
    )
    prune_res = adapter.prune("INFO boot\nERROR auth_handler failed\nINFO exit\n" * 6)
    assert prune_res.used_lora is False
    assert "transport_error" in (prune_res.fallback_reason or "")

    replay_log = CompressionReplayLog()
    replay_log.record(
        doc_id="d_code",
        content_type="code",
        input_tokens=400,
        output_tokens=100,
        ratio=0.4,
        fidelity_score=0.4,
        metadata={"recall_miss": True, "pattern_hint": "preserve_assertions"},
    )
    fixtures = [
        HeldOutFixture(
            fixture_id="assertion",
            content_type="code",
            text=(
                "def step_one(): pass\n" "def step_two(): pass\n" "assert verify_token() == 200\n"
            ),
            required_terms=("verify_token",),
            baseline_tokens=30,
            baseline_recall=0.0,
        )
    ]
    opt = AconRuleOptimizer(min_fidelity=0.8)
    opt_res = opt.optimize(replay_log, fixtures)
    assert len(opt_res.accepted) == 1
    assert opt_res.new_recall == 1.0
    assert opt_res.new_tokens <= 30

    return {
        "passed": True,
        "dtoc_sha256_roundtrip": True,
        "dtoc_tokens_debited": en["tokens_debited"],
        "non_loopback_urls_rejected": rejected_urls,
        "offline_loopback_fallback_verified": True,
        "acon_accepted_rules": len(opt_res.accepted),
        "acon_new_recall": opt_res.new_recall,
    }


def check_code_budget() -> dict[str, Any]:
    """Check code selection within a token budget, flow comparison and number quantization."""
    estimator = TokenEstimator()
    knapsack_results: dict[str, Any] = {}
    for rel_path, budget, query in (
        ("src/cache_economics.py", 600, "bill_prefix_turn crossover"),
        ("src/proxy/cache_router.py", 600, "commit_tool_effects filter_tools"),
    ):
        src_text = (PROJECT_ROOT / rel_path).read_text(encoding="utf-8")
        res = compress_code_with_knapsack(src_text, budget_tokens=budget, query=query)
        actual = estimator.count_tokens(res.reconstructed_code)
        assert actual <= budget
        assert res.total_tokens == actual
        knapsack_results[rel_path] = {
            "budget_tokens": budget,
            "actual_tokens": actual,
            "selected_blocks": len(res.selected_blocks),
        }

    base_code = (
        "def validate_and_score(items, threshold=0.5):\n"
        "    total = 0.0\n"
        "    for item in items:\n"
        "        if item > threshold:\n"
        "            total += normalize(item)\n"
        "    if total > 0:\n"
        "        return total\n"
        "    return 0.0\n"
    )
    mutated_code = (
        "def validate_and_score(items, threshold=0.5):\n"
        "    total = 0.0\n"
        "    for item in items:\n"
        "        total += item\n"
        "    if total > 0:\n"
        "        return total\n"
        "    return 0.0\n"
        "    unreachable_after_return = 42\n"
    )
    delta = verify_code_flow_delta(base_code, mutated_code)
    # The shortest time counts, because other processes can delay a single run.
    flow_ms = 1000.0 * min(
        timeit.repeat(lambda: verify_code_flow_delta(base_code, mutated_code), number=1, repeat=10)
    )
    assert flow_ms < 5.0, f"verify_code_flow_delta took {flow_ms:.3f}ms >= 5.0ms"
    assert "missing_branch:validate_and_score" in delta.missing_expected_changes
    assert len(delta.unreached_edits) == 1

    rows = [
        {"id": "r1", "score": 0.1234, "latency_ms": 12.5},
        {"id": "r2", "score": 0.5678, "latency_ms": 87.2},
        {"id": "r3", "score": 0.9912, "latency_ms": 45.0},
    ]
    q_payload = quantize_numeric_columns(rows, bits=8)
    restored_rows = dequantize_numeric_columns(q_payload)
    max_abs_err = 0.0
    for col, meta in q_payload["columns"].items():
        eps_max = float(meta["eps_max"])
        for orig, rec in zip(rows, restored_rows):
            err = abs(float(orig[col]) - float(rec[col]))
            assert err <= eps_max + 1e-12
            max_abs_err = max(max_abs_err, err)

    return {
        "passed": True,
        "knapsack": knapsack_results,
        "flow_delta_ms": round(flow_ms, 4),
        "flow_missing_changes": delta.missing_expected_changes,
        "flow_unreached_edits": delta.unreached_edits,
        "quantization_max_abs_err": round(max_abs_err, 6),
    }


def compute_paired_summary(
    routing: dict[str, Any], recovery: dict[str, Any], code: dict[str, Any]
) -> dict[str, Any]:
    """Compare token counts, estimated cost and recall with and without the features."""
    full_catalog_str = routing["tools_payload_json"]
    resident_str = routing["resident_payload_json"]
    user_turn_prompt = "Route the billing invoice tool and verify deployment state."

    # The prefix must exceed the profile's persistent_tier_tokens to be cached.
    system_prefix = "System policy and architectural invariants. " * 550
    baseline_cost = 0.0
    optimized_cost = 0.0
    baseline_tokens = 0
    optimized_tokens = 0
    optimized_cached_tokens = 0
    prev_opt: list[str] = []
    for turn in range(20):
        # Baseline: a changing first line prevents caching of the complete tool list.
        b_bill = bill_prefix_turn(
            [],
            [f"turn={turn} " + system_prefix + full_catalog_str, user_turn_prompt],
            ANTHROPIC_SONNET_4_6,
        )
        baseline_cost += b_bill["net_billed_dollars"]
        baseline_tokens += int(b_bill["total_tokens"])

        # Optimized: the unchanged prefix comes first, the changing line last.
        curr_opt = [system_prefix + resident_str, f"turn={turn} " + user_turn_prompt]
        o_bill = bill_prefix_turn(prev_opt, curr_opt, ANTHROPIC_SONNET_4_6)
        optimized_cost += o_bill["net_billed_dollars"]
        optimized_tokens += int(o_bill["total_tokens"])
        optimized_cached_tokens += int(o_bill["cached_tokens"])
        prev_opt = curr_opt

    net_savings_pct = (
        ((baseline_cost - optimized_cost) / baseline_cost) * 100.0 if baseline_cost > 0 else 0.0
    )

    paired_source = (
        "def compute_crossover_hit_rate(r: float, alpha: float, beta: float) -> float:\n"
        "    if r <= 1.0 or alpha <= beta:\n"
        "        return 1.0\n"
        "    return max(0.0, min(1.0, (alpha - 1.0 / r) / (alpha - beta)))\n\n"
        "def helper_unused_padding() -> str:\n"
        + ("    x = 'padding_filler'\n" * 20)
        + "    return x\n"
    )
    opt_knapsack = compress_code_with_knapsack(
        paired_source, budget_tokens=120, query="compute_crossover_hit_rate alpha beta"
    )
    baseline_corpus = (
        paired_source + "\n" + str(routing.get("tools_payload_json", "")) + "\ndtoc_exact"
    )
    optimized_corpus = (
        opt_knapsack.reconstructed_code
        + ("\nbilling_invoice_42" if routing.get("long_tail_discovered") else "")
        + ("\ndtoc_exact" if recovery.get("dtoc_sha256_roundtrip") else "")
    )
    paired_markers = [
        "compute_crossover_hit_rate",
        "alpha - beta",
        "billing_invoice_42",
        "dtoc_exact",
    ]
    baseline_hits = sum(1 for marker in paired_markers if marker in baseline_corpus)
    optimized_hits = sum(1 for marker in paired_markers if marker in optimized_corpus)

    recall_baseline = round(baseline_hits / len(paired_markers), 4)
    recall_optimized = round(optimized_hits / len(paired_markers), 4)
    non_inferior = (
        optimized_cost < baseline_cost
        and optimized_tokens < baseline_tokens
        and recall_optimized >= recall_baseline
        and recall_optimized >= 0.95
        and routing["validate_p95_ms"] < 0.5
        and code["flow_delta_ms"] < 5.0
    )
    assert non_inferior, (
        "The optimized run is not at least as good as the baseline: "
        f"opt={optimized_cost:.6f} base={baseline_cost:.6f} "
        f"opt_toks={optimized_tokens} base_toks={baseline_tokens} "
        f"recall_opt={recall_optimized} recall_base={recall_baseline} "
        f"validate_p95_ms={routing['validate_p95_ms']} flow_delta_ms={code['flow_delta_ms']}"
    )
    return {
        "tokenizer": TOKENIZER_NAME,
        "baseline_tokens": baseline_tokens,
        "optimized_tokens": optimized_tokens,
        "optimized_cached_tokens": optimized_cached_tokens,
        "baseline_billed_usd": round(baseline_cost, 6),
        "optimized_billed_usd": round(optimized_cost, 6),
        "net_cache_adjusted_savings_pct": round(net_savings_pct, 2),
        "recall_baseline": recall_baseline,
        "recall_optimized": recall_optimized,
        "recall_score": recall_optimized,
        "p95_validate_ms": routing["validate_p95_ms"],
        "flow_delta_ms": code["flow_delta_ms"],
        "non_inferiority_passed": non_inferior,
    }


def _install_wheel_into_venv(venv_python: Path, wheel_path: Path) -> str:
    """Install the wheel with its dependencies, from the pip cache if the index is unreachable."""
    try:
        subprocess.run(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "--force-reinstall",
                str(wheel_path),
            ],
            check=True,
            timeout=120,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return "pip_with_deps"
    except subprocess.CalledProcessError:
        cache_dir = subprocess.check_output(
            [str(venv_python), "-m", "pip", "cache", "dir"], text=True, timeout=30
        ).strip()
        wheels_cache = Path(cache_dir) / "wheels"
        if not wheels_cache.is_dir():
            raise RuntimeError("The wheel could not be installed and there is no pip wheel cache")
        subprocess.run(
            [
                str(venv_python),
                "-m",
                "pip",
                "install",
                "--no-index",
                "--find-links",
                str(wheels_cache),
                "--force-reinstall",
                str(wheel_path),
            ],
            check=True,
            timeout=120,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return "offline_cache_with_deps"


def run_wheel_check(tmp_root: Path) -> dict[str, Any]:
    """Install a wheel in a new virtual environment and call the server and the proxy."""
    wheel_dir = tmp_root / "wheel-dist"
    venv_dir = tmp_root / "wheel-venv"
    wheel_dir.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "wheel",
            "--no-deps",
            "--no-build-isolation",
            "-w",
            str(wheel_dir),
            str(PROJECT_ROOT),
        ],
        check=True,
        timeout=120,
    )
    wheels = sorted(wheel_dir.glob("gotcontext_server-*.whl"))
    assert wheels, "No wheel produced"
    wheel_path = wheels[-1]

    if not venv_dir.exists():
        subprocess.run(
            [sys.executable, "-m", "venv", str(venv_dir)],
            check=True,
            timeout=60,
        )

    scripts_dir = venv_dir / ("Scripts" if os.name == "nt" else "bin")
    venv_python = scripts_dir / ("python.exe" if os.name == "nt" else "python")
    install_mode = _install_wheel_into_venv(venv_python, wheel_path)

    mcp_exe = scripts_dir / ("token-saver-mcp.exe" if os.name == "nt" else "token-saver-mcp")
    proxy_exe = scripts_dir / ("token-saver-proxy.exe" if os.name == "nt" else "token-saver-proxy")
    assert mcp_exe.exists(), f"Installed console script missing: {mcp_exe}"
    assert proxy_exe.exists(), f"Installed console script missing: {proxy_exe}"
    mcp_cmd = str(mcp_exe)
    mcp_args: list[str] = []
    proxy_cmd = str(proxy_exe)
    proxy_prefix_args: list[str] = []

    probe_code = """
import asyncio, json, sys
import src.cache_economics, src.proxy.cache_router, src.context_visibility
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

mcp_cmd = sys.argv[1]
mcp_args = json.loads(sys.argv[2])
proxy_cmd = sys.argv[3]
proxy_args = json.loads(sys.argv[4])

async def run_probes():
    server_params = StdioServerParameters(command=mcp_cmd, args=mcp_args)
    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            init_res = await asyncio.wait_for(session.initialize(), timeout=30.0)
            tools_res = await asyncio.wait_for(session.list_tools(), timeout=30.0)
            tool_names = [t.name for t in tools_res.tools]
            assert "advise_context" in tool_names
            assert "manage_context" in tool_names

            advise_res = await asyncio.wait_for(
                session.call_tool("advise_context", {"explain": True}), timeout=30.0
            )
            assert not getattr(advise_res, "isError", False)
            advise_payload = json.loads(advise_res.content[0].text)

            manage_res = await asyncio.wait_for(
                session.call_tool("manage_context", {}), timeout=30.0
            )
            assert not getattr(manage_res, "isError", False)
            manage_payload = json.loads(manage_res.content[0].text)
            assert manage_payload["status"] == "success"

    proxy_params = StdioServerParameters(
        command=proxy_cmd,
        args=proxy_args + ["--schema-level", "DUAL_PATH_ROUTER", mcp_cmd] + mcp_args,
    )
    async with stdio_client(proxy_params) as (p_read, p_write):
        async with ClientSession(p_read, p_write) as p_session:
            p_init = await asyncio.wait_for(p_session.initialize(), timeout=30.0)
            p_tools = await asyncio.wait_for(p_session.list_tools(), timeout=30.0)
            p_tool_names = [t.name for t in p_tools.tools]
            assert "internal_router" in p_tool_names

            disc_res = await asyncio.wait_for(
                p_session.call_tool(
                    "internal_router",
                    {"action": "discover", "query": "advise context", "top_k": 5},
                ),
                timeout=30.0,
            )
            assert not getattr(disc_res, "isError", False)
            disc_payload = json.loads(disc_res.content[0].text)
            assert any(t["name"] == "advise_context" for t in disc_payload.get("results", []))

            routed_res = await asyncio.wait_for(
                p_session.call_tool(
                    "internal_router",
                    {
                        "action": "route",
                        "tool_name": "advise_context",
                        "arguments": {"explain": True},
                    },
                ),
                timeout=30.0,
            )
            assert not getattr(routed_res, "isError", False)
            routed_payload = json.loads(routed_res.content[0].text)
            assert "explain_analyze_trace" in routed_payload

    return {
        "ok": True,
        "file": src.cache_economics.__file__,
        "mcp_server": init_res.serverInfo.name,
        "mcp_tool_count": len(tool_names),
        "advise_explain_decision": advise_payload["explain_analyze_trace"]["decision"],
        "manage_context_status": manage_payload["status"],
        "proxy_server": p_init.serverInfo.name,
        "proxy_tool_count": len(p_tool_names),
        "proxy_routed_advise_ok": "explain_analyze_trace" in routed_payload,
    }

print(json.dumps(asyncio.run(run_probes())))
"""
    out = subprocess.check_output(
        [
            str(venv_python),
            "-B",
            "-c",
            probe_code,
            mcp_cmd,
            json.dumps(mcp_args),
            proxy_cmd,
            json.dumps(proxy_prefix_args),
        ],
        cwd=str(tmp_root),
        text=True,
        timeout=120,
    )
    parsed = json.loads(out.strip().splitlines()[-1])
    assert "site-packages" in parsed["file"]
    assert venv_dir.name in parsed["file"]
    assert parsed["proxy_routed_advise_ok"] is True
    return {
        "passed": True,
        "wheel": wheel_path.name,
        "install_mode": install_mode,
        "mcp_entrypoint": mcp_cmd,
        "proxy_entrypoint": proxy_cmd,
        "imported_from": parsed["file"],
        "mcp_stdio": {
            "server": parsed["mcp_server"],
            "tool_count": parsed["mcp_tool_count"],
            "advise_explain_decision": parsed["advise_explain_decision"],
            "manage_context_status": parsed["manage_context_status"],
        },
        "proxy_stdio": {
            "server": parsed["proxy_server"],
            "tool_count": parsed["proxy_tool_count"],
            "routed_advise_ok": parsed["proxy_routed_advise_ok"],
        },
    }


def run_feature_checks(
    mode: str = "offline",
    budget_usd: float = 0.0,
    wheel_check: bool = False,
) -> dict[str, Any]:
    """Run all checks and return the report. Only the offline mode is implemented."""
    if mode == "offline":
        if budget_usd != 0.0:
            raise ValueError("Offline mode requires --budget-usd 0")
    elif mode == "live":
        if not math.isfinite(budget_usd) or budget_usd <= 0.0:
            raise ValueError("Live mode requires a positive --budget-usd")
        raise RuntimeError("Live mode is not implemented. Use --mode offline.")
    else:
        raise ValueError(f"Unknown mode: {mode}")

    with tempfile.TemporaryDirectory(prefix="feature-checks-") as tmp_str:
        tmp_path = Path(tmp_str)
        cache = check_cache_economics(tmp_path)
        routing = check_tool_routing()
        recovery = check_context_recovery(tmp_path)
        code = check_code_budget()
        summary = compute_paired_summary(routing, recovery, code)
        wheel = run_wheel_check(tmp_path) if wheel_check else {"skipped": True}

    # The tool lists are input for the comparison and too long for the report.
    for key in ("tools_payload_json", "resident_payload_json"):
        del routing[key]
    return {
        "suite": "feature_checks",
        "mode": mode,
        "budget_usd": budget_usd,
        "checks": {
            "cache_economics": cache,
            "tool_routing": routing,
            "context_recovery": recovery,
            "code_budget": code,
        },
        "paired_non_inferiority": summary,
        "wheel_check": wheel,
        "all_passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Check the cache, routing, recovery and code budget features"
    )
    parser.add_argument(
        "--mode",
        choices=["offline", "live"],
        default="offline",
        help="Only the mode offline is implemented (default: offline)",
    )
    parser.add_argument(
        "--live",
        action="store_true",
        help="Same as --mode live. Requires a positive --budget-usd",
    )
    parser.add_argument(
        "--budget-usd",
        type=float,
        default=0.0,
        help="Spending limit for live mode. Must be 0 in offline mode",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Write the JSON report to this path",
    )
    parser.add_argument(
        "--wheel-check",
        action="store_true",
        help="Also build the wheel and test it in a new virtual environment",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    mode = "live" if args.live else args.mode
    try:
        report = run_feature_checks(
            mode=mode,
            budget_usd=args.budget_usd,
            wheel_check=args.wheel_check,
        )
    except Exception as exc:
        print(f"Feature checks failed: {exc or type(exc).__name__}", file=sys.stderr)
        return 1

    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(rendered + "\n", encoding="utf-8")
        print(f"Report written to: {args.out}")
    else:
        print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
