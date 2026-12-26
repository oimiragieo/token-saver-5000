from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest

import src.resource_manager as rm
from src.resource_manager import ResourceLimits, ResourceManager


def test_document_limit_checks_and_register_unregister():
    manager = ResourceManager(
        ResourceLimits(max_document_size_mb=1.0, max_total_storage_mb=10.0, max_documents=1)
    )
    ok, err = manager.check_document_size("a", int(0.5 * 1024 * 1024))
    assert ok is True
    assert err is None
    manager.register_document("a", int(0.5 * 1024 * 1024))

    ok2, err2 = manager.check_document_size("b", int(0.5 * 1024 * 1024))
    assert ok2 is False
    assert "Too many documents" in err2

    ok3, err3 = manager.check_document_size("a", int(3 * 1024 * 1024))
    assert ok3 is False
    assert "Document too large" in err3

    manager.unregister_document("a")
    assert manager.document_sizes == {}


def test_check_then_register_race_over_admits_past_the_storage_limit():
    """#236 rank11: two concurrent ingests using check-then-register (the old,
    non-atomic pattern) can BOTH pass admission before either registers,
    because neither has written to document_sizes yet when the other checks.

    This is the regression the atomic `reserve_document`
    closes below — the same race demonstrated here as a control.
    """
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0, max_documents=1000))

    # Both ingests of a 6MB document check admission (under the 10MB cap
    # individually) before either has registered — the classic TOCTOU window.
    ok_a, err_a = manager.check_document_size("doc_a", int(6 * 1024 * 1024))
    ok_b, err_b = manager.check_document_size("doc_b", int(6 * 1024 * 1024))
    assert ok_a is True and err_a is None
    assert ok_b is True and err_b is None  # <-- the race: should have been rejected

    manager.register_document("doc_a", int(6 * 1024 * 1024))
    manager.register_document("doc_b", int(6 * 1024 * 1024))

    # The limit is blown: 12MB registered against a 10MB cap.
    assert sum(manager.document_sizes.values()) > manager.limits.max_total_storage_mb


def test_reserve_document_closes_the_admission_race():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    first, error = manager.reserve_document("doc_a", 6 * 1024 * 1024)
    assert first is not None and error is None
    second, error = manager.reserve_document("doc_b", 6 * 1024 * 1024)
    assert second is None and "Total storage limit exceeded" in error
    assert manager.commit_document(first)
    assert manager.document_sizes == {"doc_a": 6.0}


def test_reserve_document_thread_race_admits_only_one():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    barrier = threading.Barrier(2)
    results = []

    def attempt(doc_id):
        barrier.wait(timeout=5)
        results.append(manager.reserve_document(doc_id, 6 * 1024 * 1024))

    threads = [threading.Thread(target=attempt, args=(doc,)) for doc in ("a", "b")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert len(results) == 2
    assert sum(token is not None for token, _ in results) == 1
    assert sum("Total storage limit exceeded" in (error or "") for _, error in results) == 1
    assert len(manager.pending_reservations) == 1


@pytest.mark.asyncio
async def test_reserve_document_async_race_admits_only_one():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    results = await asyncio.gather(
        manager.reserve_document_async("doc_a", 6 * 1024 * 1024),
        manager.reserve_document_async("doc_b", 6 * 1024 * 1024),
    )
    admitted = [token for token, _ in results if token is not None]
    assert len(admitted) == 1
    assert await manager.commit_document_async(admitted[0])
    assert manager.document_sizes == {admitted[0].file_id: 6.0}


def test_reserve_document_release_on_failure_frees_the_slot():
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=10.0))
    first, error = manager.reserve_document("doc_a", 6 * 1024 * 1024)
    assert first is not None and error is None
    assert manager.release_document(first)
    second, error = manager.reserve_document("doc_b", 6 * 1024 * 1024)
    assert second is not None and error is None


def test_health_summary_stats_and_cleanup_recommendation():
    manager = ResourceManager(
        ResourceLimits(
            max_document_size_mb=5.0,
            max_total_storage_mb=10.0,
            max_documents=10,
            max_memory_mb=512.0,
            warn_threshold=0.5,
        )
    )
    manager.register_document("a", int(4 * 1024 * 1024))
    manager.register_document("b", int(3 * 1024 * 1024))

    health = manager.check_health()
    assert "metrics" in health
    assert health["metrics"]["storage_mb"] > 0

    summary = manager.get_usage_summary()
    assert "Resource Usage Summary" in summary
    assert "Status:" in summary

    stats = manager.get_stats()
    assert "largest_documents" in stats
    assert len(stats["documents"]) == 2

    suggestion = manager.suggest_cleanup()
    assert suggestion is not None
    assert "Cleanup Suggestions" in suggestion


def test_memory_health_paths_with_monkeypatched_psutil(monkeypatch):
    manager = ResourceManager(ResourceLimits(max_total_storage_mb=1.0, max_memory_mb=100.0))
    manager.register_document("a", int(2 * 1024 * 1024))

    class _Proc:
        def memory_info(self):
            return SimpleNamespace(rss=200 * 1024 * 1024)

        def memory_percent(self):
            return 50.0

    class _Psutil:
        @staticmethod
        def Process():
            return _Proc()

        @staticmethod
        def virtual_memory():
            return SimpleNamespace(available=1024 * 1024 * 100, percent=65.0)

    monkeypatch.setattr(rm, "PSUTIL_AVAILABLE", True)
    monkeypatch.setattr(rm, "psutil", _Psutil)

    stats = manager.get_memory_usage()
    assert stats["process_memory_mb"] > 0
    healthy, warning = manager.check_memory_health()
    assert healthy is False
    assert "Storage limit exceeded" in warning


@pytest.mark.asyncio
async def test_async_wrappers_delegate():
    manager = ResourceManager(ResourceLimits(max_document_size_mb=2.0, max_total_storage_mb=10.0))
    ok, err = await manager.check_document_size_async("doc", int(1024 * 1024))
    assert ok is True
    assert err is None

    await manager.register_document_async("doc", int(1024 * 1024))
    health = await manager.check_health_async()
    assert "healthy" in health

    await manager.unregister_document_async("doc")
    assert "doc" not in manager.document_sizes
