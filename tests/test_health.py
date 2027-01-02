import numpy as np
import pytest
import time
from datetime import datetime, timedelta, timezone
from unittest.mock import Mock, patch

from src.health import (
    ComponentHealth,
    HealthChecker,
    HealthStatus,
    get_health,
)


class TestBasicHealthChecks:
    def test_health_singleton(self):
        health1 = get_health()
        health2 = get_health()
        assert health1 is health2

    def test_liveness_check(self):
        health = get_health()
        health.reset_metrics()

        result = health.check_liveness()

        assert result["status"] == HealthStatus.HEALTHY.value
        assert "timestamp" in result
        assert result["timestamp"].endswith("Z")
        assert "+" not in result["timestamp"]  # no second time zone

    def test_readiness_check(self):
        health = get_health()
        health.reset_metrics()

        result = health.check_readiness()

        assert "status" in result
        assert result["status"] in [
            HealthStatus.HEALTHY.value,
            HealthStatus.DEGRADED.value,
            HealthStatus.UNHEALTHY.value,
        ]
        assert "timestamp" in result
        assert "components" in result
        assert "embedding_manager" in result["components"]
        assert "persistence" in result["components"]
        assert "cache" in result["components"]
        assert "disk_space" in result["components"]

        for _component_name, component_data in result["components"].items():
            assert "status" in component_data
            assert "message" in component_data
            assert "details" in component_data

    def test_check_component_specific(self):
        health = get_health()
        health.reset_metrics()

        component = health.check_component("embedding_manager")
        assert component is not None
        assert component.name == "embedding_manager"
        assert isinstance(component.status, HealthStatus)

        invalid = health.check_component("nonexistent")
        assert invalid is None


class TestComponentHealth:
    def test_check_embedding_manager(self):
        health = get_health()
        health.reset_metrics()

        component = health._check_embedding_manager()

        assert component.name == "embedding_manager"
        assert component.status in [HealthStatus.HEALTHY, HealthStatus.UNHEALTHY]
        assert component.message
        assert isinstance(component.last_check, datetime)

        if component.status == HealthStatus.HEALTHY:
            assert "embedding_dim" in component.details
            assert component.details["embedding_dim"] > 0

    def test_check_embedding_manager_failure(self):
        health = get_health()
        health.reset_metrics()

        with patch("src.embeddings.EmbeddingManager", side_effect=ImportError("Model not found")):
            component = health._check_embedding_manager()

            assert component.name == "embedding_manager"
            assert component.status == HealthStatus.UNHEALTHY
            assert "unavailable" in component.message.lower()
            assert "error" in component.details

    def test_check_persistence(self, tmp_path, monkeypatch):
        """The check writes to the data directory and removes its file."""
        monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path / "data"))

        component = get_health()._check_persistence()

        assert component.name == "persistence"
        assert component.status is HealthStatus.HEALTHY
        assert isinstance(component.last_check, datetime)
        assert list((tmp_path / "data").iterdir()) == []

    def test_check_persistence_failure(self):
        health = get_health()
        health.reset_metrics()

        with patch("builtins.open", side_effect=PermissionError("Access denied")):
            component = health._check_persistence()

            assert component.name == "persistence"
            assert component.status == HealthStatus.UNHEALTHY
            assert "unavailable" in component.message.lower()
            assert "error" in component.details

    @pytest.mark.parametrize(
        ("inserts", "expected", "message"),
        [
            (0, HealthStatus.HEALTHY, "operational"),
            (1, HealthStatus.HEALTHY, "operational"),
            (8, HealthStatus.DEGRADED, "nearing capacity"),
            (11, HealthStatus.DEGRADED, "at capacity"),
        ],
    )
    def test_check_cache(self, monkeypatch, inserts, expected, message):
        """A full cache is degraded and not unhealthy, because evictions are normal operation."""
        import numpy as np

        from src.embedding_cache import LRUEmbeddingCache
        from src.embeddings import EmbeddingManager

        monkeypatch.setattr(EmbeddingManager, "_instance", None)
        manager = EmbeddingManager()
        cache = LRUEmbeddingCache(max_entries=10)
        manager._lru_cache = cache
        for i in range(inserts):
            cache.put(str(i), np.array([i]))
        assert cache.get("missing") is None
        if inserts:
            assert cache.get(str(inserts - 1)) is not None

        component = get_health()._check_cache()
        assert component.name == "cache"
        assert component.status == expected
        assert message in component.message.lower()
        assert component.details["entries"] == min(inserts, 10)
        assert component.details["capacity"] == 10
        assert component.details["usage_ratio"] == min(inserts, 10) / 10
        assert component.details["hit_rate"] == (0.5 if inserts else 0.0)
        assert get_health()._get_cache_usage() == {
            "entries": min(inserts, 10),
            "capacity": 10,
            "hits": int(bool(inserts)),
            "misses": 1,
            "hit_rate": 0.5 if inserts else 0.0,
        }

    def test_check_disk_space(self):
        health = get_health()
        health.reset_metrics()

        component = health._check_disk_space()

        assert component.name == "disk_space"
        assert component.status in [
            HealthStatus.HEALTHY,
            HealthStatus.DEGRADED,
            HealthStatus.UNHEALTHY,
        ]
        assert isinstance(component.last_check, datetime)

        if component.status != HealthStatus.DEGRADED or "error" not in component.details:
            assert "free_gb" in component.details
            assert "used_gb" in component.details
            assert "total_gb" in component.details

    def test_check_disk_space_low(self):
        health = get_health()
        health.reset_metrics()

        mock_usage = Mock()
        mock_usage.free = int(0.5 * 1024**3)
        mock_usage.used = int(99.5 * 1024**3)
        mock_usage.total = int(100 * 1024**3)

        with patch("shutil.disk_usage", return_value=mock_usage):
            component = health._check_disk_space()

            assert component.status == HealthStatus.DEGRADED
            assert "low disk space" in component.message.lower()

    def test_check_disk_space_critical(self):
        health = get_health()
        health.reset_metrics()

        mock_usage = Mock()
        mock_usage.free = int(0.05 * 1024**3)
        mock_usage.used = int(99.95 * 1024**3)
        mock_usage.total = int(100 * 1024**3)

        with patch("shutil.disk_usage", return_value=mock_usage):
            component = health._check_disk_space()

            assert component.status == HealthStatus.UNHEALTHY
            assert "critical disk space" in component.message.lower()


class TestHealthStatus:
    def test_overall_status_healthy(self):
        health = get_health()
        health.reset_metrics()

        with (
            patch.object(health, "_check_embedding_manager") as mock_emb,
            patch.object(health, "_check_persistence") as mock_pers,
            patch.object(health, "_check_cache") as mock_cache,
            patch.object(health, "_check_disk_space") as mock_disk,
        ):

            for mock in [mock_emb, mock_pers, mock_cache, mock_disk]:
                mock.return_value = ComponentHealth(
                    name="test",
                    status=HealthStatus.HEALTHY,
                    message="OK",
                    last_check=datetime.now(timezone.utc),
                    details={},
                )

            result = health.check_readiness()
            assert result["status"] == HealthStatus.HEALTHY.value

    def test_overall_status_degraded(self):
        health = get_health()
        health.reset_metrics()

        with (
            patch.object(health, "_check_embedding_manager") as mock_emb,
            patch.object(health, "_check_persistence") as mock_pers,
            patch.object(health, "_check_cache") as mock_cache,
            patch.object(health, "_check_disk_space") as mock_disk,
        ):

            mock_emb.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_pers.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.DEGRADED,
                message="Warning",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_cache.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_disk.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )

            result = health.check_readiness()
            assert result["status"] == HealthStatus.DEGRADED.value

    def test_overall_status_unhealthy(self):
        health = get_health()
        health.reset_metrics()

        with (
            patch.object(health, "_check_embedding_manager") as mock_emb,
            patch.object(health, "_check_persistence") as mock_pers,
            patch.object(health, "_check_cache") as mock_cache,
            patch.object(health, "_check_disk_space") as mock_disk,
        ):

            mock_emb.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.UNHEALTHY,
                message="Error",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_pers.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_cache.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_disk.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )

            result = health.check_readiness()
            assert result["status"] == HealthStatus.UNHEALTHY.value

    def test_overall_status_mixed_degraded(self):
        health = get_health()
        health.reset_metrics()

        with (
            patch.object(health, "_check_embedding_manager") as mock_emb,
            patch.object(health, "_check_persistence") as mock_pers,
            patch.object(health, "_check_cache") as mock_cache,
            patch.object(health, "_check_disk_space") as mock_disk,
        ):

            mock_emb.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.DEGRADED,
                message="Warning",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_pers.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.DEGRADED,
                message="Warning",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_cache.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )
            mock_disk.return_value = ComponentHealth(
                name="test",
                status=HealthStatus.HEALTHY,
                message="OK",
                last_check=datetime.now(timezone.utc),
                details={},
            )

            result = health.check_readiness()
            assert result["status"] == HealthStatus.DEGRADED.value


class TestCaching:
    def test_readiness_caching(self):
        """Results are cached for 10 seconds."""
        health = get_health()
        health.reset_metrics()

        result1 = health.check_readiness()
        timestamp1 = result1["timestamp"]

        time.sleep(0.1)
        result2 = health.check_readiness()
        timestamp2 = result2["timestamp"]

        assert timestamp1 == timestamp2
        assert result1 == result2

    def test_readiness_cache_expiry(self):
        health = get_health()
        health.reset_metrics()

        original_duration = health.cache_duration
        health.cache_duration = timedelta(milliseconds=100)

        try:
            result1 = health.check_readiness()
            timestamp1 = result1["timestamp"]

            time.sleep(0.15)

            result2 = health.check_readiness()
            timestamp2 = result2["timestamp"]

            assert timestamp1 != timestamp2
        finally:
            health.cache_duration = original_duration

    def test_diagnostics_caching(self):
        health = get_health()
        health.reset_metrics()

        result1 = health.get_diagnostics()
        timestamp1 = result1["timestamp"]

        time.sleep(0.1)
        result2 = health.get_diagnostics()
        timestamp2 = result2["timestamp"]

        assert timestamp1 == timestamp2

    def test_diagnostics_cache_expiry(self):
        health = get_health()
        health.reset_metrics()

        original_duration = health.cache_duration
        health.cache_duration = timedelta(milliseconds=100)

        try:
            result1 = health.get_diagnostics()
            timestamp1 = result1["timestamp"]

            time.sleep(0.15)

            result2 = health.get_diagnostics()
            timestamp2 = result2["timestamp"]

            assert timestamp1 != timestamp2
        finally:
            health.cache_duration = original_duration

    def test_reset_metrics_clears_cache(self):
        health = get_health()

        health.check_readiness()
        health.get_diagnostics()

        assert health._cached_readiness is not None
        assert health._cached_diagnostics is not None

        health.reset_metrics()

        assert health._cached_readiness is None
        assert health._cached_diagnostics is None


class TestPerformanceMetrics:
    def test_record_operation_latency(self):
        health = get_health()
        health.reset_metrics()

        health.record_operation_latency("compress", 0.123)
        health.record_operation_latency("compress", 0.456)
        health.record_operation_latency("compress", 0.789)

        percentiles = health._calculate_latency_percentiles()
        assert "compress" in percentiles
        assert percentiles["compress"]["count"] == 3

    def test_calculate_latency_percentiles(self):
        health = get_health()
        health.reset_metrics()

        for i in range(100):
            health.record_operation_latency("test", i / 1000.0)

        percentiles = health._calculate_latency_percentiles()
        assert "test" in percentiles
        assert "p50" in percentiles["test"]
        assert "p95" in percentiles["test"]
        assert "p99" in percentiles["test"]
        assert percentiles["test"]["count"] == 100

        assert 0.04 <= percentiles["test"]["p50"] <= 0.06
        assert 0.09 <= percentiles["test"]["p95"] <= 0.10
        assert 0.098 <= percentiles["test"]["p99"] <= 0.10

    def test_latency_percentiles_edge_cases(self):
        health = get_health()
        health.reset_metrics()

        health.record_operation_latency("single", 0.5)
        percentiles = health._calculate_latency_percentiles()
        assert percentiles["single"]["p50"] == 0.5
        assert percentiles["single"]["p95"] == 0.5
        assert percentiles["single"]["p99"] == 0.5

    def test_record_operation_success(self):
        health = get_health()
        health.reset_metrics()

        health.record_operation_success("compress")
        health.record_operation_success("compress")
        health.record_operation_success("expand")

        error_rates = health._calculate_error_rates()
        assert "compress" in error_rates
        assert error_rates["compress"]["successes"] == 2
        assert error_rates["compress"]["errors"] == 0
        assert error_rates["compress"]["error_rate"] == 0.0

    def test_record_operation_error(self):
        health = get_health()
        health.reset_metrics()

        health.record_operation_error("compress")
        health.record_operation_success("compress")
        health.record_operation_success("compress")

        error_rates = health._calculate_error_rates()
        assert "compress" in error_rates
        assert error_rates["compress"]["errors"] == 1
        assert error_rates["compress"]["successes"] == 2
        assert error_rates["compress"]["total"] == 3
        assert error_rates["compress"]["error_rate"] == pytest.approx(0.3333, abs=0.01)

    def test_calculate_error_rates_multiple_operations(self):
        health = get_health()
        health.reset_metrics()

        for _ in range(9):
            health.record_operation_success("compress")
        health.record_operation_error("compress")

        for _ in range(7):
            health.record_operation_error("expand")
        for _ in range(3):
            health.record_operation_success("expand")

        error_rates = health._calculate_error_rates()

        assert error_rates["compress"]["error_rate"] == 0.1
        assert error_rates["expand"]["error_rate"] == 0.7

    def test_latency_pruning(self):
        """Only the last 1000 measurements of an operation are kept."""
        health = get_health()
        health.reset_metrics()

        for i in range(1500):
            health.record_operation_latency("test", i / 10000.0)

        assert len(health._operation_latencies["test"]) == 1000

        percentiles = health._calculate_latency_percentiles()
        assert percentiles["test"]["count"] == 1000


class TestDiagnostics:
    def test_get_diagnostics(self):
        health = get_health()
        health.reset_metrics()

        diagnostics = health.get_diagnostics()

        assert "status" in diagnostics
        assert "timestamp" in diagnostics
        assert "components" in diagnostics
        assert "performance" in diagnostics
        assert "resources" in diagnostics

    def test_diagnostics_performance_section(self):
        health = get_health()
        health.reset_metrics()

        health.record_operation_latency("compress", 0.123)
        health.record_operation_success("compress")

        diagnostics = health.get_diagnostics()

        assert "latencies" in diagnostics["performance"]
        assert "error_rates" in diagnostics["performance"]

    def test_diagnostics_resources_section(self):
        health = get_health()
        health.reset_metrics()

        diagnostics = health.get_diagnostics()

        assert "memory" in diagnostics["resources"]
        assert "disk" in diagnostics["resources"]
        assert "cache" in diagnostics["resources"]

    def test_diagnostics_memory_usage(self):
        health = get_health()
        health.reset_metrics()

        memory = health._get_memory_usage()

        assert "available" in memory
        if memory["available"]:
            assert "rss_mb" in memory
            assert "vms_mb" in memory

    def test_diagnostics_disk_usage(self):
        health = get_health()
        health.reset_metrics()

        disk = health._get_disk_usage()

        if "available" in disk and not disk["available"]:
            assert "error" in disk
        else:
            assert "free_gb" in disk
            assert "used_gb" in disk
            assert "total_gb" in disk
            assert "percent_used" in disk

    def test_diagnostics_cache_disabled(self, monkeypatch):
        from src.embeddings import EmbeddingManager

        monkeypatch.setattr(EmbeddingManager, "_instance", None)
        EmbeddingManager(enable_cache=False)
        health = get_health()
        assert health._get_cache_usage() == {"available": False, "enabled": False}
        assert health._check_cache().status == HealthStatus.HEALTHY


class TestComponentHealthDataclass:
    def test_component_health_creation(self):
        component = ComponentHealth(
            name="test_component",
            status=HealthStatus.HEALTHY,
            message="All good",
            last_check=datetime.now(timezone.utc),
            details={"key": "value"},
        )

        assert component.name == "test_component"
        assert component.status == HealthStatus.HEALTHY
        assert component.message == "All good"
        assert isinstance(component.last_check, datetime)
        assert component.details == {"key": "value"}

    def test_component_health_default_details(self):
        component = ComponentHealth(
            name="test",
            status=HealthStatus.DEGRADED,
            message="Warning",
            last_check=datetime.now(timezone.utc),
        )

        assert component.details == {}


class TestHealthStatusEnum:
    def test_health_status_values(self):
        assert HealthStatus.HEALTHY.value == "healthy"
        assert HealthStatus.DEGRADED.value == "degraded"
        assert HealthStatus.UNHEALTHY.value == "unhealthy"

    def test_health_status_string_comparison(self):
        status = HealthStatus.HEALTHY
        assert status.value == "healthy"
        assert status == HealthStatus.HEALTHY


class TestEdgeCases:
    def test_empty_metrics(self):
        health = get_health()
        health.reset_metrics()

        diagnostics = health.get_diagnostics()

        assert diagnostics["performance"]["latencies"] == {}
        assert diagnostics["performance"]["error_rates"] == {}

    def test_concurrent_metric_recording(self):
        health = get_health()
        health.reset_metrics()

        health.record_operation_latency("compress", 0.1)
        result1 = health.check_readiness()
        health.record_operation_success("compress")
        result2 = health.check_readiness()

        assert "status" in result1
        assert "status" in result2

    def test_health_check_during_cache_expiry(self):
        health = get_health()
        health.reset_metrics()

        original_duration = health.cache_duration
        health.cache_duration = timedelta(milliseconds=50)

        try:
            result1 = health.check_readiness()

            # The pause equals the cache duration.
            time.sleep(0.05)

            result2 = health.check_readiness()

            assert "status" in result1
            assert "status" in result2
        finally:
            health.cache_duration = original_duration


def test_embedding_check_reports_the_dimension():
    manager = Mock(encode=Mock(return_value=np.ones((1, 384))))
    with patch("src.embeddings.EmbeddingManager", return_value=manager):
        health = HealthChecker().check_component("embedding_manager")
    assert health.details == {"embedding_dim": 384}
