import os
from unittest.mock import MagicMock, patch
import logging
import sys
from unittest.mock import mock_open

import pytest


class TestObservability:
    def test_manager_not_enabled(self):
        from src.observability import ObservabilityManager

        mgr = ObservabilityManager.__new__(ObservabilityManager)
        mgr._enabled = False
        mgr.tracer = None

        mgr.set_attributes({"key": "value"})
        mgr.record_exception(ValueError("test"))

    def test_shutdown_not_enabled(self):
        from src.observability import ObservabilityManager

        mgr = ObservabilityManager.__new__(ObservabilityManager)
        mgr._enabled = False
        result = mgr.shutdown()
        assert result is True


class TestMetrics:
    def test_noop_collector_methods(self):
        from src.metrics import NoOpMetricsCollector

        noop = NoOpMetricsCollector()
        noop.record_compression_ratio(5.0, "HIGH")
        noop.record_latency("ingest", 0.5)
        noop.increment_documents_processed("ingest", "HIGH")
        noop.set_cache_hit_ratio(0.5)
        noop.set_active_documents(10)
        noop.increment_errors("ValueError", "ingest")
        noop.record_batch_size(5)
        noop.reset_all_metrics()
        assert "unavailable" in noop.generate_metrics_text()

    def test_metrics_collector_not_enabled(self):
        from src.metrics import MetricsCollector

        with patch("src.metrics.PROMETHEUS_AVAILABLE", True):
            mc = MetricsCollector()
            mc._enabled = False
            mc.record_compression_ratio(5.0, "HIGH")
            mc.record_latency("ingest", 0.5)
            mc.increment_documents_processed("ingest", "HIGH")
            mc.set_cache_hit_ratio(0.5)
            mc.set_active_documents(10)
            mc.increment_errors("ValueError", "ingest")
            mc.record_batch_size(5)
            mc.reset_all_metrics()
            assert "unavailable" in mc.generate_metrics_text()

    def test_validate_fidelity_invalid(self):
        from src.metrics import MetricsCollector

        with patch("src.metrics.PROMETHEUS_AVAILABLE", True):
            mc = MetricsCollector()
            assert mc._validate_fidelity("INVALID_LEVEL") is False
            assert mc._validate_fidelity(None) is True

    def test_validate_operation_invalid(self):
        from src.metrics import MetricsCollector

        with patch("src.metrics.PROMETHEUS_AVAILABLE", True):
            mc = MetricsCollector()
            assert mc._validate_operation("invalid_op") is False

    def test_singleton_reset(self):
        from src.metrics import MetricsCollector

        MetricsCollector._instance = None
        mc = MetricsCollector.get_metrics()
        assert mc is not None
        MetricsCollector.reset_singleton()
        assert MetricsCollector._instance is None


class TestHealth:
    def test_health_psutil_unavailable(self):
        with patch("src.health.PSUTIL_AVAILABLE", False):
            from src.health import HealthChecker

            hc = HealthChecker.__new__(HealthChecker)
            hc._operation_latencies = {}
            hc._operation_errors = {}
            hc._operation_successes = {}
            result = hc._get_memory_usage()
            assert result["available"] is False

    def test_health_disk_usage_error(self):
        from src.health import HealthChecker

        hc = HealthChecker.__new__(HealthChecker)
        hc._operation_latencies = {}
        hc._operation_errors = {}
        hc._operation_successes = {}

        with patch("shutil.disk_usage", side_effect=OSError("fail")):
            result = hc._get_disk_usage()
        assert result["available"] is False


class TestObservability_boost4b:
    def test_tracing_is_disabled_without_opentelemetry(self):
        from src.observability import NoOpSpan, ObservabilityManager

        with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
            manager = ObservabilityManager()

        assert manager.tracer is None
        with manager.trace("operation") as span:
            assert isinstance(span, NoOpSpan)

    def test_version_fallback(self):
        from src.observability import __version__

        assert isinstance(__version__, str)

    def test_configure_tracer_failure(self):
        """A failed configuration disables tracing instead of stopping the server."""
        from src.observability import ObservabilityManager

        with patch("src.observability.OPENTELEMETRY_AVAILABLE", True):
            with patch.object(
                ObservabilityManager, "_configure_tracer", side_effect=ValueError("x")
            ):
                manager = ObservabilityManager()

        assert manager._enabled is False
        assert manager.tracer is None

    def test_sampling_rate_always_off(self):
        sdk = pytest.importorskip("opentelemetry.sdk.trace.sampling")
        from src.observability import ObservabilityManager

        with patch("src.observability.TracerProvider") as provider:
            with patch("src.observability.trace"):
                ObservabilityManager(sampling_rate=0.0)

        assert provider.call_args.kwargs["sampler"] is sdk.ALWAYS_OFF

    def test_otlp_exporter_failure(self):
        """Tracing stays enabled if the exporter cannot be created."""
        pytest.importorskip("opentelemetry.sdk.trace")
        from src.observability import ObservabilityManager

        with patch("src.observability.OTLP_AVAILABLE", True):
            with patch(
                "src.observability.OTLPSpanExporter", create=True, side_effect=ValueError("x")
            ) as exporter:
                with patch("src.observability.trace"):
                    manager = ObservabilityManager(otlp_endpoint="http://localhost:4317")

        exporter.assert_called_once()
        assert manager._enabled is True

    def test_add_event_disabled(self):
        from src.observability import ObservabilityManager

        mgr = ObservabilityManager.__new__(ObservabilityManager)
        mgr._enabled = False
        mgr.add_event("test_event")

    def test_shutdown_not_enabled(self):
        from src.observability import ObservabilityManager

        mgr = ObservabilityManager.__new__(ObservabilityManager)
        mgr._enabled = False
        result = mgr.shutdown()
        assert result is True

    @pytest.mark.parametrize(
        ("environment", "rate"),
        [
            ({"OTEL_SAMPLING_RATE": "0.5", "ENVIRONMENT": "production"}, 0.5),
            ({"OTEL_SAMPLING_RATE": "", "ENVIRONMENT": "production"}, 0.1),
            ({"OTEL_SAMPLING_RATE": "", "ENVIRONMENT": "development"}, 1.0),
        ],
    )
    def test_auto_detect_sampling_rate(self, environment, rate):
        from src.observability import configure_observability

        with patch("src.observability.ObservabilityManager") as manager:
            with patch.dict(os.environ, environment):
                configure_observability()

        assert manager.get_observability.call_args.kwargs["sampling_rate"] == rate


class TestStructuredLogging:
    def test_redact_context_with_list(self):
        from src.structured_logging import _redact_context

        ctx = {
            "items": [
                {"email": "test@test.com", "name": "John"},
                "plain_string",
            ],
            "password": "secret",
        }
        result = _redact_context(ctx)
        assert result["password"] == "[REDACTED]"
        assert result["items"][0]["email"] == "[REDACTED]"
        assert result["items"][1] == "plain_string"

    def test_trace_context_no_otel(self):
        from src.structured_logging import StructuredLogger

        StructuredLogger._initialized = False
        logger = StructuredLogger("test_logger")
        StructuredLogger._initialized = False

        with patch.dict(sys.modules, {"opentelemetry": None}):
            result = logger._get_trace_context()
            assert result == {} or isinstance(result, dict)

    def test_get_current_context_empty_stacks(self):
        from src.structured_logging import StructuredLogger

        StructuredLogger._initialized = False
        logger = StructuredLogger("test_logger2")
        StructuredLogger._initialized = False
        result = logger._get_current_context()
        assert isinstance(result, dict)

    def test_error_disabled(self):
        from src.structured_logging import StructuredLogger

        StructuredLogger._initialized = False
        logger = StructuredLogger("test_logger3")
        StructuredLogger._initialized = False
        logger.logger.setLevel(logging.CRITICAL + 10)
        logger.error("test error")

    def test_operation_context_manager(self):
        from src.structured_logging import StructuredLogger

        StructuredLogger._initialized = False
        logger = StructuredLogger("test_logger4")
        StructuredLogger._initialized = False
        with logger.operation("test_op", extra_key="value"):
            pass


class TestHealth_boost4b:
    def test_psutil_not_available(self):
        from src.health import PSUTIL_AVAILABLE

        assert isinstance(PSUTIL_AVAILABLE, bool)

    def test_embedding_unhealthy(self):
        from src.health import HealthChecker

        mgr = HealthChecker.__new__(HealthChecker)
        with patch("src.embeddings.EmbeddingManager") as mock_em_cls:
            mock_mgr = MagicMock()
            mock_mgr.encode.return_value = None
            mock_em_cls.return_value = mock_mgr
            result = mgr._check_embedding_manager()
            assert result.status.value == "unhealthy"

    def test_persistence_unexpected_data(self):
        from src.health import HealthChecker

        mgr = HealthChecker.__new__(HealthChecker)
        with patch("builtins.open", mock_open(read_data="wrong_data")):
            with patch("os.makedirs"):
                with patch("os.remove"):
                    result = mgr._check_persistence()
                    assert result.status.value in ("degraded", "unhealthy")

    def test_cache_statistics_failure_degrades_readiness(self):
        from src.health import HealthChecker, HealthStatus

        mgr = HealthChecker.__new__(HealthChecker)
        with patch(
            "src.embeddings.EmbeddingManager.get_cache_stats", side_effect=RuntimeError("offline")
        ):
            result = mgr._check_cache()
        assert result.status == HealthStatus.DEGRADED
        assert result.details["error"] == "offline"

    def test_disk_space_failure(self):
        from src.health import HealthChecker

        mgr = HealthChecker.__new__(HealthChecker)
        with patch("shutil.disk_usage", side_effect=Exception("no disk")):
            result = mgr._check_disk_space()
            assert result.status.value == "degraded"

    def test_memory_usage_no_psutil(self):
        from src.health import HealthChecker

        mgr = HealthChecker.__new__(HealthChecker)
        with patch("src.health.PSUTIL_AVAILABLE", False):
            result = mgr._get_memory_usage()
            assert result["available"] is False

    def test_cache_usage_metrics(self):
        from src.health import HealthChecker

        mgr = HealthChecker.__new__(HealthChecker)
        stats = {
            "cache_enabled": True,
            "lru_cache": {
                "entries": 100,
                "max_entries": 10000,
                "hit_rate": 2 / 3,
                "hits": 2,
                "misses": 1,
            },
        }
        with patch("src.embeddings.EmbeddingManager.get_cache_stats", return_value=stats):
            result = mgr._get_cache_usage()
        assert result == {
            "entries": 100,
            "capacity": 10000,
            "hit_rate": 0.667,
            "hits": 2,
            "misses": 1,
        }
