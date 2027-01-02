"""Tests for the Prometheus metrics and for the collector without prometheus_client."""

import logging
from unittest.mock import patch

import pytest

from src.metrics import (
    get_metrics,
    MetricsCollector,
    NoOpMetricsCollector,
    ALLOWED_FIDELITY_LEVELS,
    ALLOWED_OPERATIONS,
    ALLOWED_STATUSES,
    PROMETHEUS_AVAILABLE,
)


@pytest.fixture
def metrics():
    """Return a new collector without recorded values."""
    MetricsCollector.reset_singleton()
    instance = get_metrics()
    if hasattr(instance, "reset_all_metrics"):
        instance.reset_all_metrics()
    return instance


class TestBasicMetrics:
    def test_record_compression_ratio(self, metrics):
        metrics.record_compression_ratio(7.5, "BALANCED")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "compression_ratio" in text
            assert 'fidelity_level="BALANCED"' in text
            assert "# TYPE compression_ratio histogram" in text

    def test_record_latency(self, metrics):
        metrics.record_latency("compress", 0.35, "BALANCED")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "processing_latency_seconds" in text
            assert 'operation="compress"' in text
            assert 'fidelity_level="BALANCED"' in text
            assert "# TYPE processing_latency_seconds histogram" in text

    def test_record_latency_without_fidelity(self, metrics):
        metrics.record_latency("batch_ingest", 5.2)

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "processing_latency_seconds" in text
            assert 'operation="batch_ingest"' in text
            assert 'fidelity_level="NONE"' in text

    def test_increment_documents_processed(self, metrics):
        metrics.increment_documents_processed("ingest", "HIGH", "success")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "documents_processed_total" in text
            assert 'operation="ingest"' in text
            assert 'fidelity_level="HIGH"' in text
            assert 'status="success"' in text
            assert "# TYPE documents_processed_total counter" in text

    def test_increment_documents_processed_failure(self, metrics):
        metrics.increment_documents_processed("compress", "BALANCED", "failure")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "documents_processed_total" in text
            assert 'status="failure"' in text

    def test_set_cache_hit_ratio(self, metrics):
        metrics.set_cache_hit_ratio(0.75)

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "cache_hit_ratio" in text
            assert "# TYPE cache_hit_ratio gauge" in text
            assert "cache_hit_ratio 0.75" in text

    def test_set_cache_hit_ratio_clamping(self, metrics):
        metrics.set_cache_hit_ratio(1.5)  # limited to 1.0

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "cache_hit_ratio 1.0" in text

        metrics.set_cache_hit_ratio(-0.5)  # limited to 0.0

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "cache_hit_ratio 0.0" in text

    def test_set_active_documents(self, metrics):
        metrics.set_active_documents(42)

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "active_documents" in text
            assert "# TYPE active_documents gauge" in text
            assert "active_documents 42" in text

    def test_increment_errors(self, metrics):
        metrics.increment_errors("ValueError", "compress")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "errors_total" in text
            assert 'error_type="ValueError"' in text
            assert 'operation="compress"' in text
            assert "# TYPE errors_total counter" in text

    def test_record_batch_size(self, metrics):
        metrics.record_batch_size(25, "batch_ingest")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "batch_size" in text
            assert 'operation="batch_ingest"' in text
            assert "# TYPE batch_size histogram" in text

    def test_record_batch_size_default_operation(self, metrics):
        # The default operation is batch_ingest.
        metrics.record_batch_size(50)

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "batch_size" in text
            assert 'operation="batch_ingest"' in text

    def test_record_provider_cache_telemetry(self, metrics):
        metrics.record_provider_cache_telemetry(
            {
                "provider": "openai",
                "validation_status": "validated",
                "cache_hit_detected": True,
                "cached_input_tokens": 300,
                "cache_creation_input_tokens": 120,
                "estimated_cache_savings_usd": 0.0042,
            }
        )

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "provider_cache_observations_total" in text
            assert (
                'provider_cache_observations_total{cache_hit="true",provider="openai",'
                'validation_status="validated"} 1.0' in text
            )
            assert 'provider_cache_read_tokens_total{provider="openai"} 300.0' in text
            assert 'provider_cache_creation_tokens_total{provider="openai"} 120.0' in text
            assert "provider_cache_savings_usd_total" in text


class TestCardinalityControl:
    """Unknown label values are refused, because each new value adds a time series."""

    def test_validate_fidelity_level(self, metrics):
        for fidelity in ALLOWED_FIDELITY_LEVELS:
            metrics.record_compression_ratio(5.0, fidelity)

    def test_reject_invalid_fidelity(self, metrics, caplog):
        with caplog.at_level(logging.WARNING):
            metrics.record_compression_ratio(5.0, "INVALID_FIDELITY")

        if PROMETHEUS_AVAILABLE:
            assert any("Invalid fidelity level" in record.message for record in caplog.records)

            text = metrics.generate_metrics_text()
            assert "INVALID_FIDELITY" not in text

    def test_validate_operation(self, metrics):
        for operation in ALLOWED_OPERATIONS:
            metrics.record_latency(operation, 0.5, "BALANCED")

    def test_reject_invalid_operation(self, metrics, caplog):
        with caplog.at_level(logging.WARNING):
            metrics.record_latency("invalid_operation", 0.5, "BALANCED")

        if PROMETHEUS_AVAILABLE:
            assert any("Invalid operation" in record.message for record in caplog.records)

            text = metrics.generate_metrics_text()
            assert "invalid_operation" not in text

    def test_validate_status(self, metrics):
        for status in ALLOWED_STATUSES:
            metrics.increment_documents_processed("ingest", "BALANCED", status)

    def test_reject_invalid_status(self, metrics, caplog):
        with caplog.at_level(logging.WARNING):
            metrics.increment_documents_processed("ingest", "BALANCED", "invalid_status")

        if PROMETHEUS_AVAILABLE:
            assert any("Invalid status" in record.message for record in caplog.records)

            text = metrics.generate_metrics_text()
            assert "invalid_status" not in text


class TestSingleton:
    def test_metrics_singleton(self):
        MetricsCollector.reset_singleton()

        metrics1 = get_metrics()
        metrics2 = get_metrics()

        assert metrics1 is metrics2

    @pytest.mark.skipif(not PROMETHEUS_AVAILABLE, reason="prometheus_client is not installed")
    def test_reset_singleton(self):
        metrics1 = get_metrics()

        MetricsCollector.reset_singleton()

        assert get_metrics() is not metrics1


class TestPrometheusOutput:
    def test_generate_metrics_text(self, metrics):
        metrics.record_compression_ratio(7.5, "BALANCED")
        metrics.record_latency("compress", 0.35, "BALANCED")
        metrics.increment_documents_processed("ingest", "HIGH", "success")

        text = metrics.generate_metrics_text()

        assert len(text) > 0

        if PROMETHEUS_AVAILABLE:
            assert "# HELP" in text
            assert "# TYPE" in text

    def test_metrics_text_format(self, metrics):
        metrics.record_compression_ratio(7.5, "BALANCED")

        text = metrics.generate_metrics_text()

        if PROMETHEUS_AVAILABLE:
            assert "# HELP compression_ratio" in text
            assert "# TYPE compression_ratio histogram" in text

            assert "compression_ratio_bucket" in text
            assert "le=" in text

            assert "compression_ratio_sum" in text
            assert "compression_ratio_count" in text

    def test_histogram_buckets(self, metrics):
        metrics.record_compression_ratio(7.5, "BALANCED")

        text = metrics.generate_metrics_text()

        if PROMETHEUS_AVAILABLE:
            # The buckets of compression_ratio end at 1, 2, 3, 5, 7, 10, 15, 20, 30 and 50.
            assert 'le="7.0"' in text
            assert 'le="10.0"' in text
            assert 'le="+Inf"' in text

    def test_multiple_metrics_in_output(self, metrics):
        metrics.record_compression_ratio(7.5, "BALANCED")
        metrics.set_cache_hit_ratio(0.75)
        metrics.set_active_documents(42)
        metrics.increment_errors("ValueError", "compress")

        text = metrics.generate_metrics_text()

        if PROMETHEUS_AVAILABLE:
            assert "compression_ratio" in text
            assert "cache_hit_ratio" in text
            assert "active_documents" in text
            assert "errors_total" in text


class TestGracefulDegradation:
    @pytest.mark.skipif(PROMETHEUS_AVAILABLE, reason="Only test when prometheus unavailable")
    def test_noop_when_prometheus_unavailable(self):
        MetricsCollector.reset_singleton()

        metrics = get_metrics()

        assert isinstance(metrics, NoOpMetricsCollector)

        metrics.record_compression_ratio(5.0, "BALANCED")
        metrics.record_latency("compress", 0.5, "BALANCED")
        metrics.increment_documents_processed("ingest", "HIGH", "success")
        metrics.set_cache_hit_ratio(0.75)
        metrics.set_active_documents(42)
        metrics.increment_errors("ValueError", "compress")
        metrics.record_batch_size(25)

        text = metrics.generate_metrics_text()
        assert "unavailable" in text.lower()

    @pytest.mark.skipif(not PROMETHEUS_AVAILABLE, reason="Only test when prometheus available")
    def test_warning_when_prometheus_unavailable(self, caplog):
        with patch("src.metrics.PROMETHEUS_AVAILABLE", False):
            MetricsCollector.reset_singleton()

            with caplog.at_level(logging.WARNING):
                metrics = MetricsCollector()

            assert any(
                "prometheus_client not installed" in record.message for record in caplog.records
            )
            assert not metrics._enabled

    def test_noop_methods_safe(self):
        """The methods of the disabled collector accept the same calls and do nothing."""
        noop = NoOpMetricsCollector()

        noop.record_compression_ratio(5.0, "BALANCED")
        noop.record_latency("compress", 0.5, "BALANCED")
        noop.increment_documents_processed("ingest", "HIGH", "success")
        noop.set_cache_hit_ratio(0.75)
        noop.set_active_documents(42)
        noop.increment_errors("ValueError", "compress")
        noop.record_batch_size(25)
        noop.reset_all_metrics()

        result = noop.get_metrics()
        assert isinstance(result, NoOpMetricsCollector)

        noop.reset_singleton()


class TestReset:
    @pytest.mark.skipif(not PROMETHEUS_AVAILABLE, reason="prometheus_client is not installed")
    def test_reset_all_metrics(self, metrics):
        """A reset removes the values and keeps the descriptions."""
        metrics.record_compression_ratio(7.5, "BALANCED")
        metrics.set_active_documents(42)
        assert "42.0" in metrics.generate_metrics_text()

        metrics.reset_all_metrics()

        text = metrics.generate_metrics_text()
        assert "# HELP" in text and "# TYPE" in text
        assert "42.0" not in text
        assert 'fidelity_level="BALANCED"' not in text


class TestEdgeCases:
    def test_extremely_large_compression_ratio(self, metrics):
        # The value is above the highest bucket.
        metrics.record_compression_ratio(1000.0, "EXTREME")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "compression_ratio" in text
            assert 'le="+Inf"' in text

    def test_zero_compression_ratio(self, metrics):
        metrics.record_compression_ratio(0.0, "LOW")

        if PROMETHEUS_AVAILABLE:
            text = metrics.generate_metrics_text()
            assert "compression_ratio" in text
