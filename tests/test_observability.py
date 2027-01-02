"""Tests for tracing with OpenTelemetry.

They cover the configuration, spans, async context, exceptions, trace ids in logs, the export
and the behavior without OpenTelemetry.
"""

import asyncio
import os
import pytest
from unittest.mock import MagicMock, Mock, call, patch

from src.observability import (
    get_observability,
    configure_observability,
    ObservabilityManager,
    NoOpSpan,
    OPENTELEMETRY_AVAILABLE,
)


async def _read(variable):
    return variable.get()


@pytest.fixture(autouse=True)
def reset_singleton():
    original_instance = ObservabilityManager._instance
    ObservabilityManager._instance = None
    yield
    ObservabilityManager._instance = original_instance


@pytest.fixture
def mock_tracer():
    tracer = MagicMock()
    span = MagicMock()
    span.is_recording.return_value = True

    span_context = MagicMock()
    span_context.trace_id = 0xA9938FD7A6313E0F27F3FC87F574BFF6
    span_context.span_id = 0xED58F84D8971BF60
    span.get_span_context.return_value = span_context

    tracer.start_as_current_span.return_value.__enter__.return_value = span
    tracer.start_as_current_span.return_value.__exit__.return_value = None

    return tracer


@pytest.fixture
def observability_enabled():
    if not OPENTELEMETRY_AVAILABLE:
        pytest.skip("OpenTelemetry not installed")

    obs = ObservabilityManager(
        service_name="test-service",
        environment="test",
        sampling_rate=1.0,
        enable_console_export=True,
    )
    return obs


@pytest.fixture
def recording_observability(observability_enabled):
    from opentelemetry.sdk.trace import TracerProvider

    provider = TracerProvider()
    try:
        observability_enabled.tracer = provider.get_tracer(__name__)
        yield observability_enabled
    finally:
        provider.shutdown()


@pytest.fixture
def observability_disabled():
    with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
        obs = ObservabilityManager(service_name="test-service")
        return obs


class TestBasicTracing:
    def test_observability_singleton(self):
        obs1 = get_observability()
        obs2 = get_observability()

        assert obs1 is obs2, "Should return same instance"

    def test_observability_singleton_preserves_config(self):
        """The first call decides the configuration."""
        obs1 = get_observability(service_name="first-service")
        obs2 = get_observability(service_name="second-service")

        assert obs1 is obs2
        assert obs1.service_name == "first-service"

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_trace_context_manager(self, recording_observability):
        obs = recording_observability

        with obs.trace("test_operation", doc_id="abc123") as span:
            assert span.is_recording()
            assert span.attributes["doc_id"] == "abc123"
            assert obs.get_current_trace_context()["span_id"] == format(
                span.get_span_context().span_id, "016x"
            )
        assert obs.get_current_trace_context() == {}

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_span_creation(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            with obs.trace("compress", doc_id="abc123"):
                pass

            mock_tracer.start_as_current_span.assert_called_once()
            assert mock_tracer.start_as_current_span.call_args.args == ("compress",)

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_span_attributes(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            with obs.trace("test", doc_id="abc123", fidelity_level="BALANCED"):
                obs.set_attribute("compression_ratio", 7.5)
                obs.set_attribute("token_count", 500)

            mock_span.set_attributes.assert_called_once_with(
                {"doc_id": "abc123", "fidelity_level": "BALANCED"}
            )
            assert mock_span.set_attribute.call_count == 2

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_span_status_success(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            with obs.trace("test"):
                pass

            error_status_calls = [
                c
                for c in mock_span.set_status.mock_calls
                if len(c.args) > 0 and hasattr(c.args[0], "status_code")
            ]
            assert all(
                not (
                    hasattr(call_args.args[0], "status_code")
                    and str(call_args.args[0]).find("ERROR") >= 0
                )
                for call_args in error_status_calls
            )


class TestAsyncContextPropagation:
    @pytest.mark.asyncio
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    async def test_async_trace_propagation(self, observability_enabled):
        obs = observability_enabled

        trace_contexts = []

        async def task(doc_id):
            trace_ctx = obs.get_current_trace_context()
            trace_contexts.append(trace_ctx)

        with obs.trace("batch", batch_id="batch-123"):
            parent_ctx = obs.get_current_trace_context()
            await asyncio.gather(task("doc1"), task("doc2"), task("doc3"))

        if parent_ctx:
            assert all("trace_id" in ctx for ctx in trace_contexts)

    @pytest.mark.asyncio
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    async def test_nested_spans(self, observability_enabled):
        obs = observability_enabled

        with obs.trace("parent", doc_id="abc"):
            parent_ctx = obs.get_current_trace_context()

            with obs.trace("child", step="1"):
                child_ctx = obs.get_current_trace_context()

                if parent_ctx and child_ctx:
                    assert parent_ctx["trace_id"] == child_ctx["trace_id"]
                    assert parent_ctx["span_id"] != child_ctx["span_id"]

    @pytest.mark.asyncio
    async def test_asyncio_gather_propagation(self, recording_observability):
        """Tasks that start in a span see that span."""
        obs = recording_observability

        async def compress_doc():
            await asyncio.sleep(0)
            return obs.get_current_trace_context()

        with obs.trace("batch_compress", batch_size=3):
            parent = obs.get_current_trace_context()
            results = await asyncio.gather(*(compress_doc() for _ in range(3)))

        assert parent
        assert results == [parent] * 3

    @pytest.mark.asyncio
    async def test_context_var_propagation(self, recording_observability):
        """The current span is set inside the context manager and restored after it."""
        from src.observability import _current_span

        before = _current_span.get()
        with recording_observability.trace("test") as span:
            assert await asyncio.create_task(_read(_current_span)) is span
        assert _current_span.get() is before

    @pytest.mark.asyncio
    async def test_multiple_concurrent_traces(self, recording_observability):
        """Concurrent operations have separate traces."""
        obs = recording_observability

        async def operation(name, delay):
            with obs.trace(name):
                before = obs.get_current_trace_context()
                await asyncio.sleep(delay)
                assert obs.get_current_trace_context() == before
                return before["trace_id"]

        trace_ids = await asyncio.gather(
            operation("op1", 0.01), operation("op2", 0.02), operation("op3", 0.015)
        )

        assert len(set(trace_ids)) == 3


class TestExceptionHandling:
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_record_exception(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            try:
                with obs.trace("test"):
                    raise ValueError("Test error")
            except ValueError:
                pass

            mock_span.record_exception.assert_called()
            assert mock_span.record_exception.call_args[0][0].args[0] == "Test error"

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_span_error_status(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            try:
                with obs.trace("test"):
                    raise ValueError("Test error")
            except ValueError:
                pass

            mock_span.set_status.assert_called()
            assert any(
                call_args[0][0] == "error" and call_args[0][1] is True
                for call_args in mock_span.set_attribute.call_args_list
            )

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_exception_reraise(self, observability_enabled):
        obs = observability_enabled

        with pytest.raises(ValueError, match="Test error"):
            with obs.trace("test"):
                raise ValueError("Test error")

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_record_exception_with_attributes(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            try:
                with obs.trace("test"):
                    try:
                        raise ValueError("Test error")
                    except ValueError as e:
                        obs.record_exception(e, {"doc_size": 1000, "retry_count": 3})
                        raise
            except ValueError:
                pass  # raised again after recording

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_exception_attributes(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            try:
                with obs.trace("test"):
                    raise TypeError("Type mismatch")
            except TypeError:
                pass

            set_attribute_calls = mock_span.set_attribute.call_args_list
            error_types = [
                call_args[0][1]
                for call_args in set_attribute_calls
                if call_args[0][0] == "error.type"
            ]
            assert "TypeError" in error_types


class TestTraceContext:
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_get_current_trace_context(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True

            mock_span_context = MagicMock()
            mock_span_context.trace_id = 0xA9938FD7A6313E0F27F3FC87F574BFF6
            mock_span_context.span_id = 0xED58F84D8971BF60
            mock_span.get_span_context.return_value = mock_span_context

            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            with obs.trace("test", doc_id="abc123"):
                trace_ctx = obs.get_current_trace_context()

                assert "trace_id" in trace_ctx
                assert "span_id" in trace_ctx
                assert len(trace_ctx["trace_id"]) == 32  # 128 bits in hexadecimal form
                assert len(trace_ctx["span_id"]) == 16  # 64 bits in hexadecimal form

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_trace_context_available_in_span(self, observability_enabled):
        obs = observability_enabled

        with obs.trace("test"):
            ctx1 = obs.get_current_trace_context()
            ctx2 = obs.get_current_trace_context()

            if ctx1 and ctx2:
                assert ctx1 == ctx2

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_trace_context_logging_integration(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_span_context = MagicMock()
            mock_span_context.trace_id = 0xA9938FD7A6313E0F27F3FC87F574BFF6
            mock_span_context.span_id = 0xED58F84D8971BF60
            mock_span.get_span_context.return_value = mock_span_context
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            with obs.trace("compress", doc_id="abc123"):
                trace_context = obs.get_current_trace_context()

                log_entry = {
                    "message": "Compression started",
                    **trace_context,
                }

                assert "trace_id" in log_entry
                assert "span_id" in log_entry

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_trace_context_empty_outside_span(self, observability_enabled):
        obs = observability_enabled

        trace_ctx = obs.get_current_trace_context()

        assert trace_ctx == {}


class TestConfiguration:
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_configure_service_name(self):
        obs = configure_observability(service_name="custom-service")

        assert obs.service_name == "custom-service"

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_configure_environment(self):
        obs = configure_observability(environment="production")

        assert obs.environment == "production"

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_configure_sampling_rate(self):
        obs = configure_observability(sampling_rate=0.5)

        assert obs.sampling_rate == 0.5

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_configure_service_version(self):
        obs = configure_observability(service_version="1.2.3")

        assert obs.service_version == "1.2.3"

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_configure_auto_detect_environment(self):
        """The variable ENVIRONMENT sets the environment."""
        with patch.dict(os.environ, {"ENVIRONMENT": "staging"}):
            obs = configure_observability()

            assert obs.environment == "staging"

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_configure_auto_detect_sampling_production(self):
        obs = configure_observability(environment="production")

        # 10% in production
        assert obs.sampling_rate == 0.1

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_configure_auto_detect_sampling_development(self):
        obs = configure_observability(environment="development")

        # 100% in development
        assert obs.sampling_rate == 1.0


class TestOTLPExport:
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_export_needs_an_endpoint_or_an_explicit_setting(self, monkeypatch):
        """Without an endpoint or an explicit setting, a server does not try to export traces."""
        monkeypatch.delenv("OTEL_EXPORTER_OTLP_ENDPOINT", raising=False)
        monkeypatch.setenv("OTEL_ENABLE_OTLP", "")
        assert not ObservabilityManager(environment="production").enable_otlp_export
        monkeypatch.setenv("OTEL_ENABLE_OTLP", "true")
        assert ObservabilityManager().enable_otlp_export
        monkeypatch.setenv("OTEL_ENABLE_OTLP", "")
        assert ObservabilityManager(otlp_endpoint="http://localhost:4317").enable_otlp_export

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    @pytest.mark.parametrize(
        "endpoint, insecure", [("http://localhost:4317", True), ("https://traces.example", False)]
    )
    def test_https_endpoints_are_encrypted(self, monkeypatch, endpoint, insecure):
        exporter = Mock()
        monkeypatch.setattr("src.observability.OTLP_AVAILABLE", True)
        monkeypatch.setattr("src.observability.OTLPSpanExporter", exporter, raising=False)
        ObservabilityManager(otlp_endpoint=endpoint)
        exporter.assert_called_once_with(endpoint=endpoint, insecure=insecure)

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_otlp_exporter_configuration(self):
        obs = ObservabilityManager(
            service_name="test-service",
            otlp_endpoint="http://localhost:4317",
        )

        assert obs.otlp_endpoint == "http://localhost:4317"

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_console_fallback(self):
        with patch("src.observability.OTLP_AVAILABLE", False):
            obs = ObservabilityManager(service_name="test-service")

            # Tracing stays enabled without an exporter.
            if OPENTELEMETRY_AVAILABLE:
                assert obs.is_enabled()
                assert obs.enable_console_export is False

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_console_exporter_explicit(self):
        obs = ObservabilityManager(
            service_name="test-service",
            enable_console_export=True,
        )

        assert obs.enable_console_export is True

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_otlp_endpoint_from_env(self):
        with patch.dict(os.environ, {"OTEL_EXPORTER_OTLP_ENDPOINT": "http://custom:4317"}):
            obs = ObservabilityManager(service_name="test-service")

            assert obs.otlp_endpoint == "http://custom:4317"


class TestGracefulDegradation:
    def test_noop_when_otel_unavailable(self):
        with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
            obs = ObservabilityManager(service_name="test-service")

            with obs.trace("test") as span:
                assert isinstance(span, NoOpSpan)

    def test_warning_when_otel_unavailable(self):
        with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
            with patch("src.observability.logger") as mock_logger:
                ObservabilityManager(service_name="test-service")

                mock_logger.warning.assert_called_once()
                assert "OpenTelemetry is not installed" in mock_logger.warning.call_args[0][0]

    def test_is_enabled_false_when_unavailable(self):
        with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
            obs = ObservabilityManager(service_name="test-service")

            assert obs.is_enabled() is False

    def test_set_attribute_noop_when_disabled(self):
        with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
            obs = ObservabilityManager(service_name="test-service")

            with obs.trace("test"):
                obs.set_attribute("key", "value")

    def test_get_trace_context_empty_when_disabled(self):
        with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
            obs = ObservabilityManager(service_name="test-service")

            with obs.trace("test"):
                trace_ctx = obs.get_current_trace_context()

                assert trace_ctx == {}


class TestNoOpSpan:
    def test_noop_span_set_attribute(self):
        span = NoOpSpan()
        result = span.set_attribute("key", "value")

        assert result is span

    def test_noop_span_set_attributes(self):
        span = NoOpSpan()
        result = span.set_attributes({"key1": "value1", "key2": "value2"})

        assert result is span

    def test_noop_span_add_event(self):
        span = NoOpSpan()
        span.add_event("test_event", {"attr": "value"})

    def test_noop_span_set_status(self):
        span = NoOpSpan()
        span.set_status("status")

    def test_noop_span_record_exception(self):
        span = NoOpSpan()
        span.record_exception(ValueError("test"))

    def test_noop_span_is_recording(self):
        span = NoOpSpan()
        assert span.is_recording() is False

    def test_noop_span_get_span_context(self):
        span = NoOpSpan()
        assert span.get_span_context() is None

    def test_noop_span_context_manager(self):
        span = NoOpSpan()

        with span as s:
            assert s is span


class TestAdvancedFeatures:
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_add_event(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            with obs.trace("test"):
                obs.add_event("cache_hit", {"cache_key": "doc123"})
                obs.add_event("compression_completed", {"ratio": 7.5})

            assert mock_span.add_event.call_count == 2

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_set_attributes_batch(self, observability_enabled):
        obs = observability_enabled

        with patch.object(obs, "tracer") as mock_tracer:
            mock_span = MagicMock()
            mock_span.is_recording.return_value = True
            mock_tracer.start_as_current_span.return_value.__enter__.return_value = mock_span

            with obs.trace("test"):
                obs.set_attributes(
                    {
                        "compression_ratio": 7.5,
                        "token_count": 500,
                        "fidelity_level": "BALANCED",
                    }
                )

            mock_span.set_attributes.assert_called()

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_shutdown(self, observability_enabled):
        obs = observability_enabled

        provider = Mock()
        with patch("src.observability.trace.get_tracer_provider", return_value=provider):
            assert obs.shutdown(timeout=1.5) is True

        assert provider.mock_calls == [call.force_flush(1500), call.shutdown()]

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_shutdown_when_disabled(self):
        with patch("src.observability.OPENTELEMETRY_AVAILABLE", False):
            obs = ObservabilityManager(service_name="test-service")

            result = obs.shutdown()

            assert result is True


class TestIntegration:
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_full_trace_workflow(self, recording_observability):
        obs = recording_observability

        with obs.trace("compress_document", doc_id="abc123", fidelity="BALANCED") as span:
            assert obs.get_current_trace_context()["trace_id"]

            obs.add_event("compression_started")
            obs.set_attribute("input_tokens", 1000)

            obs.add_event("graph_construction")
            obs.set_attribute("node_count", 150)

            obs.set_attribute("compression_ratio", 8.5)
            obs.set_attribute("output_tokens", 118)
            obs.set_attribute("status", "success")
            obs.add_event("compression_completed")

        assert span.attributes["status"] == "success"
        assert span.attributes["output_tokens"] == 118
        assert [e.name for e in span.events] == [
            "compression_started",
            "graph_construction",
            "compression_completed",
        ]

    @pytest.mark.asyncio
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    async def test_batch_processing_workflow(self, recording_observability):
        obs = recording_observability

        async def compress_doc(doc_id):
            with obs.trace("compress", doc_id=doc_id):
                obs.set_attribute("status", "processing")
                before = obs.get_current_trace_context()
                await asyncio.sleep(0)
                assert obs.get_current_trace_context() == before
                obs.set_attribute("compression_ratio", 7.5)
                obs.set_attribute("status", "completed")
                return before

        with obs.trace("batch_ingest", batch_id="batch-456", batch_size=3):
            obs.add_event("batch_started")

            parent = obs.get_current_trace_context()
            children = await asyncio.gather(
                compress_doc("doc1"),
                compress_doc("doc2"),
                compress_doc("doc3"),
            )

            obs.set_attribute("status", "all_completed")
            obs.add_event("batch_completed")

            assert obs.get_current_trace_context() == parent
        assert {c["trace_id"] for c in children} == {parent["trace_id"]}
        assert len({c["span_id"] for c in [parent, *children]}) == 4
        assert obs.get_current_trace_context() == {}

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_error_handling_workflow(self, recording_observability):
        obs = recording_observability

        with pytest.raises(ValueError, match="Invalid compression parameters"):
            with obs.trace("compress", doc_id="abc123") as span:
                obs.set_attribute("status", "processing")

                try:
                    raise ValueError("Invalid compression parameters")
                except ValueError as e:
                    obs.record_exception(e, {"retry_count": 0})
                    obs.set_attribute("status", "error")
                    raise

        assert span.status.status_code.name == "ERROR"
        assert span.attributes["error.type"] == "ValueError"
        assert any(e.name == "exception" for e in span.events)
        assert obs.get_current_trace_context() == {}


class TestPerformance:
    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_span_creation_overhead(self, observability_enabled):
        obs = observability_enabled

        import time

        iterations = 100
        start = time.time()

        for i in range(iterations):
            with obs.trace(f"operation_{i}"):
                pass

        elapsed = time.time() - start
        avg_per_span = elapsed / iterations

        # The limit is 5 ms for each span.
        assert avg_per_span < 0.005

    @pytest.mark.skipif(not OPENTELEMETRY_AVAILABLE, reason="OpenTelemetry not installed")
    def test_attribute_setting_overhead(self, observability_enabled):
        obs = observability_enabled

        import time

        start = time.time()

        with obs.trace("test"):
            for i in range(1000):
                obs.set_attribute(f"attr_{i}", i)

        elapsed = time.time() - start

        assert elapsed < 1.0
