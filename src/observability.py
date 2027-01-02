"""Tracing with OpenTelemetry.

Without the OpenTelemetry packages, or if their configuration fails, all functions of this module
work and record nothing.
"""

import contextvars
import logging
import os
from contextlib import contextmanager
from typing import Any, Optional
from collections.abc import Generator

from . import __version__

try:
    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider, sampling
    from opentelemetry.sdk.trace.export import (
        BatchSpanProcessor,
        ConsoleSpanExporter,
    )
    from opentelemetry.sdk.resources import Resource, SERVICE_NAME, SERVICE_VERSION
    from opentelemetry.trace import Status, StatusCode

    try:
        from opentelemetry.exporter.otlp.proto.grpc.trace_exporter import (
            OTLPSpanExporter,
        )

        OTLP_AVAILABLE = True
    except ImportError:
        OTLP_AVAILABLE = False

    OPENTELEMETRY_AVAILABLE = True
except ImportError:
    OPENTELEMETRY_AVAILABLE = False
    OTLP_AVAILABLE = False

logger = logging.getLogger(__name__)

# The current span of each asyncio task.
_current_span: contextvars.ContextVar = contextvars.ContextVar("current_span", default=None)


class NoOpSpan:
    """Span that records nothing. It is used when tracing is not available."""

    def set_attribute(self, key: str, value: Any) -> "NoOpSpan":
        """Return the span unchanged."""
        return self

    def set_attributes(self, attributes: dict[str, Any]) -> "NoOpSpan":
        """Return the span unchanged."""
        return self

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        """Ignore the event."""
        pass

    def set_status(self, status: Any) -> None:
        """Ignore the status."""
        pass

    def record_exception(
        self, exception: Exception, attributes: dict[str, Any] | None = None
    ) -> None:
        """Ignore the exception."""
        pass

    def is_recording(self) -> bool:
        """Return False."""
        return False

    def get_span_context(self) -> Any:
        """Return None."""
        return None

    def __enter__(self) -> "NoOpSpan":
        """Return the span."""
        return self

    def __exit__(self, *args) -> None:
        """Do nothing. Exceptions are not suppressed."""
        pass


class ObservabilityManager:
    """Creates spans and exports them with OpenTelemetry.

    Use ``get_observability`` for the shared instance. The current span is stored in a context
    variable, so each asyncio task has its own.
    """

    _instance: Optional["ObservabilityManager"] = None

    def __init__(
        self,
        service_name: str = "token-saver-5000",
        service_version: str | None = None,
        environment: str = "development",
        sampling_rate: float = 1.0,
        otlp_endpoint: str | None = None,
        enable_console_export: bool = False,
    ):
        """Configure the tracer provider, or log a warning if OpenTelemetry is not installed.

        Spans are exported over OTLP only if an endpoint is set by ``otlp_endpoint`` or
        ``OTEL_EXPORTER_OTLP_ENDPOINT``, or if ``OTEL_ENABLE_OTLP`` is true. A false
        ``OTEL_ENABLE_OTLP`` turns the export off.

        Args:
            service_name: Name of the service in the traces
            service_version: Version of the service. The default is the package version
            environment: Name of the deployment environment, for example "production"
            sampling_rate: Fraction of the traces that are recorded, from 0.0 to 1.0
            otlp_endpoint: URL of the OTLP gRPC endpoint. The default is http://localhost:4317
            enable_console_export: Write the spans to standard output as well
        """
        self.service_name = service_name
        self.service_version = service_version or __version__
        self.environment = environment
        self.sampling_rate = sampling_rate
        explicit_otlp_endpoint = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
        self.otlp_endpoint = explicit_otlp_endpoint or "http://localhost:4317"
        self.enable_console_export = enable_console_export
        otlp_env_flag = os.getenv("OTEL_ENABLE_OTLP")
        if otlp_env_flag:
            self.enable_otlp_export = otlp_env_flag.strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
        else:
            self.enable_otlp_export = bool(explicit_otlp_endpoint)

        self.tracer: Any = None
        if not OPENTELEMETRY_AVAILABLE:
            logger.warning(
                "OpenTelemetry is not installed. Tracing is disabled. Install it with: "
                "pip install opentelemetry-api opentelemetry-sdk opentelemetry-exporter-otlp"
            )
            self._enabled = False
            return

        try:
            self._configure_tracer()
            self._enabled = True
            logger.info(
                f"OpenTelemetry configured: service={service_name}, "
                f"version={self.service_version}, environment={environment}, "
                f"sampling_rate={sampling_rate}"
            )
        except Exception as e:
            logger.error(
                f"Could not configure OpenTelemetry. Tracing is disabled: {e}", exc_info=True
            )
            self.tracer = None
            self._enabled = False

    def _configure_tracer(self) -> None:
        """Create the tracer with the sampling rate and the selected exporters."""
        resource = Resource.create(
            {
                SERVICE_NAME: self.service_name,
                SERVICE_VERSION: self.service_version,
                "deployment.environment": self.environment,
                "telemetry.sdk.name": "opentelemetry",
                "telemetry.sdk.language": "python",
            }
        )

        sampler: sampling.Sampler
        if self.sampling_rate >= 1.0:
            sampler = sampling.ALWAYS_ON
        elif self.sampling_rate <= 0.0:
            sampler = sampling.ALWAYS_OFF
        else:
            sampler = sampling.TraceIdRatioBased(self.sampling_rate)

        provider = TracerProvider(resource=resource, sampler=sampler)

        if OTLP_AVAILABLE and self.enable_otlp_export:
            try:
                otlp_exporter = OTLPSpanExporter(
                    endpoint=self.otlp_endpoint,
                    insecure=not self.otlp_endpoint.startswith("https://"),
                )
                processor = BatchSpanProcessor(otlp_exporter)
                provider.add_span_processor(processor)
                logger.info(f"OTLP span exporter configured: {self.otlp_endpoint}")
            except Exception as e:
                logger.warning(
                    f"Could not configure the OTLP exporter. Traces are not exported: {e}"
                )

        # The batch processor writes in the background, possibly after standard output was closed,
        # so the console export is off by default.
        if self.enable_console_export:
            console_exporter = ConsoleSpanExporter()
            processor = BatchSpanProcessor(console_exporter)
            provider.add_span_processor(processor)
            logger.info("Console span exporter configured")

        trace.set_tracer_provider(provider)

        self.tracer = trace.get_tracer(
            instrumenting_module_name=__name__,
            instrumenting_library_version=self.service_version,
        )

    @classmethod
    def get_observability(cls, **kwargs) -> "ObservabilityManager":
        """Return the shared instance. ``kwargs`` are used only by the first call."""
        if cls._instance is None:
            cls._instance = cls(**kwargs)
        return cls._instance

    @contextmanager
    def trace(self, operation_name: str, **attributes) -> Generator[Any | None, None, None]:
        """Run the block in a new span that has the given attributes.

        An exception is recorded in the span and raised again. Without tracing, a ``NoOpSpan`` is
        returned.

        Example:
            with observe.trace("compress", doc_id="abc123", fidelity="BALANCED"):
                result = compress_document()
                observe.set_attribute("compression_ratio", 7.5)
        """
        if not self._enabled or not self.tracer:
            yield NoOpSpan()
            return

        # The handler below records exceptions. Without these options, OpenTelemetry does it as well.
        with self.tracer.start_as_current_span(
            operation_name, record_exception=False, set_status_on_exception=False
        ) as span:
            if attributes:
                span.set_attributes(attributes)

            token = _current_span.set(span)

            try:
                yield span
            except Exception as e:
                if span.is_recording():
                    span.set_status(Status(StatusCode.ERROR))
                    span.record_exception(e)
                    span.set_attribute("error", True)
                    span.set_attribute("error.type", type(e).__name__)
                    span.set_attribute("error.message", str(e))
                raise
            finally:
                _current_span.reset(token)

    def set_attribute(self, key: str, value: Any) -> None:
        """Set an attribute of the current span. Without a span, nothing happens.

        Args:
            key: Name of the attribute
            value: A string, number or boolean
        """
        if not self._enabled:
            return

        span = _current_span.get()
        if span and span.is_recording():
            span.set_attribute(key, value)

    def set_attributes(self, attributes: dict[str, Any]) -> None:
        """Set several attributes of the current span. Without a span, nothing happens."""
        if not self._enabled:
            return

        span = _current_span.get()
        if span and span.is_recording():
            span.set_attributes(attributes)

    def record_exception(
        self, exception: Exception, attributes: dict[str, Any] | None = None
    ) -> None:
        """Record an exception with its stack trace in the current span and set its status to ERROR.

        ``trace`` records exceptions that leave its block. Use this method for exceptions that the
        block handles itself.
        """
        if not self._enabled:
            return

        span = _current_span.get()
        if span and span.is_recording():
            span.set_status(Status(StatusCode.ERROR))

            span.record_exception(exception, attributes=attributes)

            span.set_attribute("error", True)
            span.set_attribute("error.type", type(exception).__name__)
            span.set_attribute("error.message", str(exception))

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        """Add an event to the current span. Without a span, nothing happens."""
        if not self._enabled:
            return

        span = _current_span.get()
        if span and span.is_recording():
            span.add_event(name, attributes=attributes)

    def record_cache_telemetry(self, telemetry: dict[str, Any]) -> None:
        """Add normalized cache telemetry to the current span as attributes and as an event."""
        if not self._enabled:
            return
        attributes = {f"llm.cache.{key}": value for key, value in telemetry.items()}
        self.set_attributes(attributes)
        self.add_event("provider_cache_telemetry", attributes=attributes)

    def get_current_trace_context(self) -> dict[str, str]:
        """Return the identifiers that connect a log message with the current trace.

        Returns:
            ``trace_id`` with 32 and ``span_id`` with 16 hexadecimal digits, or an empty dictionary
            if no span is recorded

        Example:
            logger.info("Compression started", **observe.get_current_trace_context())
        """
        if not self._enabled:
            return {}

        span = _current_span.get()
        if span and span.is_recording():
            span_context = span.get_span_context()
            return {
                "trace_id": format(span_context.trace_id, "032x"),
                "span_id": format(span_context.span_id, "016x"),
            }

        return {}

    def is_enabled(self) -> bool:
        """Tell whether OpenTelemetry is installed and was configured without an error."""
        return self._enabled

    def shutdown(self, timeout: float = 5.0) -> bool:
        """Export the remaining spans and stop the tracer provider.

        Args:
            timeout: Seconds to wait for the export of the remaining spans

        Returns:
            False if the shutdown failed
        """
        if not self._enabled:
            return True

        try:
            provider = trace.get_tracer_provider()
            if hasattr(provider, "force_flush") and hasattr(provider, "shutdown"):
                provider.force_flush(int(timeout * 1000))
                provider.shutdown()
                logger.info("OpenTelemetry shutdown completed")
                return True
        except Exception as e:
            logger.error(f"Could not shut down OpenTelemetry: {e}", exc_info=True)
            return False

        return True


def get_observability(**kwargs) -> ObservabilityManager:
    """Return the shared ``ObservabilityManager``. ``kwargs`` are used only by the first call."""
    return ObservabilityManager.get_observability(**kwargs)


def configure_observability(
    service_name: str = "token-saver-5000",
    service_version: str | None = None,
    environment: str | None = None,
    sampling_rate: float | None = None,
    otlp_endpoint: str | None = None,
    enable_console_export: bool = False,
) -> ObservabilityManager:
    """Configure tracing when the application starts and return the shared instance.

    A later call returns the same instance and ignores its arguments.

    Args:
        service_name: Name of the service in the traces
        service_version: Version of the service. The default is the package version
        environment: Name of the deployment environment. The default is ``ENVIRONMENT``, or
            "development"
        sampling_rate: Fraction of the traces that are recorded, from 0.0 to 1.0. The default is
            ``OTEL_SAMPLING_RATE``. Without this variable, it is 0.1 for the environment
            "production" and 1.0 otherwise
        otlp_endpoint: URL of the OTLP gRPC endpoint. The default is ``OTEL_EXPORTER_OTLP_ENDPOINT``
        enable_console_export: Write the spans to standard output as well
    """
    if environment is None:
        environment = os.getenv("ENVIRONMENT") or "development"

    if sampling_rate is None:
        sampling_rate_env = os.getenv("OTEL_SAMPLING_RATE")
        if sampling_rate_env:
            sampling_rate = float(sampling_rate_env)
        elif environment == "production":
            sampling_rate = 0.1
        else:
            sampling_rate = 1.0

    return ObservabilityManager.get_observability(
        service_name=service_name,
        service_version=service_version,
        environment=environment,
        sampling_rate=sampling_rate,
        otlp_endpoint=otlp_endpoint,
        enable_console_export=enable_console_export,
    )
