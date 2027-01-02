"""Prometheus metrics of the server.

Most label values are checked against fixed sets, so that the number of time series stays limited.
Without the prometheus_client package, the collector records nothing.
"""

import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Optional

from .provider_profiles import get_provider_profile

try:
    from prometheus_client import Counter, Gauge, Histogram, CollectorRegistry, generate_latest

    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

logger = logging.getLogger(__name__)

ALLOWED_PROVIDERS = {"anthropic", "openai", "google", "unknown"}
ALLOWED_VALIDATION_STATUSES = {
    "validated",
    "validated_against_stale_expectation",
    "missing_expectation",
    "unvalidated",
}

# Allowed label values. A metric with another value is not recorded.
ALLOWED_FIDELITY_LEVELS = {"LOW", "BALANCED", "HIGH", "EXTREME", "NONE"}
ALLOWED_OPERATIONS = {
    "ingest",
    "compress",
    "expand",
    "batch_ingest",
    "refresh",
    "prompt_registry",
    "experiment_tracker",
}
ALLOWED_STATUSES = {"success", "failure"}

DEFAULT_COST_PER_MILLION = 3.0  # USD per million input tokens, for an unknown model


@dataclass
class TokenSavingsTelemetry:
    """Token counts and estimated input costs before and after one compression."""

    original_tokens: int
    compressed_tokens: int
    saved_tokens: int
    model: str
    cost_per_million: float
    cost_savings_usd: float
    savings_percent: float
    provider: str = "unknown"
    output_cost_per_million: float = 0.0
    estimated_original_cost_usd: float = 0.0
    estimated_compressed_cost_usd: float = 0.0

    def to_dict(self) -> dict:
        """Return the fields as a dictionary."""
        return asdict(self)


def compute_cost_savings(
    original_tokens: int,
    compressed_tokens: int,
    model: str | None = None,
) -> TokenSavingsTelemetry:
    """Estimate the input cost that compression saves.

    Args:
        original_tokens: Token count before compression
        compressed_tokens: Token count after compression
        model: Model identifier. Without a known model, DEFAULT_COST_PER_MILLION applies.
    """
    saved = original_tokens - compressed_tokens
    if model:
        try:
            profile = get_provider_profile(model)
            input_cost_per_million = profile.input_cost_per_million
            output_cost_per_million = profile.output_cost_per_million
            provider = profile.provider
        except ValueError:
            input_cost_per_million = DEFAULT_COST_PER_MILLION
            output_cost_per_million = 0.0
            provider = "unknown"
    else:
        input_cost_per_million = DEFAULT_COST_PER_MILLION
        output_cost_per_million = 0.0
        provider = "unknown"
    cost_savings = (saved / 1_000_000) * input_cost_per_million
    estimated_original_cost = (original_tokens / 1_000_000) * input_cost_per_million
    estimated_compressed_cost = (compressed_tokens / 1_000_000) * input_cost_per_million
    savings_pct = (saved / original_tokens * 100) if original_tokens > 0 else 0.0

    return TokenSavingsTelemetry(
        original_tokens=original_tokens,
        compressed_tokens=compressed_tokens,
        saved_tokens=saved,
        model=model or "default",
        cost_per_million=input_cost_per_million,
        cost_savings_usd=round(cost_savings, 6),
        savings_percent=round(savings_pct, 1),
        provider=provider,
        output_cost_per_million=output_cost_per_million,
        estimated_original_cost_usd=round(estimated_original_cost, 6),
        estimated_compressed_cost_usd=round(estimated_compressed_cost, 6),
    )


class MetricsCollector:
    """Record the metrics of the server. Use ``get_metrics()`` for the shared instance.

    Attributes:
        registry: Prometheus registry with all metrics
        compression_ratio: Histogram of compression ratios
        processing_latency: Histogram of operation durations
        documents_processed: Counter of processed documents
        cache_hit_ratio: Gauge of the cache hit ratio
        active_documents: Gauge of loaded documents
        errors_total: Counter of errors by type
        batch_size: Histogram of batch sizes
    """

    _instance: Optional["MetricsCollector"] = None

    def __init__(self):
        """Create the metrics in a new registry."""
        if not PROMETHEUS_AVAILABLE:
            logger.warning(
                "prometheus_client not installed. No metrics are collected. "
                "Install it with: pip install prometheus-client"
            )
            self._enabled = False
            return

        self._enabled = True
        self.registry = CollectorRegistry()

        self.compression_ratio = Histogram(
            "compression_ratio",
            "Compression ratio distribution (original_tokens / compressed_tokens)",
            labelnames=["fidelity_level"],
            buckets=[1, 2, 3, 5, 7, 10, 15, 20, 30, 50],
            registry=self.registry,
        )

        self.processing_latency = Histogram(
            "processing_latency_seconds",
            "Processing latency distribution in seconds",
            labelnames=["operation", "fidelity_level"],
            buckets=[0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10],
            registry=self.registry,
        )

        self.documents_processed = Counter(
            "documents_processed_total",
            "Total number of documents processed",
            labelnames=["operation", "fidelity_level", "status"],
            registry=self.registry,
        )

        self.tool_calls = Counter(
            "tool_calls_total",
            "Calls of MCP tools",
            labelnames=["tool", "status"],
            registry=self.registry,
        )
        self.tool_call_duration = Histogram(
            "tool_call_duration_seconds",
            "Duration of MCP tool calls in seconds",
            labelnames=["tool"],
            buckets=[0.01, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60],
            registry=self.registry,
        )

        self.cache_hit_ratio = Gauge(
            "cache_hit_ratio",
            "Current cache hit ratio (0.0 to 1.0)",
            registry=self.registry,
        )

        self.active_documents = Gauge(
            "active_documents",
            "Number of currently loaded documents",
            registry=self.registry,
        )

        self.errors_total = Counter(
            "errors_total",
            "Total number of errors encountered",
            labelnames=["error_type", "operation"],
            registry=self.registry,
        )

        self.batch_size = Histogram(
            "batch_size",
            "Batch processing size distribution",
            labelnames=["operation"],
            buckets=[1, 5, 10, 25, 50, 100, 250, 500],
            registry=self.registry,
        )

        self.provider_cache_observations = Counter(
            "provider_cache_observations_total",
            "Total provider cache telemetry observations",
            labelnames=["provider", "validation_status", "cache_hit"],
            registry=self.registry,
        )
        self.provider_cache_read_tokens = Counter(
            "provider_cache_read_tokens_total",
            "Provider cache-read tokens observed",
            labelnames=["provider"],
            registry=self.registry,
        )
        self.provider_cache_creation_tokens = Counter(
            "provider_cache_creation_tokens_total",
            "Provider cache-creation tokens observed",
            labelnames=["provider"],
            registry=self.registry,
        )
        self.provider_cache_savings_usd = Counter(
            "provider_cache_savings_usd_total",
            "Estimated provider cache savings in USD",
            labelnames=["provider"],
            registry=self.registry,
        )

        logger.info("MetricsCollector initialized with Prometheus metrics")

    @classmethod
    def get_metrics(cls) -> "MetricsCollector":
        """Return the instance that all callers share."""
        if cls._instance is None:
            if PROMETHEUS_AVAILABLE:
                cls._instance = MetricsCollector()
            else:
                cls._instance = NoOpMetricsCollector()
        return cls._instance

    @classmethod
    def reset_singleton(cls):
        """Forget the shared instance, so that the next call creates a new one. Used by tests."""
        cls._instance = None

    def _validate_fidelity(self, fidelity: str | None) -> bool:
        """Return whether the fidelity level is allowed. None is allowed."""
        if fidelity is None:
            return True

        if fidelity not in ALLOWED_FIDELITY_LEVELS:
            logger.warning(
                f"Invalid fidelity level '{fidelity}', must be one of {', '.join(sorted(ALLOWED_FIDELITY_LEVELS))}. "
                f"The metric was not recorded."
            )
            return False
        return True

    def _validate_operation(self, operation: str) -> bool:
        """Return whether the operation is allowed."""
        if operation not in ALLOWED_OPERATIONS:
            logger.warning(
                f"Invalid operation '{operation}', must be one of {', '.join(sorted(ALLOWED_OPERATIONS))}. "
                f"The metric was not recorded."
            )
            return False
        return True

    def _validate_status(self, status: str) -> bool:
        """Return whether the status is allowed."""
        if status not in ALLOWED_STATUSES:
            logger.warning(
                f"Invalid status '{status}', must be one of {', '.join(sorted(ALLOWED_STATUSES))}. "
                f"The metric was not recorded."
            )
            return False
        return True

    def _validate_provider(self, provider: str) -> bool:
        if provider not in ALLOWED_PROVIDERS:
            logger.warning(
                f"Invalid provider '{provider}', must be one of {', '.join(sorted(ALLOWED_PROVIDERS))}. "
                f"The metric was not recorded."
            )
            return False
        return True

    def _validate_validation_status(self, status: str) -> bool:
        if status not in ALLOWED_VALIDATION_STATUSES:
            logger.warning(
                f"Invalid validation status '{status}', must be one of {', '.join(sorted(ALLOWED_VALIDATION_STATUSES))}. "
                f"The metric was not recorded."
            )
            return False
        return True

    def record_compression_ratio(self, ratio: float, fidelity: str):
        """Record the compression ratio of a document.

        Args:
            ratio: original_tokens / compressed_tokens
            fidelity: One of ALLOWED_FIDELITY_LEVELS
        """
        if not self._enabled:
            return

        if not self._validate_fidelity(fidelity):
            return

        self.compression_ratio.labels(fidelity_level=fidelity).observe(ratio)

    def record_latency(self, operation: str, latency_seconds: float, fidelity: str | None = None):
        """Record the duration of an operation.

        Args:
            operation: One of ALLOWED_OPERATIONS
            latency_seconds: Duration in seconds
            fidelity: One of ALLOWED_FIDELITY_LEVELS, or None for "NONE"
        """
        if not self._enabled:
            return

        if not self._validate_operation(operation):
            return

        fidelity_label = fidelity if fidelity is not None else "NONE"

        if not self._validate_fidelity(fidelity_label):
            return

        self.processing_latency.labels(operation=operation, fidelity_level=fidelity_label).observe(
            latency_seconds
        )

    def increment_documents_processed(self, operation: str, fidelity: str, status: str = "success"):
        """Count a processed document.

        Args:
            operation: One of ALLOWED_OPERATIONS
            fidelity: One of ALLOWED_FIDELITY_LEVELS
            status: "success" or "failure"
        """
        if not self._enabled:
            return

        if not self._validate_operation(operation):
            return

        if not self._validate_fidelity(fidelity):
            return

        if not self._validate_status(status):
            return

        self.documents_processed.labels(
            operation=operation, fidelity_level=fidelity, status=status
        ).inc()

    def record_tool_call(self, tool: str, duration_seconds: float, *, failed: bool) -> None:
        """Count a call of an MCP tool. ``tool`` must be the name of a registered tool."""
        if not self._enabled:
            return
        self.tool_calls.labels(tool=tool, status="failure" if failed else "success").inc()
        self.tool_call_duration.labels(tool=tool).observe(duration_seconds)

    def set_cache_hit_ratio(self, ratio: float):
        """Set the cache hit ratio. Values outside 0.0 to 1.0 are limited to this range."""
        if not self._enabled:
            return

        ratio = max(0.0, min(1.0, ratio))
        self.cache_hit_ratio.set(ratio)

    def set_active_documents(self, count: int):
        """Set the number of loaded documents."""
        if not self._enabled:
            return

        self.active_documents.set(count)

    def track_active_documents(self, count: Callable[[], int]) -> None:
        """Ask ``count`` for the number of loaded documents whenever the metrics are read."""
        if self._enabled:
            self.active_documents.set_function(count)

    def increment_errors(self, error_type: str, operation: str):
        """Count an error.

        Args:
            error_type: Name of the exception class. It is not checked, so do not pass text with
                many possible values, such as file paths.
            operation: One of ALLOWED_OPERATIONS
        """
        if not self._enabled:
            return

        if not self._validate_operation(operation):
            return

        self.errors_total.labels(error_type=error_type, operation=operation).inc()

    def record_batch_size(self, size: int, operation: str = "batch_ingest"):
        """Record the number of documents in a batch.

        Args:
            size: Number of documents
            operation: One of ALLOWED_OPERATIONS
        """
        if not self._enabled:
            return

        if not self._validate_operation(operation):
            return

        self.batch_size.labels(operation=operation).observe(size)

    def record_provider_cache_telemetry(self, telemetry: dict):
        """Record the result of a cache telemetry check."""
        if not self._enabled:
            return
        provider = str(telemetry.get("provider") or "unknown")
        validation_status = str(telemetry.get("validation_status") or "unvalidated")
        cache_hit = "true" if bool(telemetry.get("cache_hit_detected", False)) else "false"
        if not self._validate_provider(provider):
            return
        if not self._validate_validation_status(validation_status):
            return

        self.provider_cache_observations.labels(
            provider=provider,
            validation_status=validation_status,
            cache_hit=cache_hit,
        ).inc()
        self.provider_cache_read_tokens.labels(provider=provider).inc(
            max(int(telemetry.get("cached_input_tokens") or 0), 0)
        )
        self.provider_cache_creation_tokens.labels(provider=provider).inc(
            max(int(telemetry.get("cache_creation_input_tokens") or 0), 0)
        )
        savings = float(telemetry.get("estimated_cache_savings_usd") or 0.0)
        if savings > 0:
            self.provider_cache_savings_usd.labels(provider=provider).inc(savings)

    def reset_all_metrics(self):
        """Replace all metrics with empty ones. Used by tests."""
        if not self._enabled:
            return

        MetricsCollector.__init__(self)
        logger.info("All metrics reset to initial state")

    def generate_metrics_text(self) -> str:
        """Return all metrics in the Prometheus text format."""
        if not self._enabled:
            return "# Prometheus metrics unavailable (prometheus_client not installed)\n"

        return generate_latest(self.registry).decode("utf-8")


class NoOpMetricsCollector(MetricsCollector):
    """Collector without prometheus_client. It records nothing."""

    def __init__(self):
        self._enabled = False

    @classmethod
    def get_metrics(cls) -> "NoOpMetricsCollector":
        """Return a new disabled collector."""
        return cls()


def get_metrics() -> MetricsCollector:
    """Return the collector that all callers share."""
    return MetricsCollector.get_metrics()
