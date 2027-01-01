"""
Health checks for the HTTP server.

``HealthChecker`` has three checks: liveness (the process runs), readiness (the embedding model,
storage, cache and disk space are usable) and diagnostics (readiness, operation latencies, error
rates and resource usage).
"""

import logging
import os
import shutil
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Dict, List, Optional

from .data_dir import data_disk_path, data_path

logger = logging.getLogger(__name__)

try:
    import psutil

    PSUTIL_AVAILABLE = True
except ImportError:
    PSUTIL_AVAILABLE = False
    logger.debug("psutil is not installed. The diagnostics do not include memory usage.")


def _format_time(moment: datetime) -> str:
    """Return a UTC time in ISO 8601 format."""
    return moment.isoformat().replace("+00:00", "Z")


class HealthStatus(str, Enum):
    """Status of a component or of the server."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNHEALTHY = "unhealthy"


@dataclass
class ComponentHealth:
    """Result of the check of one component."""

    name: str
    status: HealthStatus
    message: str
    last_check: datetime
    details: Dict[str, Any] = field(default_factory=dict)


class HealthChecker:
    """
    Run the health checks and record operation metrics.

    Readiness and diagnostics results are reused for 10 seconds, because a check runs the
    embedding model and writes a file.
    """

    _instance: Optional["HealthChecker"] = None

    def __init__(self):
        """Start without recorded metrics or stored results."""
        self.cache_duration = timedelta(seconds=10)
        self._cached_readiness: Optional[Dict[str, Any]] = None
        self._cached_diagnostics: Optional[Dict[str, Any]] = None
        self._last_readiness_check: Optional[datetime] = None
        self._last_diagnostics_check: Optional[datetime] = None

        # Keyed by operation name
        self._operation_latencies: Dict[str, List[float]] = {}
        self._operation_errors: Dict[str, int] = {}
        self._operation_successes: Dict[str, int] = {}

        logger.debug("HealthChecker initialized with 10s cache duration")

    @classmethod
    def get_health(cls) -> "HealthChecker":
        """Return the instance that all callers share."""
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def check_liveness(self) -> Dict[str, Any]:
        """
        Return the status "healthy" and the current time, without checking any component.
        """
        return {
            "status": HealthStatus.HEALTHY.value,
            "timestamp": _format_time(datetime.now(timezone.utc)),
        }

    def check_readiness(self) -> Dict[str, Any]:
        """
        Check the embedding model, storage, cache and disk space.

        The overall status is "unhealthy" when one component is unhealthy, and "degraded" when
        one is degraded.

        Returns:
            Dict with overall status and component details
        """
        now = datetime.now(timezone.utc)
        if self._last_readiness_check and (now - self._last_readiness_check) < self.cache_duration:
            logger.debug("Returning cached readiness check")
            return self._cached_readiness

        logger.debug("Performing readiness checks")
        components = {
            "embedding_manager": self._check_embedding_manager(),
            "persistence": self._check_persistence(),
            "cache": self._check_cache(),
            "disk_space": self._check_disk_space(),
        }

        statuses = [comp.status for comp in components.values()]
        if all(s == HealthStatus.HEALTHY for s in statuses):
            overall_status = HealthStatus.HEALTHY
        elif any(s == HealthStatus.UNHEALTHY for s in statuses):
            overall_status = HealthStatus.UNHEALTHY
        else:
            overall_status = HealthStatus.DEGRADED

        result = {
            "status": overall_status.value,
            "timestamp": _format_time(now),
            "components": {
                name: {
                    "status": comp.status.value,
                    "message": comp.message,
                    "details": comp.details,
                }
                for name, comp in components.items()
            },
        }

        self._cached_readiness = result
        self._last_readiness_check = now

        logger.debug(f"Readiness check complete: {overall_status.value}")
        return result

    def get_diagnostics(self) -> Dict[str, Any]:
        """
        Return the readiness result with latencies, error rates and resource usage.

        Returns:
            Dict with the readiness result, ``performance`` and ``resources``
        """
        now = datetime.now(timezone.utc)
        if (
            self._last_diagnostics_check
            and (now - self._last_diagnostics_check) < self.cache_duration
        ):
            logger.debug("Returning cached diagnostics")
            return self._cached_diagnostics

        logger.debug("Performing diagnostics check")
        readiness = self.check_readiness()

        diagnostics = {
            **readiness,
            "performance": {
                "latencies": self._calculate_latency_percentiles(),
                "error_rates": self._calculate_error_rates(),
            },
            "resources": {
                "memory": self._get_memory_usage(),
                "disk": self._get_disk_usage(),
                "cache": self._get_cache_usage(),
            },
        }

        self._cached_diagnostics = diagnostics
        self._last_diagnostics_check = now

        logger.debug("Diagnostics check complete")
        return diagnostics

    def check_component(self, component_name: str) -> Optional[ComponentHealth]:
        """
        Check one component.

        Args:
            component_name: Name of component (embedding_manager, persistence, cache, disk_space)

        Returns:
            The result, or None for an unknown component
        """
        check_methods = {
            "embedding_manager": self._check_embedding_manager,
            "persistence": self._check_persistence,
            "cache": self._check_cache,
            "disk_space": self._check_disk_space,
        }

        check_method = check_methods.get(component_name)
        if check_method:
            return check_method()
        return None

    def record_operation_latency(self, operation: str, latency_seconds: float):
        """
        Record the duration of an operation. The last 1000 values per operation are kept.

        Args:
            operation: Operation name (e.g., "compress", "ingest", "expand")
            latency_seconds: Duration in seconds
        """
        if operation not in self._operation_latencies:
            self._operation_latencies[operation] = []
        self._operation_latencies[operation].append(latency_seconds)

        if len(self._operation_latencies[operation]) > 1000:
            self._operation_latencies[operation] = self._operation_latencies[operation][-1000:]

    def record_operation_success(self, operation: str):
        """Count a successful operation."""
        self._operation_successes[operation] = self._operation_successes.get(operation, 0) + 1

    def record_operation_error(self, operation: str):
        """Count a failed operation."""
        self._operation_errors[operation] = self._operation_errors.get(operation, 0) + 1

    def reset_metrics(self):
        """Delete all metrics and stored results."""
        self._operation_latencies.clear()
        self._operation_errors.clear()
        self._operation_successes.clear()
        self._cached_readiness = None
        self._cached_diagnostics = None
        self._last_readiness_check = None
        self._last_diagnostics_check = None
        logger.debug("Health metrics reset")

    def _check_embedding_manager(self) -> ComponentHealth:
        """Encode a short text to check the embedding model."""
        try:
            from src.embeddings import EmbeddingManager

            manager = EmbeddingManager()

            test_embedding = manager.encode("health check test", normalize=True)

            if test_embedding is not None and len(test_embedding) > 0:
                return ComponentHealth(
                    name="embedding_manager",
                    status=HealthStatus.HEALTHY,
                    message="The embedding model works",
                    last_check=datetime.now(timezone.utc),
                    details={"embedding_dim": len(test_embedding)},
                )
            else:
                return ComponentHealth(
                    name="embedding_manager",
                    status=HealthStatus.UNHEALTHY,
                    message="The embedding model returned no values",
                    last_check=datetime.now(timezone.utc),
                    details={},
                )
        except Exception as e:
            logger.warning(f"Embedding manager health check failed: {e}")
            return ComponentHealth(
                name="embedding_manager",
                status=HealthStatus.UNHEALTHY,
                message=f"Embedding model unavailable: {str(e)[:100]}",
                last_check=datetime.now(timezone.utc),
                details={"error": str(e)[:200]},
            )

    def _check_persistence(self) -> ComponentHealth:
        """Write, read and delete a small file in the data directory."""
        try:
            test_file = str(data_path("health_check.tmp"))
            os.makedirs(os.path.dirname(test_file), exist_ok=True)

            test_data = f"health_check_{time.time()}"
            with open(test_file, "w") as f:
                f.write(test_data)

            with open(test_file, "r") as f:
                read_data = f.read()

            os.remove(test_file)

            if read_data == test_data:
                return ComponentHealth(
                    name="persistence",
                    status=HealthStatus.HEALTHY,
                    message="The data directory is writable",
                    last_check=datetime.now(timezone.utc),
                    details={},
                )
            else:
                return ComponentHealth(
                    name="persistence",
                    status=HealthStatus.DEGRADED,
                    message="A test file in the data directory had unexpected content",
                    last_check=datetime.now(timezone.utc),
                    details={},
                )
        except Exception as e:
            logger.warning(f"Persistence health check failed: {e}")
            return ComponentHealth(
                name="persistence",
                status=HealthStatus.UNHEALTHY,
                message=f"The data directory is unavailable: {str(e)[:100]}",
                last_check=datetime.now(timezone.utc),
                details={"error": str(e)[:200]},
            )

    def _check_cache(self) -> ComponentHealth:
        """Report how full the embedding cache is. A full cache is degraded, not unhealthy."""
        usage = self._get_cache_usage()
        status = HealthStatus.HEALTHY
        if "error" in usage:
            status = HealthStatus.DEGRADED
            message = f"Cache unavailable: {usage['error']}"
            details = {"error": usage["error"]}
        elif usage.get("enabled") is False:
            message = "Embedding cache disabled"
            details = usage
        else:
            capacity = usage["capacity"]
            usage_ratio = usage["entries"] / capacity if capacity > 0 else 0
            message = "Cache operational"
            if usage_ratio >= 0.8:
                # A full cache still works. It removes the least recently used entries.
                status = HealthStatus.DEGRADED
                message = "Cache at capacity" if usage_ratio >= 1 else "Cache nearing capacity"
            details = {
                "entries": usage["entries"],
                "capacity": capacity,
                "usage_ratio": round(usage_ratio, 3),
                "hit_rate": usage["hit_rate"],
            }

        return ComponentHealth(
            name="cache",
            status=status,
            message=message,
            last_check=datetime.now(timezone.utc),
            details=details,
        )

    def _check_disk_space(self) -> ComponentHealth:
        """Check the free disk space for the data directory."""
        try:
            usage = shutil.disk_usage(data_disk_path())
            free_gb = usage.free / (1024**3)
            total_gb = usage.total / (1024**3)
            used_gb = usage.used / (1024**3)

            if free_gb > 1.0:
                status = HealthStatus.HEALTHY
                message = f"{free_gb:.2f}GB free"
            elif free_gb > 0.1:
                status = HealthStatus.DEGRADED
                message = f"Low disk space: {free_gb:.2f}GB free"
            else:
                status = HealthStatus.UNHEALTHY
                message = f"Critical disk space: {free_gb:.2f}GB free"

            return ComponentHealth(
                name="disk_space",
                status=status,
                message=message,
                last_check=datetime.now(timezone.utc),
                details={
                    "free_gb": round(free_gb, 2),
                    "used_gb": round(used_gb, 2),
                    "total_gb": round(total_gb, 2),
                },
            )
        except Exception as e:
            logger.warning(f"Disk space health check failed: {e}")
            return ComponentHealth(
                name="disk_space",
                status=HealthStatus.DEGRADED,
                message=f"Disk check failed: {str(e)[:100]}",
                last_check=datetime.now(timezone.utc),
                details={"error": str(e)[:200]},
            )

    def _calculate_latency_percentiles(self) -> Dict[str, Dict[str, float]]:
        """Return the p50, p95 and p99 latency of each operation in seconds."""
        percentiles = {}
        for operation, latencies in self._operation_latencies.items():
            if latencies:
                sorted_latencies = sorted(latencies)
                n = len(sorted_latencies)
                percentiles[operation] = {
                    "p50": round(sorted_latencies[int(n * 0.50)], 4),
                    "p95": round(sorted_latencies[int(n * 0.95)], 4),
                    "p99": round(sorted_latencies[int(n * 0.99)], 4),
                    "count": n,
                }
        return percentiles

    def _calculate_error_rates(self) -> Dict[str, Dict[str, Any]]:
        """Return the share of failed calls of each operation."""
        error_rates = {}

        all_operations = set(self._operation_errors.keys()) | set(self._operation_successes.keys())

        for operation in all_operations:
            errors = self._operation_errors.get(operation, 0)
            successes = self._operation_successes.get(operation, 0)
            total = errors + successes

            if total > 0:
                error_rate = errors / total
                error_rates[operation] = {
                    "errors": errors,
                    "successes": successes,
                    "total": total,
                    "error_rate": round(error_rate, 4),
                }

        return error_rates

    def _get_memory_usage(self) -> Dict[str, Any]:
        """Return the memory usage of this process."""
        if PSUTIL_AVAILABLE:
            try:
                process = psutil.Process()
                mem_info = process.memory_info()

                return {
                    "rss_mb": round(mem_info.rss / (1024**2), 2),
                    "vms_mb": round(mem_info.vms / (1024**2), 2),
                    "available": True,
                }
            except Exception as e:
                logger.warning(f"Memory usage check failed: {e}")
                return {"available": False, "error": str(e)[:100]}
        else:
            return {"available": False, "reason": "psutil not installed"}

    def _get_disk_usage(self) -> Dict[str, Any]:
        """Return the disk usage for the data directory."""
        try:
            usage = shutil.disk_usage(data_disk_path())
            return {
                "free_gb": round(usage.free / (1024**3), 2),
                "used_gb": round(usage.used / (1024**3), 2),
                "total_gb": round(usage.total / (1024**3), 2),
                "percent_used": round((usage.used / usage.total) * 100, 1),
            }
        except Exception as e:
            logger.warning(f"Disk usage check failed: {e}")
            return {"available": False, "error": str(e)[:100]}

    def _get_cache_usage(self) -> Dict[str, Any]:
        """Return the size and hit rate of the embedding cache."""
        try:
            from .embeddings import EmbeddingManager

            snapshot = EmbeddingManager().get_cache_stats()
            if not snapshot["cache_enabled"]:
                return {"available": False, "enabled": False}

            stats = snapshot["lru_cache"]
            return {
                "entries": stats["entries"],
                "capacity": stats["max_entries"],
                "hit_rate": round(stats["hit_rate"], 3),
                "hits": stats["hits"],
                "misses": stats["misses"],
            }
        except Exception as e:
            logger.warning(f"Cache usage check failed: {e}")
            return {"available": False, "error": str(e)[:100]}


def get_health() -> HealthChecker:
    """Return the health checker that all callers share."""
    return HealthChecker.get_health()
