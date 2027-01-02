"""Structured logs as JSON or as text for people.

Fields of an operation are added to every log entry within it, also in asynchronous tasks. With
OpenTelemetry installed, entries also contain the trace and span identifiers. Secrets and private
fields are removed before an entry is written.

Example:
    logger = get_logger()
    with logger.operation("compress", doc_id="abc123"):
        logger.info("Compression completed", token_count=500)  # Also contains doc_id
"""

import contextvars
import importlib
import json
import logging
import os
import random
import sys
import traceback
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Optional
from collections.abc import Generator

from .constants import VERSION
from .redaction import redact_fields, redact_secrets

# Context variables, because asynchronous tasks inherit them.
_operation_stack: contextvars.ContextVar[tuple[dict[str, Any], ...]] = contextvars.ContextVar(
    "operation_stack", default=()
)


def _redact_context(context: dict[str, Any]) -> dict[str, Any]:
    """Remove private fields and credentials before a context is logged."""
    return redact_fields(context) if context else context


class JSONFormatter(logging.Formatter):
    """Write a log record with its context fields and its exception as one JSON object."""

    def __init__(self, service: str, version: str, environment: str):
        super().__init__()
        self.service = service
        self.version = version
        self.environment = environment

    def format(self, record: logging.LogRecord) -> str:
        """Return the record as JSON."""
        log_data: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "message": redact_secrets(record.getMessage()),
            "service": self.service,
            "version": self.version,
            "environment": self.environment,
            "logger": record.name,
        }

        if record.exc_info and record.exc_info[0]:
            log_data["exception"] = {
                "type": record.exc_info[0].__name__,
                "message": redact_secrets(str(record.exc_info[1])),
                "traceback": [
                    redact_secrets(line) for line in traceback.format_exception(*record.exc_info)
                ],
            }

        if hasattr(record, "_context"):
            log_data.update(redact_fields(record._context))

        return json.dumps(log_data, default=str)


class HumanFormatter(logging.Formatter):
    """Write a log record as colored text for a terminal."""

    # ANSI color codes
    COLORS = {
        "DEBUG": "\033[36m",  # Cyan
        "INFO": "\033[32m",  # Green
        "WARNING": "\033[33m",  # Yellow
        "ERROR": "\033[31m",  # Red
        "CRITICAL": "\033[35m",  # Magenta
        "RESET": "\033[0m",
    }

    def format(self, record: logging.LogRecord) -> str:
        """Return the record as text, with the time in the local time zone."""
        level_color = self.COLORS.get(record.levelname, "")
        reset = self.COLORS["RESET"]
        colored_level = f"{level_color}{record.levelname:8}{reset}"

        timestamp = datetime.fromtimestamp(record.created).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        parts = [f"{timestamp} {colored_level} {redact_secrets(record.getMessage())}"]

        if hasattr(record, "_context"):
            context = redact_fields(record._context)
            if context:
                context_str = " ".join(f"{k}={v}" for k, v in context.items())
                parts.append(f" [{context_str}]")

        if record.exc_info:
            exc_text = "".join(traceback.format_exception(*record.exc_info))
            parts.append(f"\n{redact_secrets(exc_text)}")

        return "".join(parts)


class StructuredLogger:
    """Logger that accepts context fields as keyword arguments.

    The process has one instance, which ``get_logger`` returns. DEBUG entries are sampled.
    """

    _instance: Optional["StructuredLogger"] = None
    _initialized: bool = False

    def __init__(
        self,
        name: str = "token-saver-5000",
        service: str = "token-saver-5000",
        version: str = VERSION,
        environment: str = "development",
        log_level: str = "INFO",
        format: str = "json",
        debug_sample_rate: float = 0.01,
    ):
        """Configure the logger. Later instances do nothing until ``configure_structlog`` resets it.

        Args:
            name: Logger name
            service: Service identifier
            version: Service version
            environment: Deployment environment (development/production)
            log_level: Minimum log level (DEBUG/INFO/WARNING/ERROR)
            format: Output format ("json" or "human")
            debug_sample_rate: Fraction of DEBUG logs to emit (0.0-1.0)
        """
        if StructuredLogger._initialized:
            return

        self.name = name
        self.service = service
        self.version = version
        self.environment = environment
        self.debug_sample_rate = debug_sample_rate

        self.logger = logging.getLogger(name)
        self.logger.setLevel(getattr(logging, log_level.upper()))
        self.logger.propagate = False

        self.logger.handlers.clear()

        # The stdio transport uses stdout for protocol messages, so logs go to stderr.
        handler = logging.StreamHandler(sys.stderr)
        formatter: logging.Formatter
        if format == "json":
            formatter = JSONFormatter(service, version, environment)
        else:
            formatter = HumanFormatter()
        handler.setFormatter(formatter)
        self.logger.addHandler(handler)

        StructuredLogger._initialized = True

    @classmethod
    def get_logger(
        cls,
        name: str = "token-saver-5000",
        **config,
    ) -> "StructuredLogger":
        """Return the logger of the process, and create it on the first call.

        Args:
            name: Logger name
            **config: Arguments of the constructor. They have an effect on the first call only.
        """
        if cls._instance is None:
            cls._instance = cls(name=name, **config)
        return cls._instance

    def _get_trace_context(self) -> dict[str, str]:
        """Return trace_id and span_id of the current span, or an empty dict without OpenTelemetry."""
        try:
            from opentelemetry import trace

            span = trace.get_current_span()
            if span and span.is_recording():
                span_context = span.get_span_context()
                return {
                    "trace_id": format(span_context.trace_id, "032x"),
                    "span_id": format(span_context.span_id, "016x"),
                }
        except Exception:
            # Without the tracing library, or if it fails, the entry is logged without these IDs.
            return {}

        return {}

    def _get_current_context(self) -> dict[str, Any]:
        """Return the fields of the surrounding operations. Inner operations override outer ones."""
        context = {}

        for operation in _operation_stack.get():
            context.update(operation)
        return context

    def _format_context(self, **context) -> dict[str, Any]:
        """Merge all context fields of a log entry and remove private data.

        The fields of the call override those of the operation, which override the trace fields.
        """
        merged = {}

        merged.update(self._get_trace_context())

        merged.update(self._get_current_context())

        merged.update(context)

        return _redact_context(merged)

    def _should_sample_debug(self) -> bool:
        """Return whether to write a DEBUG entry, at random according to ``debug_sample_rate``."""
        return random.random() < self.debug_sample_rate

    def debug(self, message: str, /, **context):
        """Log a DEBUG message. Only the fraction ``debug_sample_rate`` of the messages is written.

        Args:
            message: Log message
            **context: Additional context fields
        """
        if not self.logger.isEnabledFor(logging.DEBUG):
            return

        if not self._should_sample_debug():
            return

        ctx = self._format_context(**context)
        self.logger.debug(message, extra={"_context": ctx})

    def info(self, message: str, /, **context):
        """Log an INFO message.

        Args:
            message: Log message
            **context: Additional context fields
        """
        if not self.logger.isEnabledFor(logging.INFO):
            return

        ctx = self._format_context(**context)
        self.logger.info(message, extra={"_context": ctx})

    def warning(self, message: str, /, **context):
        """Log a WARNING message.

        Args:
            message: Log message
            **context: Additional context fields
        """
        if not self.logger.isEnabledFor(logging.WARNING):
            return

        ctx = self._format_context(**context)
        self.logger.warning(message, extra={"_context": ctx})

    def error(self, message: str, /, error: Exception | None = None, **context):
        """Log an ERROR message.

        Args:
            message: Log message
            error: Exception to log with its type, message and traceback
            **context: Additional context fields
        """
        if not self.logger.isEnabledFor(logging.ERROR):
            return

        caller_exc_info = context.pop("exc_info", None)
        ctx = self._format_context(**context)

        if error:
            ctx["error_type"] = type(error).__name__
            ctx["error_message"] = str(error)

        exc_info: Any = (
            (type(error), error, error.__traceback__)
            if (error and isinstance(error, BaseException))
            else caller_exc_info
        )
        self.logger.error(message, extra={"_context": ctx}, exc_info=exc_info)

    def critical(self, message: str, /, error: Exception | None = None, **context):
        """Log a CRITICAL message.

        Args:
            message: Log message
            error: Exception to log with its type, message and traceback
            **context: Additional context fields
        """
        caller_exc_info = context.pop("exc_info", None)
        ctx = self._format_context(**context)

        if error:
            ctx["error_type"] = type(error).__name__
            ctx["error_message"] = str(error)

        exc_info: Any = (
            (type(error), error, error.__traceback__)
            if (error and isinstance(error, BaseException))
            else caller_exc_info
        )
        self.logger.critical(message, extra={"_context": ctx}, exc_info=exc_info)

    @contextmanager
    def operation(self, operation_name: str, **context) -> Generator[None, None, None]:
        """Add the operation name, a request_id and the given fields to every entry in the block.

        Asynchronous tasks that start in the block inherit the fields.

        Args:
            operation_name: Name of the operation
            **context: Additional context fields. ``request_id`` is generated when missing.
        """
        op_context = {"operation_name": operation_name, **context}

        if "request_id" not in op_context:
            op_context["request_id"] = str(uuid.uuid4())

        token = _operation_stack.set((*_operation_stack.get(), op_context))

        try:
            yield
        finally:
            _operation_stack.reset(token)


def configure_process_logs() -> None:
    """Write the warnings of the modules and libraries as JSON and without secrets.

    Otherwise, Python writes the records of other loggers than ``get_logger`` as plain text. The
    server calls this function when it starts. If the root logger has a handler already, that handler
    receives the records. PyTorch keeps its own handlers, which write plain text.
    """
    handler = logging.StreamHandler(sys.stderr)
    environment = os.getenv("ENVIRONMENT") or "development"
    handler.setFormatter(JSONFormatter("token-saver-5000", VERSION, environment))
    logging.basicConfig(handlers=[handler], level=logging.WARNING)
    logging.captureWarnings(True)

    # The progress bars are not JSON. This setting has an effect on ``transformers`` only if it is
    # made before the import.
    try:
        from huggingface_hub.utils import disable_progress_bars
    except ImportError:
        pass
    else:
        disable_progress_bars()

    # These libraries add a handler for plain text when they are imported, which would bypass the
    # formatter above. They are imported here, because the embedding model needs them in any case.
    for library in ("huggingface_hub", "transformers"):
        try:
            importlib.import_module(f"{library}.utils.logging")
        except ImportError:
            continue
        library_logger = logging.getLogger(library)
        library_logger.handlers.clear()
        library_logger.propagate = True


def configure_structlog(
    log_level: str = "INFO",
    format: str = "json",
    service: str = "token-saver-5000",
    version: str = VERSION,
    environment: str | None = None,
    debug_sample_rate: float = 0.01,
):
    """Replace the logger of the process with a new configuration.

    Args:
        log_level: Minimum log level (DEBUG/INFO/WARNING/ERROR)
        format: Output format ("json" or "human")
        service: Service identifier
        version: Service version
        environment: Deployment environment, or None to read the ENVIRONMENT variable
        debug_sample_rate: Fraction of DEBUG logs to emit (0.0-1.0)
    """
    if environment is None:
        environment = os.getenv("ENVIRONMENT") or "development"

    StructuredLogger._initialized = False
    StructuredLogger._instance = None

    StructuredLogger.get_logger(
        service=service,
        version=version,
        environment=environment,
        log_level=log_level,
        format=format,
        debug_sample_rate=debug_sample_rate,
    )


def get_logger(name: str = "token-saver-5000") -> StructuredLogger:
    """Return the logger of the process. ``name`` has an effect on the first call only."""
    return StructuredLogger.get_logger(name=name)
