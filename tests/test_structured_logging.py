"""Structured logging.

The tests cover the formatters, context in asynchronous code, trace identifiers, tracking of
operations, sampling of debug messages and the shared logger.
"""

import asyncio
import json
import logging
import os
import subprocess
import sys
import time
from io import StringIO
from unittest.mock import patch
import pytest
from src.structured_logging import (
    get_logger,
    configure_structlog,
    StructuredLogger,
    JSONFormatter,
    HumanFormatter,
    _operation_stack,
)


@pytest.fixture(autouse=True)
def reset_logger():
    """The logger is a singleton, so its state must be reset for each test."""
    StructuredLogger._initialized = False
    StructuredLogger._instance = None
    _operation_stack.set(())
    yield
    StructuredLogger._initialized = False
    StructuredLogger._instance = None
    _operation_stack.set(())


def get_logger_with_capture(format_type="json", log_level="INFO", debug_sample_rate=1.0):
    buffer = StringIO()
    handler = logging.StreamHandler(buffer)
    if format_type == "json":
        handler.setFormatter(JSONFormatter("test", "1.0.0", "test"))
    else:
        handler.setFormatter(HumanFormatter())

    configure_structlog(
        format=format_type,
        log_level=log_level,
        debug_sample_rate=debug_sample_rate,
    )

    logger = get_logger()
    logger.logger.handlers.clear()
    logger.logger.addHandler(handler)

    return logger, buffer


class TestBasicLogging:
    def test_logger_singleton(self):
        logger1 = get_logger("test1")
        logger2 = get_logger("test1")
        assert logger1 is logger2

    def test_logger_singleton_different_names(self):
        """The name is ignored after the first call."""
        logger1 = get_logger("logger1")
        logger2 = get_logger("logger2")
        assert logger1 is logger2

    def test_info_logging(self):
        logger, buffer = get_logger_with_capture()

        logger.info("Test message", doc_id="abc123", token_count=500)

        output = buffer.getvalue()
        assert "Test message" in output
        assert "abc123" in output
        assert "500" in output

    def test_warning_logging(self):
        logger, buffer = get_logger_with_capture()

        logger.warning("Warning message", reason="test_warning")

        output = buffer.getvalue()
        assert "Warning message" in output
        assert "test_warning" in output
        assert "WARNING" in output

    def test_error_logging(self):
        logger, buffer = get_logger_with_capture()

        try:
            raise ValueError("Test error")
        except ValueError as e:
            logger.error("Error occurred", error=e, doc_id="failed-doc")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["message"] == "Error occurred"
        assert data["level"] == "ERROR"
        assert data["doc_id"] == "failed-doc"
        assert data["error_type"] == "ValueError"
        assert data["error_message"] == "Test error"
        assert "exception" in data
        assert data["exception"]["type"] == "ValueError"

    def test_debug_logging(self):
        logger, buffer = get_logger_with_capture(log_level="DEBUG", debug_sample_rate=1.0)

        logger.debug("Debug message", detail="verbose")

        output = buffer.getvalue()
        assert "Debug message" in output
        assert "verbose" in output


class TestJSONFormatter:
    def test_json_formatter_output(self):
        formatter = JSONFormatter("test-service", "1.0.0", "production")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None,
        )
        record._context = {"doc_id": "abc123"}

        output = formatter.format(record)
        data = json.loads(output)

        assert "timestamp" in data
        assert "level" in data
        assert "message" in data
        assert data["message"] == "Test message"
        assert data["service"] == "test-service"
        assert data["version"] == "1.0.0"
        assert data["environment"] == "production"
        assert data["doc_id"] == "abc123"

    def test_json_formatter_timestamp(self):
        formatter = JSONFormatter("test", "1.0.0", "dev")
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test",
            args=(),
            exc_info=None,
        )

        output = formatter.format(record)
        data = json.loads(output)

        timestamp = data["timestamp"]
        assert "T" in timestamp
        assert timestamp.endswith("Z") or "+" in timestamp or "-" in timestamp[-6:]

    def test_json_formatter_exception(self):
        formatter = JSONFormatter("test", "1.0.0", "dev")

        try:
            raise ValueError("Test exception")
        except ValueError:
            import sys

            exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=1,
            msg="Error occurred",
            args=(),
            exc_info=exc_info,
        )

        output = formatter.format(record)
        data = json.loads(output)

        assert "exception" in data
        assert data["exception"]["type"] == "ValueError"
        assert data["exception"]["message"] == "Test exception"
        assert "traceback" in data["exception"]
        assert isinstance(data["exception"]["traceback"], list)


class TestHumanFormatter:
    def test_human_formatter_output(self):
        formatter = HumanFormatter()
        record = logging.LogRecord(
            name="test",
            level=logging.INFO,
            pathname="test.py",
            lineno=1,
            msg="Test message",
            args=(),
            exc_info=None,
        )
        record._context = {"doc_id": "abc123", "tokens": 500}

        output = formatter.format(record)

        assert "Test message" in output
        assert "INFO" in output
        assert "doc_id=abc123" in output
        assert "tokens=500" in output

    def test_human_formatter_colorization(self):
        record = logging.LogRecord("test", logging.ERROR, "test.py", 1, "Error", (), None)

        assert "\033[31m" in HumanFormatter().format(record)  # Red

    def test_human_formatter_exception(self):
        formatter = HumanFormatter()

        try:
            raise ValueError("Test error")
        except ValueError:
            import sys

            exc_info = sys.exc_info()

        record = logging.LogRecord(
            name="test",
            level=logging.ERROR,
            pathname="test.py",
            lineno=1,
            msg="Error",
            args=(),
            exc_info=exc_info,
        )

        output = formatter.format(record)

        assert "ValueError" in output
        assert "Test error" in output
        assert "Traceback" in output


class TestContextPropagation:
    def test_operation_context_manager(self):
        logger, buffer = get_logger_with_capture()

        with logger.operation("compress", doc_id="abc123", fidelity="BALANCED"):
            logger.info("Processing document")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["operation_name"] == "compress"
        assert data["doc_id"] == "abc123"
        assert data["fidelity"] == "BALANCED"
        assert "request_id" in data

    def test_operation_context_propagation(self):
        logger, buffer = get_logger_with_capture()

        with logger.operation("batch", batch_id="batch-123"):
            logger.info("Batch started")
            logger.info("Processing item", item_id="item-1")

        lines = buffer.getvalue().strip().split("\n")
        data1 = json.loads(lines[0])
        data2 = json.loads(lines[1])

        assert data1["batch_id"] == "batch-123"
        assert data2["batch_id"] == "batch-123"
        assert data2["item_id"] == "item-1"

    @pytest.mark.asyncio
    async def test_async_context_propagation(self):
        logger, buffer = get_logger_with_capture()

        async def task(doc_id):
            logger.info("Task running", doc_id=doc_id)

        with logger.operation("batch", batch_id="batch-123"):
            await asyncio.gather(task("doc1"), task("doc2"))

        lines = buffer.getvalue().strip().split("\n")

        for line in lines:
            data = json.loads(line)
            assert data["batch_id"] == "batch-123"
            assert data["operation_name"] == "batch"

    def test_nested_operations(self):
        logger, buffer = get_logger_with_capture()

        with logger.operation("outer", outer_id="123"):
            logger.info("Outer operation")
            with logger.operation("inner", inner_id="456"):
                logger.info("Inner operation")
            logger.info("Back to outer")

        lines = buffer.getvalue().strip().split("\n")
        data1 = json.loads(lines[0])
        data2 = json.loads(lines[1])
        data3 = json.loads(lines[2])

        assert data1["operation_name"] == "outer"
        assert data1["outer_id"] == "123"

        # The context of the inner operation is added to the outer one.
        assert data2["operation_name"] == "inner"
        assert data2["outer_id"] == "123"
        assert data2["inner_id"] == "456"

        assert data3["operation_name"] == "outer"
        assert data3["outer_id"] == "123"


class TestOpenTelemetryIntegration:
    def test_trace_context_extraction(self):
        """The trace context is a dictionary with or without OpenTelemetry."""
        logger = get_logger()
        trace_ctx = logger._get_trace_context()

        assert isinstance(trace_ctx, dict)

    def test_otel_unavailable_graceful(self):
        """Without OpenTelemetry or without an active span, the trace context is empty."""
        logger = get_logger()
        trace_ctx = logger._get_trace_context()

        assert trace_ctx == {}

    def test_trace_context_in_logs(self):
        # The entry is written also without a trace context.
        logger, buffer = get_logger_with_capture()

        logger.info("Test with trace")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["message"] == "Test with trace"
        assert data["level"] == "INFO"


class TestConfiguration:
    def test_configure_json_format(self):
        configure_structlog(format="json", log_level="INFO")

        logger = get_logger()
        assert logger.logger.level == logging.INFO

        handler = logger.logger.handlers[0]
        assert isinstance(handler.formatter, JSONFormatter)

    def test_configure_human_format(self):
        configure_structlog(format="human", log_level="DEBUG")

        logger = get_logger()
        assert logger.logger.level == logging.DEBUG

        handler = logger.logger.handlers[0]
        assert isinstance(handler.formatter, HumanFormatter)

    def test_configure_log_level(self):
        configure_structlog(log_level="WARNING")

        logger = get_logger()
        assert logger.logger.level == logging.WARNING

    def test_configure_environment_auto_detect(self):
        with patch.dict("os.environ", {"ENVIRONMENT": "staging"}):
            configure_structlog()

            logger = get_logger()
            assert logger.environment == "staging"

    def test_configure_debug_sample_rate(self):
        configure_structlog(debug_sample_rate=0.5)

        logger = get_logger()
        assert logger.debug_sample_rate == 0.5


class TestPerformance:
    def test_logging_performance(self):
        """An entry takes less than 10 ms on average."""
        logger, buffer = get_logger_with_capture()

        for _ in range(10):
            logger.info("Warmup", key="value")

        start = time.perf_counter()
        for i in range(100):
            logger.info("Test", iteration=i, key="value")
        elapsed = time.perf_counter() - start

        avg_time = elapsed / 100
        assert avg_time < 0.01  # 10 ms

    def test_debug_sampling(self):
        """A sample rate of 0 suppresses all debug messages."""
        logger, buffer = get_logger_with_capture(log_level="DEBUG", debug_sample_rate=0.0)

        for i in range(100):
            logger.debug("Debug message", iteration=i)

        output = buffer.getvalue()
        assert output == ""

    def test_debug_sampling_100_percent(self):
        """A sample rate of 1 writes all debug messages."""
        logger, buffer = get_logger_with_capture(log_level="DEBUG", debug_sample_rate=1.0)

        for i in range(10):
            logger.debug("Debug message", iteration=i)

        lines = buffer.getvalue().strip().split("\n")
        assert len(lines) == 10


class TestContextVariables:
    def test_operation_stack_cleanup(self):
        logger, buffer = get_logger_with_capture()

        assert logger._get_current_context() == {}

        with logger.operation("op1", key="value1"):
            context = logger._get_current_context()
            assert context["operation_name"] == "op1"
            assert context["key"] == "value1"

        context_after = logger._get_current_context()
        assert "operation_name" not in context_after
        assert "key" not in context_after


class TestErrorHandling:
    def test_critical_logging(self):
        logger, buffer = get_logger_with_capture()

        try:
            raise RuntimeError("Critical failure")
        except RuntimeError as e:
            logger.critical("System failure", error=e, component="core")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["level"] == "CRITICAL"
        assert data["message"] == "System failure"
        assert data["error_type"] == "RuntimeError"
        assert data["error_message"] == "Critical failure"
        assert data["component"] == "core"

    def test_error_without_exception(self):
        logger, buffer = get_logger_with_capture()

        logger.error("Error without exception", reason="test")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["level"] == "ERROR"
        assert data["message"] == "Error without exception"
        assert data["reason"] == "test"
        assert "error_type" not in data


class TestContextMerging:
    def test_context_priority_order(self):
        logger, buffer = get_logger_with_capture()

        with logger.operation("test", priority="low"):
            logger.info("Test", priority="high", extra="value")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["priority"] == "high"
        assert data["extra"] == "value"
        assert data["operation_name"] == "test"

    def test_nested_context_merging(self):
        logger, buffer = get_logger_with_capture()

        with logger.operation("outer", level_ctx=1, shared="outer"):
            with logger.operation("inner", level_ctx=2, shared="inner"):
                logger.info("Nested log")

        output = buffer.getvalue()
        data = json.loads(output)

        # The inner operation has priority.
        assert data["shared"] == "inner"
        assert data["level_ctx"] == 2
        assert data["operation_name"] == "inner"


class TestLogLevelFiltering:
    def test_info_level_filters_debug(self):
        logger, buffer = get_logger_with_capture(log_level="INFO", debug_sample_rate=1.0)

        logger.debug("Should not appear")
        logger.info("Should appear")

        output = buffer.getvalue()

        assert "Should not appear" not in output
        assert "Should appear" in output

    def test_warning_level_filters_info(self):
        logger, buffer = get_logger_with_capture(log_level="WARNING")

        logger.info("Should not appear")
        logger.warning("Should appear")

        output = buffer.getvalue()

        assert "Should not appear" not in output
        assert "Should appear" in output


class TestRequestIDGeneration:
    def test_request_id_auto_generated(self):
        logger, buffer = get_logger_with_capture()

        with logger.operation("test"):
            logger.info("Test log")

        output = buffer.getvalue()
        data = json.loads(output)

        assert "request_id" in data
        assert len(data["request_id"]) == 36  # Length of a UUID
        assert data["request_id"].count("-") == 4

    def test_request_id_custom(self):
        logger, buffer = get_logger_with_capture()

        with logger.operation("test", request_id="custom-123"):
            logger.info("Test log")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["request_id"] == "custom-123"


class TestEdgeCases:
    def test_logger_reinitialization(self):
        """A second call returns the initialized logger."""
        logger1 = get_logger()
        logger2 = get_logger()
        assert logger1 is logger2
        assert StructuredLogger._initialized is True

    def test_log_without_context(self):
        logger, buffer = get_logger_with_capture()

        logger.info("Simple log")

        output = buffer.getvalue()
        data = json.loads(output)

        assert data["message"] == "Simple log"
        assert data["level"] == "INFO"

    def test_info_level_enabled_check(self):
        logger, buffer = get_logger_with_capture(log_level="ERROR")

        logger.info("Should not appear")

        output = buffer.getvalue()
        assert output == ""

    def test_warning_level_enabled_check(self):
        logger, buffer = get_logger_with_capture(log_level="ERROR")

        logger.warning("Should not appear")

        output = buffer.getvalue()
        assert output == ""

    def test_error_level_enabled_check(self):
        logger, buffer = get_logger_with_capture(log_level="ERROR")

        logger.error("Should appear")

        output = buffer.getvalue()
        data = json.loads(output)
        assert data["message"] == "Should appear"


def test_records_of_other_loggers_are_json_without_secrets():
    """A subprocess is used, because the function changes the logging of the whole process."""
    token = "ghp_" + "a1B2" * 9
    code = (
        "import logging, warnings\n"
        "from src.structured_logging import configure_process_logs\n"
        "configure_process_logs()\n"
        f"logging.getLogger('library').warning('GET /?key=%s', '{token}')\n"
        "logging.getLogger('library').info('not important')\n"
        "warnings.warn('old function')\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    records = [json.loads(line) for line in run.stderr.splitlines()]

    assert [record["logger"] for record in records] == ["library", "py.warnings"]
    assert token not in run.stderr
    assert run.stdout == ""


@pytest.mark.parametrize("library", ["huggingface_hub", "transformers"])
@pytest.mark.parametrize("imported_first", [True, False])
def test_libraries_with_their_own_handler_write_only_json(library, imported_first):
    """These libraries add a handler for plain text to their logger when they are imported."""
    pytest.importorskip(library)
    token = "hf_" + "a1B2" * 9
    lines = [f"import {library}.utils.logging", "configure_process_logs()"]
    code = "\n".join(
        [
            "from src.structured_logging import configure_process_logs",
            *(lines if imported_first else reversed(lines)),
            f"logger = {library}.utils.logging.get_logger('{library}.module')",
            f"logger.warning('Request with {token}')",
        ]
    )
    env = {name: value for name, value in os.environ.items() if name != "CI"}
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env
    )
    (record,) = [json.loads(line) for line in run.stderr.splitlines()]
    assert record["logger"] == f"{library}.module"
    assert token not in run.stderr


def test_progress_bars_of_libraries_are_switched_off():
    pytest.importorskip("transformers")
    code = (
        "from src.structured_logging import configure_process_logs\n"
        "configure_process_logs()\n"
        "from transformers.utils.logging import is_progress_bar_enabled\n"
        "print(is_progress_bar_enabled())\n"
    )
    run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert run.stdout.strip() == "False"
