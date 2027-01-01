"""Every tool call must appear in the metrics, including the calls that fail."""

from __future__ import annotations

import asyncio
import json

import pytest
from mcp.types import CallToolRequest, CallToolRequestParams

from src.metrics import MetricsCollector, NoOpMetricsCollector, get_metrics


@pytest.fixture
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("GOTCONTEXT_DATA_DIR", str(tmp_path))
    MetricsCollector.reset_singleton()
    from src.server import SemanticModulatorServer

    yield SemanticModulatorServer()
    MetricsCollector.reset_singleton()


def call(server, name, **arguments):
    handler = server.server.request_handlers[CallToolRequest]
    request = CallToolRequest(
        method="tools/call", params=CallToolRequestParams(name=name, arguments=arguments)
    )
    return asyncio.run(handler(request)).root


def value(name, **labels):
    return get_metrics().registry.get_sample_value(name, labels)


def test_successful_and_failed_calls_are_counted(server):
    assert not call(server, "get_compression_presets").isError
    assert call(server, "read_skeleton", file_id="missing").isError

    assert value("tool_calls_total", tool="get_compression_presets", status="success") == 1
    assert value("tool_calls_total", tool="read_skeleton", status="failure") == 1
    assert value("tool_call_duration_seconds_count", tool="read_skeleton") == 1


def test_names_of_unknown_tools_do_not_create_series(server):
    for number in range(3):
        assert call(server, f"unknown_{number}").isError
    assert value("tool_calls_total", tool="unknown", status="failure") == 3
    assert "unknown_1" not in get_metrics().generate_metrics_text()


def test_active_documents_follow_deletions(server):
    ingested = call(server, "ingest_context", file_id="doc", text="First part.\n\nSecond part.")
    assert not ingested.isError, ingested
    assert value("active_documents") == 1
    deleted = call(server, "delete_document", file_id="doc", confirm=True)
    assert not deleted.isError, deleted
    assert value("active_documents") == 0


def test_a_server_without_the_metrics_library_still_answers(server, monkeypatch):
    monkeypatch.setattr(MetricsCollector, "_instance", NoOpMetricsCollector())
    result = call(server, "get_compression_presets")
    assert not result.isError
    assert json.loads(result.content[0].text)


def test_disabled_collector_accepts_every_recording():
    disabled = NoOpMetricsCollector()
    disabled.record_tool_call("ingest_context", 0.1, failed=False)
    disabled.record_provider_cache_telemetry({"provider": "anthropic"})
    disabled.track_active_documents(int)


def test_failed_calls_are_logged_with_the_type_of_the_error(server, caplog):
    call(server, "read_skeleton", file_id="missing")
    (entry,) = [record for record in caplog.records if record.message == "tool_handler_error"]
    assert entry._context["tool_name"] == "read_skeleton"
    assert entry._context["error_type"] == entry.exc_info[0].__name__ != "str"
