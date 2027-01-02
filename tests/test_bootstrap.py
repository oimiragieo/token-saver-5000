"""Contract of the functions that build the server."""

from __future__ import annotations

import importlib

import pytest


def test_bootstrap_create_server_returns_server_instance():
    bootstrap = importlib.import_module("src.semantic_modulator.app.bootstrap")
    server = bootstrap.create_server()
    assert server.__class__.__name__ == "SemanticModulatorServer"


@pytest.mark.asyncio
async def test_bootstrap_async_main_uses_lifespan_and_run():
    bootstrap = importlib.import_module("src.semantic_modulator.app.bootstrap")
    calls: list[str] = []

    class FakeServer:
        async def __aenter__(self):
            calls.append("enter")
            return self

        async def __aexit__(self, exc_type, exc_val, exc_tb):
            calls.append("exit")
            return False

        async def run(self):
            calls.append("run")

    await bootstrap.async_main(create_server_fn=lambda: FakeServer())
    assert calls == ["enter", "run", "exit"]


def test_bootstrap_main_delegates_to_run_function():
    bootstrap = importlib.import_module("src.semantic_modulator.app.bootstrap")
    captured = {"called": False}

    async def fake_async_main():
        return None

    def fake_run(coro):
        captured["called"] = True
        assert hasattr(coro, "__await__")
        coro.close()

    bootstrap.main(async_main_fn=fake_async_main, run_fn=fake_run)
    assert captured["called"] is True


def test_bootstrap_main_applies_the_trace_settings(monkeypatch):
    from src.observability import ObservabilityManager

    bootstrap = importlib.import_module("src.semantic_modulator.app.bootstrap")
    monkeypatch.setattr(ObservabilityManager, "_instance", None)
    monkeypatch.setenv("ENVIRONMENT", "staging")
    monkeypatch.setenv("OTEL_SAMPLING_RATE", "0.25")
    monkeypatch.setenv("OTEL_ENABLE_OTLP", "false")

    async def nothing():
        pass

    bootstrap.main(async_main_fn=nothing)
    manager = ObservabilityManager.get_observability()
    assert (manager.environment, manager.sampling_rate) == ("staging", 0.25)


@pytest.mark.asyncio
async def test_bootstrap_exports_the_last_traces_before_a_signal_ends_the_process(monkeypatch):
    """``os._exit`` skips the handlers that would otherwise export them."""
    from src.observability import ObservabilityManager

    bootstrap = importlib.import_module("src.semantic_modulator.app.bootstrap")
    calls: list[str] = []

    class FakeServer:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

    async def stopped(_server):
        return True

    monkeypatch.setattr(bootstrap, "_run_until_stopped", stopped)
    monkeypatch.setattr(ObservabilityManager, "shutdown", lambda self: calls.append("shutdown"))
    monkeypatch.setattr(bootstrap.os, "_exit", lambda code: calls.append(f"exit {code}"))

    await bootstrap.async_main(create_server_fn=FakeServer)
    assert calls == ["shutdown", "exit 0"]
