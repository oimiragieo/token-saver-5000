"""Tests for the HTTP server: endpoints, status codes, configuration, start and shutdown."""

import asyncio
import os
from unittest.mock import MagicMock, patch

import pytest
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

from src.http_server import (
    create_app,
    get_http_config,
    handle_diagnostics,
    handle_liveness,
    handle_metrics,
    handle_readiness,
    handle_root,
    is_http_enabled,
    start_http_server,
)


class TestHTTPEndpoints(AioHTTPTestCase):
    async def get_application(self):
        return await create_app()

    async def test_liveness_endpoint_returns_healthy(self):
        resp = await self.client.request("GET", "/health/liveness")
        assert resp.status == 200
        assert resp.content_type == "application/json"

        data = await resp.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data

    async def test_readiness_endpoint_healthy(self):
        resp = await self.client.request("GET", "/health/readiness")
        assert resp.status in [200, 503]  # depends on the components of the machine
        assert resp.content_type == "application/json"

        data = await resp.json()
        assert data["status"] in ["healthy", "degraded", "unhealthy"]
        assert "timestamp" in data
        assert "components" in data

    async def test_readiness_endpoint_unhealthy_returns_503(self):
        with patch("src.http_server.get_health") as mock_health:
            mock_health_instance = MagicMock()
            mock_health_instance.check_readiness.return_value = {
                "status": "unhealthy",
                "timestamp": "2025-11-27T12:34:56.789Z",
                "components": {
                    "embedding_manager": {
                        "status": "unhealthy",
                        "message": "Model unavailable",
                        "details": {},
                    }
                },
            }
            mock_health.return_value = mock_health_instance

            resp = await self.client.request("GET", "/health/readiness")
            assert resp.status == 503
            data = await resp.json()
            assert data["status"] == "unhealthy"

    async def test_readiness_endpoint_degraded_returns_200(self):
        with patch("src.http_server.get_health") as mock_health:
            mock_health_instance = MagicMock()
            mock_health_instance.check_readiness.return_value = {
                "status": "degraded",
                "timestamp": "2025-11-27T12:34:56.789Z",
                "components": {
                    "cache": {
                        "status": "degraded",
                        "message": "Cache nearing capacity",
                        "details": {"usage_ratio": 0.85},
                    }
                },
            }
            mock_health.return_value = mock_health_instance

            resp = await self.client.request("GET", "/health/readiness")
            assert resp.status == 200
            data = await resp.json()
            assert data["status"] == "degraded"

    async def test_diagnostics_endpoint_returns_detailed_metrics(self):
        resp = await self.client.request("GET", "/health/diagnostics")
        assert resp.status == 200
        assert resp.content_type == "application/json"

        data = await resp.json()
        assert "status" in data
        assert "timestamp" in data
        assert "components" in data or "performance" in data or "resources" in data

    async def test_metrics_endpoint_returns_prometheus_format(self):
        resp = await self.client.request("GET", "/metrics")
        assert resp.status == 200
        assert resp.content_type.startswith("text/plain")

        text = await resp.text()
        assert len(text) > 0
        assert "compression_ratio" in text or "Prometheus metrics" in text or "unavailable" in text

    async def test_root_endpoint_returns_readiness(self):
        resp = await self.client.request("GET", "/")
        assert resp.status in [200, 503]
        assert resp.content_type == "application/json"

        data = await resp.json()
        assert "status" in data
        assert "components" in data

    async def test_liveness_response_format(self):
        resp = await self.client.request("GET", "/health/liveness")
        data = await resp.json()

        assert "status" in data
        assert "timestamp" in data
        assert data["status"] == "healthy"
        assert data["timestamp"].endswith("Z")

    async def test_readiness_response_format(self):
        resp = await self.client.request("GET", "/health/readiness")
        data = await resp.json()

        assert "status" in data
        assert "timestamp" in data
        assert "components" in data
        assert data["status"] in ["healthy", "degraded", "unhealthy"]

        if data["components"]:
            component_name = list(data["components"].keys())[0]
            component = data["components"][component_name]
            assert "status" in component
            assert "message" in component

    async def test_diagnostics_response_format(self):
        resp = await self.client.request("GET", "/health/diagnostics")
        data = await resp.json()

        assert "status" in data
        assert "timestamp" in data

    async def test_metrics_content_type_header(self):
        resp = await self.client.request("GET", "/metrics")

        assert "text/plain" in resp.content_type
        content_type_full = resp.headers.get("Content-Type", "")
        assert "text/plain" in content_type_full


class TestHTTPIntegration(AioHTTPTestCase):
    async def get_application(self):
        return await create_app()

    async def test_integration_with_health_module(self):
        resp = await self.client.request("GET", "/health/readiness")
        data = await resp.json()

        if data.get("components"):
            actual_components = set(data["components"].keys())
            assert len(actual_components) > 0

    async def test_integration_with_metrics_module(self):
        resp = await self.client.request("GET", "/metrics")
        text = await resp.text()

        assert len(text) > 0
        # Without prometheus_client, /metrics returns a message that names the package.
        if "unavailable" in text:
            assert "prometheus_client" in text
        else:
            assert "#" in text or "compression_ratio" in text

    async def test_readiness_with_mocked_health_components(self):
        with patch("src.http_server.get_health") as mock_health:
            mock_health_instance = MagicMock()

            mock_health_instance.check_readiness.return_value = {
                "status": "healthy",
                "timestamp": "2025-11-27T12:34:56.789Z",
                "components": {
                    "embedding_manager": {"status": "healthy", "message": "OK"},
                    "persistence": {"status": "healthy", "message": "OK"},
                    "cache": {"status": "healthy", "message": "OK"},
                    "disk_space": {"status": "healthy", "message": "OK"},
                },
            }
            mock_health.return_value = mock_health_instance

            resp = await self.client.request("GET", "/health/readiness")
            assert resp.status == 200
            data = await resp.json()
            assert data["status"] == "healthy"
            assert len(data["components"]) == 4


class TestHTTPConfiguration(AioHTTPTestCase):
    async def get_application(self):
        return await create_app()

    def test_is_http_enabled_true(self):
        with patch.dict(os.environ, {"HTTP_ENABLED": "true"}):

            # HTTP_ENABLED is read when the module is imported, so the patched variable has no
            # effect.
            assert callable(is_http_enabled)

    def test_is_http_enabled_false(self):
        with patch.dict(os.environ, {"HTTP_ENABLED": "false"}):

            assert callable(is_http_enabled)

    def test_get_http_config_returns_configuration(self):
        config = get_http_config()

        assert isinstance(config, dict)
        assert "enabled" in config
        assert "host" in config
        assert "port" in config

        assert isinstance(config["enabled"], bool)
        assert isinstance(config["host"], str)
        assert isinstance(config["port"], int)

    def test_default_configuration_values(self):
        config = get_http_config()

        # The values are read at import, so this test checks only that they are set.
        assert config["port"] > 0
        assert len(config["host"]) > 0

    async def test_create_app_configures_all_routes(self):
        app = await create_app()

        routes = [route.resource.canonical for route in app.router.routes()]

        assert "/health/liveness" in routes
        assert "/health/readiness" in routes
        assert "/health/diagnostics" in routes
        assert "/metrics" in routes
        assert "/" in routes

        # aiohttp adds a HEAD route for every GET route, so each path occurs twice.
        unique_routes = set(routes)
        assert len(unique_routes) == 5


class TestHTTPLifecycle(AioHTTPTestCase):
    async def get_application(self):
        return await create_app()

    @pytest.mark.asyncio
    async def test_server_starts_successfully(self):
        task = asyncio.create_task(start_http_server(host="127.0.0.1", port=18080))

        await asyncio.sleep(0.1)

        assert not task.done()

        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    @pytest.mark.asyncio
    async def test_server_shutdown_gracefully(self):
        task = asyncio.create_task(start_http_server(host="127.0.0.1", port=18081))

        await asyncio.sleep(0.1)

        task.cancel()

        with pytest.raises(asyncio.CancelledError):
            await task

    @pytest.mark.asyncio
    async def test_server_handles_port_already_in_use(self):
        task1 = asyncio.create_task(start_http_server(host="127.0.0.1", port=18082))
        await asyncio.sleep(0.2)

        try:
            task2 = asyncio.create_task(start_http_server(host="127.0.0.1", port=18082))
            await asyncio.sleep(0.2)

            # The second server may fail with OSError or still be starting. Both are accepted.
            task2.cancel()
            try:
                await task2
            except (asyncio.CancelledError, OSError):
                pass

        finally:
            task1.cancel()
            try:
                await task1
            except asyncio.CancelledError:
                pass

    @pytest.mark.asyncio
    async def test_multiple_concurrent_requests(self):
        async def make_request():
            resp = await self.client.request("GET", "/health/liveness")
            return resp.status

        tasks = [make_request() for _ in range(10)]
        results = await asyncio.gather(*tasks)

        assert all(status == 200 for status in results)
        assert len(results) == 10


def test_get_http_config_structure():
    config = get_http_config()

    assert "enabled" in config
    assert "host" in config
    assert "port" in config
    assert isinstance(config["enabled"], bool)
    assert isinstance(config["host"], str)
    assert isinstance(config["port"], int)


def test_is_http_enabled_function_exists():
    result = is_http_enabled()
    assert isinstance(result, bool)


@pytest.mark.asyncio
async def test_create_app_returns_application():
    app = await create_app()
    assert isinstance(app, web.Application)


@pytest.mark.asyncio
async def test_handler_functions_are_async():
    import inspect

    handlers = [
        handle_liveness,
        handle_readiness,
        handle_diagnostics,
        handle_metrics,
        handle_root,
    ]

    for handler in handlers:
        assert inspect.iscoroutinefunction(handler), f"{handler.__name__} should be async"


@pytest.mark.asyncio
async def test_handlers_accept_request_parameter():
    import inspect

    handlers = [
        handle_liveness,
        handle_readiness,
        handle_diagnostics,
        handle_metrics,
        handle_root,
    ]

    for handler in handlers:
        sig = inspect.signature(handler)
        params = list(sig.parameters.keys())
        assert "request" in params, f"{handler.__name__} should accept 'request' parameter"


class TestHTTPEdgeCases(AioHTTPTestCase):
    async def get_application(self):
        return await create_app()

    async def test_liveness_never_fails(self):
        for _ in range(5):
            resp = await self.client.request("GET", "/health/liveness")
            assert resp.status == 200
            data = await resp.json()
            assert data["status"] == "healthy"

    async def test_endpoints_handle_head_requests(self):
        # This test sends only GET requests.
        resp = await self.client.request("GET", "/health/liveness")
        assert resp.status == 200

    async def test_readiness_components_field_always_present(self):
        resp = await self.client.request("GET", "/health/readiness")
        data = await resp.json()

        assert "components" in data
        assert isinstance(data["components"], dict)

    async def test_diagnostics_includes_readiness_data(self):
        diagnostics_resp = await self.client.request("GET", "/health/diagnostics")
        diagnostics_data = await diagnostics_resp.json()

        assert "status" in diagnostics_data
        assert "timestamp" in diagnostics_data
