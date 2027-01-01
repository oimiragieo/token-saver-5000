"""``fetch_url`` resolves DNS names outside the event loop.

``socket.getaddrinfo`` blocks. A slow name server would stop all other requests of the process
if the call ran on the event loop.
"""

import asyncio
import time

import httpx
import pytest

import src.url_fetcher as uf


@pytest.mark.asyncio
async def test_dns_resolution_does_not_block_event_loop(monkeypatch):
    # Simulate a slow authoritative nameserver: the sync resolver sleeps 0.5s.
    def _slow_resolve(host):
        time.sleep(0.5)
        return {"93.184.216.34"}  # a public IP so the SSRF check passes

    monkeypatch.setattr(uf, "_resolve_and_check_host", _slow_resolve)
    monkeypatch.setattr(uf, "_check_dns_rebinding", lambda host, ips: None)
    monkeypatch.setattr(uf, "_pin_request", lambda url, host, ips: (url, None, None))

    ticks = 0

    async def _ticker():
        nonlocal ticks
        for _ in range(60):
            await asyncio.sleep(0.01)
            ticks += 1

    def _handler(request):
        return httpx.Response(200, headers={"content-type": "text/plain"}, text="ok")

    transport = httpx.MockTransport(_handler)

    ticker = asyncio.create_task(_ticker())
    # _slow_resolve takes about 0.5 s. The ticker continues only if it runs outside the loop.
    body = await uf.fetch_url("https://example.com/x", _transport=transport, _skip_dns=False)
    assert body == "ok"
    assert ticks >= 25, f"event loop was stalled during DNS resolution (ticks={ticks})"
    ticker.cancel()
