"""The configured rate holds for concurrent callers."""

import asyncio
import time

import pytest

from src import rate_limiter
from src.error_types import RateLimitExceededError
from src.rate_limiter import RateLimiter


def test_concurrent_calls_wait_for_their_own_token():
    async def run():
        limiter = RateLimiter(rate=50, capacity=5)
        finished = []

        async def call():
            await limiter.acquire()
            finished.append(time.monotonic())

        start = time.monotonic()
        await asyncio.gather(*(call() for _ in range(25)))
        return [moment - start for moment in finished]

    moments = asyncio.run(run())
    assert sum(moment < 0.015 for moment in moments) == 5
    # Twenty calls beyond the burst need twenty tokens at 50 a second.
    assert moments[-1] >= 0.38


def test_call_larger_than_the_burst_waits_and_completes():
    async def run():
        limiter = RateLimiter(rate=100, capacity=5)
        start = time.monotonic()
        await asyncio.wait_for(limiter.acquire(tokens=15), 2)
        return time.monotonic() - start

    assert asyncio.run(run()) >= 0.09


def test_non_blocking_call_is_refused_while_others_wait():
    async def run():
        limiter = RateLimiter(rate=20, capacity=1)
        await limiter.acquire()
        waiting = asyncio.create_task(limiter.acquire())
        await asyncio.sleep(0)
        with pytest.raises(RateLimitExceededError):
            await limiter.acquire(blocking=False)
        await waiting
        return limiter.get_stats()

    stats = asyncio.run(run())
    assert (stats["total_requests"], stats["rejected_requests"]) == (3, 1)


def test_cancelled_call_returns_its_token():
    async def run():
        limiter = RateLimiter(rate=1, capacity=1)
        await limiter.acquire()
        waiting = asyncio.create_task(limiter.acquire())
        await asyncio.sleep(0)
        waiting.cancel()
        await asyncio.gather(waiting, return_exceptions=True)
        return limiter.tokens

    assert asyncio.run(run()) >= 0


def test_wall_clock_changes_do_not_matter(monkeypatch):
    async def run():
        limiter = RateLimiter(rate=1, capacity=1)
        await limiter.acquire()
        monkeypatch.setattr(time, "time", lambda: 4e9)
        with pytest.raises(RateLimitExceededError):
            await limiter.acquire(blocking=False)

    asyncio.run(run())


def test_rates_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_INGEST", "40")
    limiters = rate_limiter.build_rate_limiters()
    assert (limiters["ingest"].rate, limiters["ingest"].capacity) == (40, 80)
    assert limiters["batch_ingest"].rate == 2
    assert limiters["compression"].rate == 5


@pytest.mark.parametrize("value", ["0", "-1", "fast", "nan"])
def test_invalid_rate_names_the_setting(monkeypatch, value):
    monkeypatch.setenv("RATE_LIMIT_BATCH", value)
    with pytest.raises(ValueError, match="RATE_LIMIT_BATCH"):
        rate_limiter.build_rate_limiters()
