"""Basic behavior of the rate limiter."""

import pytest


class TestRateLimiter:
    @pytest.mark.asyncio
    async def test_acquire_basic(self):
        from src.rate_limiter import RateLimiter

        rl = RateLimiter(rate=100.0, capacity=10, name="test")
        await rl.acquire()

    @pytest.mark.asyncio
    async def test_acquire_non_blocking_insufficient(self):
        from src.rate_limiter import RateLimiter
        from src.error_types import RateLimitExceededError

        rl = RateLimiter(rate=0.001, capacity=1, name="test")
        await rl.acquire()  # uses the only token

        with pytest.raises(RateLimitExceededError):
            await rl.acquire(blocking=False)
