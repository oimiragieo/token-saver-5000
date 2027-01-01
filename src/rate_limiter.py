"""
Rate Limiting Infrastructure for Resource Protection

This module provides token bucket rate limiting to prevent resource exhaustion
from unbounded concurrent requests.

Architecture:
- Token bucket algorithm for smooth rate limiting
- Async-safe with asyncio locks
- Configurable rate and burst capacity
- Automatic token refill based on elapsed time

Best Practices:
1. Apply rate limiting to resource-intensive operations
2. Configure rate based on system capacity
3. Set burst capacity for handling traffic spikes
4. Monitor rate limit hits for capacity planning

Usage:
    from src.rate_limiter import RateLimiter, RATE_LIMITERS

    # Global rate limiter
    await RATE_LIMITERS["ingest"].acquire()

    # Custom rate limiter
    limiter = RateLimiter(rate=10.0, capacity=20)
    await limiter.acquire(tokens=5)
"""

import asyncio
import math
import os
import time
from typing import Any, Dict

from .error_types import RateLimitExceededError
from .structured_logging import get_logger

logger = get_logger(__name__)


class RateLimiter:
    """
    Token bucket rate limiter for API-style operations.

    Implements token bucket algorithm:
    - Tokens refill at constant rate
    - Requests consume tokens
    - Burst capacity allows temporary spikes
    - Blocks when tokens unavailable

    Example:
        limiter = RateLimiter(rate=10.0, capacity=20)
        await limiter.acquire()  # Acquire 1 token
        await limiter.acquire(tokens=5)  # Acquire 5 tokens
    """

    def __init__(
        self,
        rate: float,
        capacity: int,
        name: str = "unnamed",
    ):
        """
        Initialize token bucket rate limiter.

        Args:
            rate: Tokens per second (refill rate)
            capacity: Maximum bucket capacity (burst limit)
            name: Name for logging purposes
        """
        self.rate = rate  # Tokens per second
        self.capacity = capacity  # Bucket capacity
        self.name = name

        self.tokens = float(capacity)  # Start with full bucket
        self.last_update = time.monotonic()

        # Statistics
        self.total_requests = 0
        self.rejected_requests = 0
        self.total_wait_time = 0.0

        logger.info(
            "rate_limiter_initialized",
            name=name,
            rate=rate,
            capacity=capacity,
        )

    async def acquire(
        self,
        tokens: int = 1,
        blocking: bool = True,
    ) -> bool:
        """
        Acquire tokens from bucket.

        Args:
            tokens: Number of tokens to acquire
            blocking: If True, wait for tokens; if False, return immediately

        Returns:
            True if tokens acquired, False if not blocking and unavailable

        Raises:
            RateLimitExceededError: If non-blocking and tokens unavailable
        """
        # There is no await between reading and writing the state, so the tasks of the
        # event loop cannot interleave here.
        now = time.monotonic()
        self.tokens = min(self.capacity, self.tokens + (now - self.last_update) * self.rate)
        self.last_update = now
        self.total_requests += 1

        if self.tokens < tokens and not blocking:
            self.rejected_requests += 1
            logger.warning(
                "rate_limiter_rejected",
                name=self.name,
                tokens_requested=tokens,
                tokens_available=max(0.0, self.tokens),
            )
            raise RateLimitExceededError(
                operation=self.name,
                rate=self.rate,
            )

        # Take the tokens now. A negative balance belongs to callers that are still
        # waiting, so later callers wait for their own tokens as well.
        self.tokens -= tokens
        wait_time = max(0.0, -self.tokens / self.rate)
        if wait_time:
            self.total_wait_time += wait_time
            logger.debug(
                "rate_limiter_waiting",
                name=self.name,
                tokens=tokens,
                wait_time_seconds=wait_time,
            )
            try:
                await asyncio.sleep(wait_time)
            except asyncio.CancelledError:
                self.tokens += tokens
                raise

        logger.debug(
            "rate_limiter_acquired",
            name=self.name,
            tokens=tokens,
            remaining=max(0.0, self.tokens),
        )
        return True

    def get_stats(self) -> Dict[str, Any]:
        """
        Get rate limiter statistics.

        Returns:
            Dictionary with:
            - name: Rate limiter name
            - rate: Tokens per second
            - capacity: Bucket capacity
            - current_tokens: Current tokens available
            - total_requests: Total requests processed
            - rejected_requests: Requests rejected (non-blocking mode)
            - total_wait_time: Total time spent waiting
            - rejection_rate: Percentage of rejected requests
        """
        rejection_rate = (
            (self.rejected_requests / self.total_requests * 100) if self.total_requests > 0 else 0.0
        )

        return {
            "name": self.name,
            "rate": self.rate,
            "capacity": self.capacity,
            "current_tokens": round(max(0.0, self.tokens), 2),
            "total_requests": self.total_requests,
            "rejected_requests": self.rejected_requests,
            "total_wait_time_seconds": round(self.total_wait_time, 2),
            "rejection_rate_percent": round(rejection_rate, 2),
        }

    def reset(self) -> None:
        """Reset rate limiter to initial state."""
        self.tokens = float(self.capacity)
        self.last_update = time.monotonic()
        self.total_requests = 0
        self.rejected_requests = 0
        self.total_wait_time = 0.0
        logger.info("rate_limiter_reset", name=self.name)


def _configured_rate(variable: str, value: str) -> float:
    """Return a rate from the environment, or name the setting that is wrong."""
    try:
        rate = float(value)
    except ValueError:
        rate = math.nan
    if not (math.isfinite(rate) and rate > 0):
        raise ValueError(f"{variable} must be a number above 0, got {value!r}")
    return rate


def build_rate_limiters() -> Dict[str, RateLimiter]:
    """Create the limiters of the tool handlers from ``RATE_LIMIT_*``, in calls per second."""
    rates = {
        "ingest": ("RATE_LIMIT_INGEST", os.getenv("RATE_LIMIT_INGEST") or "10"),
        "batch_ingest": ("RATE_LIMIT_BATCH", os.getenv("RATE_LIMIT_BATCH") or "2"),
        "compression": ("RATE_LIMIT_COMPRESSION", os.getenv("RATE_LIMIT_COMPRESSION") or "5"),
    }
    limiters = {}
    for name, (variable, value) in rates.items():
        rate = _configured_rate(variable, value)
        # Two seconds' worth of calls may arrive at once.
        limiters[name] = RateLimiter(rate=rate, capacity=max(1, round(rate * 2)), name=name)
    return limiters


RATE_LIMITERS: Dict[str, RateLimiter] = build_rate_limiters()


def get_rate_limiter(operation: str) -> RateLimiter:
    """
    Get rate limiter for operation.

    Args:
        operation: Operation name (e.g., "ingest", "batch_ingest")

    Returns:
        RateLimiter instance

    Raises:
        KeyError: If operation not configured
    """
    if operation not in RATE_LIMITERS:
        logger.warning(
            "rate_limiter_not_configured",
            operation=operation,
            available=list(RATE_LIMITERS.keys()),
        )
        raise KeyError(f"Rate limiter not configured for operation: {operation}")

    return RATE_LIMITERS[operation]


def configure_rate_limiter(
    operation: str,
    rate: float,
    capacity: int,
) -> None:
    """
    Configure rate limiter for operation.

    Args:
        operation: Operation name
        rate: Tokens per second
        capacity: Bucket capacity

    Example:
        configure_rate_limiter("ingest", rate=20.0, capacity=40)
    """
    RATE_LIMITERS[operation] = RateLimiter(
        rate=rate,
        capacity=capacity,
        name=operation,
    )

    logger.info(
        "rate_limiter_configured",
        operation=operation,
        rate=rate,
        capacity=capacity,
    )
