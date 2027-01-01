"""Limit the rate of tool calls with token buckets.

A bucket holds up to ``capacity`` tokens and receives ``rate`` tokens per second. A call that finds
too few tokens waits for its turn.

Usage:
    from src.rate_limiter import RateLimiter, RATE_LIMITERS

    # Limiter of a tool handler
    await RATE_LIMITERS["ingest"].acquire()

    # Separate limiter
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
    """Token bucket that limits the rate of an operation.

    The bucket is full at the start, so up to ``capacity`` calls can run at once. The tasks of one
    event loop can share a limiter. It is not safe for several threads.
    """

    def __init__(
        self,
        rate: float,
        capacity: int,
        name: str = "unnamed",
    ):
        """Create a full bucket.

        Args:
            rate: Number of tokens that are added per second
            capacity: Maximum number of tokens in the bucket
            name: Name for log entries and errors
        """
        self.rate = rate
        self.capacity = capacity
        self.name = name

        self.tokens = float(capacity)
        self.last_update = time.monotonic()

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
        """Take tokens from the bucket and return True.

        Args:
            tokens: Number of tokens to take
            blocking: Whether to wait until enough tokens are available

        Raises:
            RateLimitExceededError: If not blocking and too few tokens are available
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
        """Return the settings, the available tokens and the statistics since the last reset.

        ``total_requests`` includes the rejected calls. Only calls with ``blocking=False`` can be
        rejected.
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
        """Fill the bucket and set the statistics to zero."""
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
        # A burst can contain as many calls as the rate allows in two seconds.
        limiters[name] = RateLimiter(rate=rate, capacity=max(1, round(rate * 2)), name=name)
    return limiters


RATE_LIMITERS: Dict[str, RateLimiter] = build_rate_limiters()


def get_rate_limiter(operation: str) -> RateLimiter:
    """Return the limiter of an operation.

    Args:
        operation: Key of ``RATE_LIMITERS``, such as "ingest" or "batch_ingest"

    Raises:
        KeyError: If the operation has no limiter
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
    """Replace the limiter of an operation with a full bucket.

    Args:
        operation: Key of ``RATE_LIMITERS``
        rate: Number of tokens that are added per second
        capacity: Maximum number of tokens in the bucket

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
