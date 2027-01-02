"""Timeouts, circuit breakers and retries for asynchronous operations.

Usage:
    result = await TimeoutManager.with_timeout(load(), operation="embedding_generation")

    breaker = CircuitBreaker(failure_threshold=5, timeout=60.0)
    result = await breaker.call(function, argument)

    policy = RetryPolicy(max_retries=3, base_delay=1.0)
    result = await policy.execute(function, argument)
"""

import asyncio
import time
from typing import Any
from collections.abc import Callable

from .error_types import (
    CircuitBreakerOpenError,
    OperationTimeoutError,
    RetryExhaustedError,
)
from .structured_logging import get_logger

logger = get_logger(__name__)


class TimeoutManager:
    """Time limits for asynchronous operations, by type of operation."""

    # Time limits in seconds. "default" applies to operations that are not listed.
    TIMEOUT_CONFIG: dict[str, float] = {
        "embedding_generation": 30.0,
        "graph_construction": 60.0,
        "compression": 120.0,
        "persistence": 10.0,
        "file_sync": 5.0,
        "default": 30.0,
    }

    @staticmethod
    async def with_timeout(coro, operation: str, timeout: float | None = None) -> Any:
        """Wait for a coroutine and return its result. Cancel it at the time limit.

        Args:
            coro: Coroutine or other awaitable
            operation: Key of ``TIMEOUT_CONFIG``, also used in log entries and in the error
            timeout: Time limit in seconds that replaces the configured one

        Raises:
            OperationTimeoutError: If the operation exceeds the time limit
        """
        if timeout is None:
            timeout = TimeoutManager.TIMEOUT_CONFIG.get(
                operation, TimeoutManager.TIMEOUT_CONFIG["default"]
            )

        try:
            logger.debug(
                "timeout_started",
                operation=operation,
                timeout_seconds=timeout,
            )
            result = await asyncio.wait_for(coro, timeout=timeout)
            logger.debug("timeout_completed", operation=operation)
            return result

        except asyncio.TimeoutError as error:
            logger.error(
                "operation_timeout",
                operation=operation,
                timeout_seconds=timeout,
            )
            raise OperationTimeoutError(operation, timeout) from error

    @staticmethod
    def configure_timeout(operation: str, timeout: float) -> None:
        """Set the time limit in seconds for a type of operation in the whole process.

        Example:
            TimeoutManager.configure_timeout("embedding_generation", 45.0)
        """
        TimeoutManager.TIMEOUT_CONFIG[operation] = timeout
        logger.info(
            "timeout_configured",
            operation=operation,
            timeout_seconds=timeout,
        )


class CircuitBreaker:
    """Reject calls for some time after an operation failed repeatedly.

    States:
    - CLOSED: All calls run.
    - OPEN: All calls are rejected until ``timeout`` seconds have passed since the last failure.
    - HALF_OPEN: A limited number of calls run. A success closes the circuit, and a failure opens it
      again.
    """

    def __init__(
        self,
        failure_threshold: int = 5,
        timeout: float = 60.0,
        half_open_max_calls: int = 1,
    ):
        """Create a closed circuit breaker.

        Args:
            failure_threshold: Number of consecutive failures after which the circuit opens
            timeout: Seconds after the last failure until the state changes from OPEN to HALF_OPEN
            half_open_max_calls: Number of calls that run in the HALF_OPEN state
        """
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.half_open_max_calls = half_open_max_calls

        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: float | None = None
        self.state = "CLOSED"
        self.half_open_calls = 0

        logger.info(
            "circuit_breaker_initialized",
            failure_threshold=failure_threshold,
            timeout_seconds=timeout,
        )

    async def call(self, func: Callable, *args, **kwargs) -> Any:
        """Call an asynchronous function and return its result.

        An exception of the function counts as a failure and is raised again.

        Raises:
            CircuitBreakerOpenError: If the circuit is OPEN, or if it is HALF_OPEN and the limit of
                calls is reached
        """
        if self.state == "OPEN":
            if time.time() - (self.last_failure_time or 0.0) < self.timeout:
                logger.warning(
                    "circuit_breaker_blocked",
                    state="OPEN",
                    failure_count=self.failure_count,
                )
                raise CircuitBreakerOpenError(
                    component=func.__name__,
                    failure_count=self.failure_count,
                )

            self.state = "HALF_OPEN"
            self.half_open_calls = 0
            logger.info(
                "circuit_breaker_state_change",
                old_state="OPEN",
                new_state="HALF_OPEN",
            )

        if self.state == "HALF_OPEN":
            if self.half_open_calls >= self.half_open_max_calls:
                logger.warning(
                    "circuit_breaker_half_open_limit",
                    half_open_calls=self.half_open_calls,
                    limit=self.half_open_max_calls,
                )
                raise CircuitBreakerOpenError(
                    component=func.__name__,
                    failure_count=self.failure_count,
                )
            self.half_open_calls += 1

        try:
            result = await func(*args, **kwargs)

            self.failure_count = 0
            self.success_count += 1
            if self.state == "HALF_OPEN":
                self.state = "CLOSED"
                logger.info(
                    "circuit_breaker_state_change",
                    old_state="HALF_OPEN",
                    new_state="CLOSED",
                    reason="success_after_half_open",
                )

            return result

        except asyncio.CancelledError:
            # A cancelled call is neither a success nor a failure, so another trial call may run.
            if self.state == "HALF_OPEN":
                self.half_open_calls -= 1
            raise
        except Exception as e:
            self.failure_count += 1
            self.last_failure_time = time.time()

            if self.failure_count >= self.failure_threshold:
                if self.state != "OPEN":
                    self.state = "OPEN"
                    logger.error(
                        "circuit_breaker_state_change",
                        old_state="CLOSED/HALF_OPEN",
                        new_state="OPEN",
                        failure_count=self.failure_count,
                        threshold=self.failure_threshold,
                    )

            logger.error(
                "circuit_breaker_failure",
                state=self.state,
                failure_count=self.failure_count,
                error_type=type(e).__name__,
            )

            raise

    def get_state(self) -> dict[str, Any]:
        """Return the state, the counters and the Unix time of the last failure."""
        return {
            "state": self.state,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "last_failure_time": self.last_failure_time,
        }

    def reset(self) -> None:
        """Close the circuit and set the counters to zero."""
        self.state = "CLOSED"
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time = None
        logger.info("circuit_breaker_reset")


# Errors that RetryPolicy retries by default. OSError includes TimeoutError and ConnectionError.
# asyncio.TimeoutError is a separate class in Python 3.10.
TRANSIENT_ERRORS = (
    OSError,
    TimeoutError,
    asyncio.TimeoutError,
    ConnectionError,
)


class RetryPolicy:
    """Repeat an operation after a temporary error, with a longer delay after each attempt."""

    def __init__(
        self,
        max_retries: int = 3,
        base_delay: float = 1.0,
        max_delay: float = 60.0,
        backoff_factor: float = 2.0,
        retryable_exceptions: tuple[type, ...] | None = None,
    ):
        """Store the settings of the policy.

        Args:
            max_retries: Number of attempts after the first one
            base_delay: Delay before the first retry in seconds
            max_delay: Longest delay in seconds
            backoff_factor: Factor by which the delay grows after each retry
            retryable_exceptions: Exceptions that cause a retry (default: TRANSIENT_ERRORS)
        """
        self.max_retries = max_retries
        self.base_delay = base_delay
        self.max_delay = max_delay
        self.backoff_factor = backoff_factor
        self.retryable_exceptions: tuple[type[BaseException], ...] = (
            retryable_exceptions or TRANSIENT_ERRORS
        )

        logger.debug(
            "retry_policy_initialized",
            max_retries=max_retries,
            base_delay=base_delay,
            max_delay=max_delay,
            backoff_factor=backoff_factor,
        )

    async def execute(self, func: Callable, *args, **kwargs) -> Any:
        """Call an asynchronous function and return its result.

        An exception that is not in ``retryable_exceptions`` is raised without a retry.

        Raises:
            RetryExhaustedError: If the last attempt also fails
        """
        last_exception: BaseException | None = None

        for attempt in range(self.max_retries + 1):
            try:
                result = await func(*args, **kwargs)

                if attempt > 0:
                    logger.info(
                        "retry_success",
                        function=func.__name__,
                        attempt=attempt,
                        total_retries=self.max_retries,
                    )

                return result

            except self.retryable_exceptions as e:
                last_exception = e

                if attempt < self.max_retries:
                    delay = min(
                        self.base_delay * (self.backoff_factor**attempt),
                        self.max_delay,
                    )

                    logger.warning(
                        "retry_attempt",
                        function=func.__name__,
                        attempt=attempt,
                        max_retries=self.max_retries,
                        delay_seconds=delay,
                        error_type=type(e).__name__,
                        error_message=str(e),
                    )

                    await asyncio.sleep(delay)
                else:
                    logger.error(
                        "retry_exhausted",
                        function=func.__name__,
                        max_retries=self.max_retries,
                        error_type=type(e).__name__,
                        error_message=str(e),
                    )
                    raise RetryExhaustedError(
                        operation=func.__name__,
                        max_retries=self.max_retries,
                        last_exception=e,
                    ) from e

            except Exception as e:
                logger.error(
                    "non_retryable_error",
                    function=func.__name__,
                    error_type=type(e).__name__,
                    error_message=str(e),
                )
                raise

        # This line runs only when max_retries is negative.
        raise RetryExhaustedError(
            operation=func.__name__,
            max_retries=self.max_retries,
            last_exception=last_exception,
        )


# Retry policies by type of operation.
RETRY_POLICIES: dict[str, RetryPolicy] = {
    "embedding_generation": RetryPolicy(max_retries=2, base_delay=1.0),
    "persistence": RetryPolicy(max_retries=3, base_delay=0.5),
    "file_sync": RetryPolicy(max_retries=2, base_delay=1.0),
}
