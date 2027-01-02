"""Exceptions for timeouts, circuit breakers, retries and rate limits.

All of them are subclasses of ``ReliabilityError``.
"""


class ReliabilityError(Exception):
    """Base class of the exceptions in this module."""

    pass


class OperationTimeoutError(ReliabilityError):
    """Raised when an operation takes longer than its timeout in seconds."""

    def __init__(self, operation: str, timeout: float):
        self.operation = operation
        self.timeout = timeout
        super().__init__(f"{operation} exceeded {timeout}s timeout")


class CircuitBreakerOpenError(ReliabilityError):
    """Raised when a circuit breaker rejects a call because the component failed too often."""

    def __init__(self, component: str, failure_count: int | None = None):
        self.component = component
        self.failure_count = failure_count
        message = f"Circuit breaker for {component} is OPEN"
        if failure_count:
            message += f" ({failure_count} consecutive failures)"
        super().__init__(message)


class RetryExhaustedError(ReliabilityError):
    """Raised when an operation still fails after the last retry."""

    def __init__(
        self, operation: str, max_retries: int, last_exception: BaseException | None = None
    ):
        self.operation = operation
        self.max_retries = max_retries
        self.last_exception = last_exception
        message = f"{operation} failed after {max_retries} retries"
        if last_exception:
            message += f": {type(last_exception).__name__}: {last_exception}"
        super().__init__(message)


class RateLimitExceededError(ReliabilityError):
    """Raised when an operation is called more often than its rate limit allows.

    ``rate`` is the limit in requests per second and ``wait_time`` the time in seconds until the
    next request is possible.
    """

    def __init__(self, operation: str, rate: float, wait_time: float | None = None):
        self.operation = operation
        self.rate = rate
        self.wait_time = wait_time
        message = f"Rate limit exceeded for {operation} (limit: {rate} requests/sec)"
        if wait_time:
            message += f", retry in {wait_time:.1f}s"
        super().__init__(message)


class GracefulDegradationError(ReliabilityError):
    """Reports that a component uses its fallback, for example after a model failed to load."""

    def __init__(self, component: str, fallback: str, reason: str | None = None):
        self.component = component
        self.fallback = fallback
        self.reason = reason
        message = f"{component} degraded to {fallback}"
        if reason:
            message += f": {reason}"
        super().__init__(message)
