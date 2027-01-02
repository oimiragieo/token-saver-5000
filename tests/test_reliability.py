"""Timeouts, circuit breaker, retries and rate limits."""

import asyncio
import time

import pytest

from src.error_types import (
    CircuitBreakerOpenError,
    OperationTimeoutError,
    RateLimitExceededError,
    RetryExhaustedError,
)
from src.rate_limiter import RateLimiter, configure_rate_limiter, get_rate_limiter
from src.reliability import CircuitBreaker, RetryPolicy, TimeoutManager


@pytest.mark.asyncio
async def test_timeout_manager_successful_operation():
    async def fast_operation():
        await asyncio.sleep(0.1)
        return "success"

    result = await TimeoutManager.with_timeout(
        fast_operation(),
        operation="test",
        timeout=1.0,
    )

    assert result == "success"


@pytest.mark.asyncio
async def test_timeout_manager_timeout_exceeded():
    async def slow_operation():
        await asyncio.sleep(2.0)
        return "too slow"

    with pytest.raises(OperationTimeoutError) as exc_info:
        await TimeoutManager.with_timeout(
            slow_operation(),
            operation="test",
            timeout=0.5,
        )

    assert exc_info.value.operation == "test"
    assert exc_info.value.timeout == 0.5


@pytest.mark.asyncio
async def test_timeout_manager_configured_timeout():
    TimeoutManager.configure_timeout("custom_op", 0.3)

    async def operation():
        await asyncio.sleep(0.5)
        return "done"

    with pytest.raises(OperationTimeoutError) as exc_info:
        await TimeoutManager.with_timeout(operation(), operation="custom_op")

    assert exc_info.value.operation == "custom_op"
    assert exc_info.value.timeout == 0.3


@pytest.mark.asyncio
async def test_timeout_manager_explicit_timeout_override():
    TimeoutManager.configure_timeout("test_op", 10.0)

    async def operation():
        await asyncio.sleep(0.5)
        return "done"

    with pytest.raises(OperationTimeoutError):
        await TimeoutManager.with_timeout(
            operation(),
            operation="test_op",
            timeout=0.2,
        )


@pytest.mark.asyncio
async def test_circuit_breaker_closed_state():
    breaker = CircuitBreaker(failure_threshold=3, timeout=1.0)

    async def successful_operation():
        return "success"

    result = await breaker.call(successful_operation)
    assert result == "success"
    assert breaker.state == "CLOSED"
    assert breaker.failure_count == 0


@pytest.mark.asyncio
async def test_circuit_breaker_opens_after_threshold():
    breaker = CircuitBreaker(failure_threshold=3, timeout=1.0)

    call_count = 0

    async def failing_operation():
        nonlocal call_count
        call_count += 1
        raise RuntimeError("Service unavailable")

    for _i in range(3):
        with pytest.raises(RuntimeError):
            await breaker.call(failing_operation)

    assert breaker.state == "OPEN"
    assert breaker.failure_count == 3
    assert call_count == 3


@pytest.mark.asyncio
async def test_circuit_breaker_rejects_when_open():
    breaker = CircuitBreaker(failure_threshold=2, timeout=10.0)

    async def failing_operation():
        raise RuntimeError("Fail")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await breaker.call(failing_operation)

    with pytest.raises(CircuitBreakerOpenError) as exc_info:
        await breaker.call(failing_operation)

    assert "OPEN" in str(exc_info.value)


@pytest.mark.asyncio
async def test_circuit_breaker_half_open_after_timeout():
    breaker = CircuitBreaker(failure_threshold=2, timeout=0.5)

    async def failing_operation():
        raise RuntimeError("Fail")

    async def successful_operation():
        return "success"

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await breaker.call(failing_operation)

    assert breaker.state == "OPEN"

    await asyncio.sleep(0.6)

    result = await breaker.call(successful_operation)
    assert result == "success"
    assert breaker.state == "CLOSED"  # a successful call closes the circuit


@pytest.mark.asyncio
async def test_circuit_breaker_reopens_on_half_open_failure():
    breaker = CircuitBreaker(failure_threshold=2, timeout=0.3)

    async def failing_operation():
        raise RuntimeError("Still failing")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await breaker.call(failing_operation)

    # The breaker allows one call after its timeout of 0.3 seconds.
    await asyncio.sleep(0.4)

    with pytest.raises(RuntimeError):
        await breaker.call(failing_operation)

    assert breaker.state == "OPEN"


@pytest.mark.asyncio
async def test_circuit_breaker_reset():
    breaker = CircuitBreaker(failure_threshold=2)

    async def failing_operation():
        raise RuntimeError("Fail")

    for _ in range(2):
        with pytest.raises(RuntimeError):
            await breaker.call(failing_operation)

    assert breaker.state == "OPEN"

    breaker.reset()

    assert breaker.state == "CLOSED"
    assert breaker.failure_count == 0


@pytest.mark.asyncio
async def test_retry_policy_success_no_retry():
    policy = RetryPolicy(max_retries=3)

    call_count = 0

    async def successful_operation():
        nonlocal call_count
        call_count += 1
        return "success"

    result = await policy.execute(successful_operation)
    assert result == "success"
    assert call_count == 1


@pytest.mark.asyncio
async def test_retry_policy_success_after_retries():
    policy = RetryPolicy(max_retries=3, base_delay=0.1)

    call_count = 0

    async def flaky_operation():
        nonlocal call_count
        call_count += 1
        if call_count < 3:
            raise OSError("Transient error")
        return "success"

    start = time.time()
    result = await policy.execute(flaky_operation)
    elapsed = time.time() - start

    assert result == "success"
    assert call_count == 3
    assert elapsed >= 0.1


@pytest.mark.asyncio
async def test_retry_policy_exhausted():
    policy = RetryPolicy(max_retries=2, base_delay=0.05)

    call_count = 0

    async def always_failing():
        nonlocal call_count
        call_count += 1
        raise OSError("Always fails")

    with pytest.raises(RetryExhaustedError) as exc_info:
        await policy.execute(always_failing)

    assert exc_info.value.max_retries == 2
    assert call_count == 3  # the first attempt and two retries


@pytest.mark.asyncio
async def test_retry_policy_exponential_backoff():
    policy = RetryPolicy(
        max_retries=3,
        base_delay=0.1,
        backoff_factor=2.0,
    )

    call_times = []

    async def failing_operation():
        call_times.append(time.time())
        raise OSError("Fail")

    with pytest.raises(RetryExhaustedError):
        await policy.execute(failing_operation)

    delays = [call_times[i + 1] - call_times[i] for i in range(len(call_times) - 1)]

    # The delays are about 0.1, 0.2 and 0.4 seconds.
    assert len(delays) == 3
    assert delays[0] >= 0.1
    assert delays[1] >= 0.2
    assert delays[2] >= 0.4


@pytest.mark.asyncio
async def test_retry_policy_non_retryable_exception():
    policy = RetryPolicy(max_retries=3)

    call_count = 0

    async def non_retryable_error():
        nonlocal call_count
        call_count += 1
        raise ValueError("Not retryable")

    with pytest.raises(ValueError):
        await policy.execute(non_retryable_error)

    assert call_count == 1


@pytest.mark.asyncio
async def test_rate_limiter_within_capacity():
    limiter = RateLimiter(rate=10.0, capacity=10, name="test")

    result = await limiter.acquire(tokens=5)
    assert result is True

    stats = limiter.get_stats()
    assert stats["current_tokens"] == 5.0


@pytest.mark.asyncio
async def test_rate_limiter_burst_capacity():
    limiter = RateLimiter(rate=5.0, capacity=20, name="test")

    result = await limiter.acquire(tokens=20)
    assert result is True

    stats = limiter.get_stats()
    assert stats["current_tokens"] == 0.0


@pytest.mark.asyncio
async def test_rate_limiter_refill():
    limiter = RateLimiter(rate=10.0, capacity=20, name="test")

    await limiter.acquire(tokens=20)
    assert limiter.tokens == 0.0

    # At 10 tokens a second, 5 tokens are added in this time.
    await asyncio.sleep(0.5)

    # Tokens are added when ``acquire`` is called.
    await limiter.acquire(tokens=1)
    assert limiter.tokens >= 3.0  # 5 added and 1 used, with a margin


@pytest.mark.asyncio
async def test_rate_limiter_blocking_wait():
    limiter = RateLimiter(rate=10.0, capacity=5, name="test")

    await limiter.acquire(tokens=5)

    start = time.time()
    await limiter.acquire(tokens=5)
    elapsed = time.time() - start

    # At 10 tokens a second, 5 tokens take 0.5 seconds.
    assert elapsed >= 0.4


@pytest.mark.asyncio
async def test_rate_limiter_non_blocking_reject():
    limiter = RateLimiter(rate=5.0, capacity=10, name="test")

    await limiter.acquire(tokens=10)

    with pytest.raises(RateLimitExceededError):
        await limiter.acquire(tokens=5, blocking=False)

    stats = limiter.get_stats()
    assert stats["rejected_requests"] == 1


@pytest.mark.asyncio
async def test_rate_limiter_statistics():
    limiter = RateLimiter(rate=10.0, capacity=10, name="test_stats")

    await limiter.acquire(tokens=3)
    await limiter.acquire(tokens=2)

    with pytest.raises(RateLimitExceededError):
        await limiter.acquire(tokens=10, blocking=False)

    stats = limiter.get_stats()
    assert stats["total_requests"] == 3
    assert stats["rejected_requests"] == 1
    assert stats["rejection_rate_percent"] > 0


def test_get_rate_limiter():
    limiter = get_rate_limiter("ingest")
    assert limiter.name == "ingest"
    assert limiter.rate == 10.0


def test_get_rate_limiter_not_configured():
    with pytest.raises(KeyError):
        get_rate_limiter("unknown_operation")


def test_configure_rate_limiter():
    configure_rate_limiter("custom_op", rate=15.0, capacity=30)

    limiter = get_rate_limiter("custom_op")
    assert limiter.rate == 15.0
    assert limiter.capacity == 30


@pytest.mark.asyncio
async def test_timeout_with_retry_integration():
    policy = RetryPolicy(
        max_retries=2,
        base_delay=0.1,
        retryable_exceptions=(OSError, TimeoutError, asyncio.TimeoutError, OperationTimeoutError),
    )

    call_count = 0

    async def slow_then_fast():
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            await asyncio.sleep(2.0)  # longer than the timeout of 0.5 seconds
        return "success"

    async def operation_with_timeout():
        return await TimeoutManager.with_timeout(
            slow_then_fast(),
            operation="test",
            timeout=0.5,
        )

    result = await policy.execute(operation_with_timeout)
    assert result == "success"
    assert call_count == 2


@pytest.mark.asyncio
async def test_circuit_breaker_with_retry_integration():
    breaker = CircuitBreaker(failure_threshold=3, timeout=0.3)
    policy = RetryPolicy(max_retries=5, base_delay=0.05)

    call_count = 0

    async def intermittent_failure():
        nonlocal call_count
        call_count += 1
        if call_count <= 2:
            raise OSError("Transient failure")
        return "success"

    result = await policy.execute(lambda: breaker.call(intermittent_failure))
    assert result == "success"
    assert call_count == 3


@pytest.mark.asyncio
async def test_circuit_breaker_counts_consecutive_failures():
    """Single failures between successful calls do not open the circuit."""
    breaker = CircuitBreaker(failure_threshold=2)

    async def call(fails):
        if fails:
            raise ValueError("error")

    for fails in (True, False, True, False, True):
        try:
            await breaker.call(call, fails)
        except ValueError:
            pass

    assert breaker.state == "CLOSED"
    assert breaker.failure_count == 1


@pytest.mark.asyncio
async def test_cancelled_trial_call_does_not_block_the_circuit_breaker():
    breaker = CircuitBreaker(failure_threshold=1, timeout=0, half_open_max_calls=1)
    breaker.state = "HALF_OPEN"

    async def wait():
        await asyncio.sleep(60)

    async def succeed():
        return "ok"

    trial = asyncio.create_task(breaker.call(wait))
    await asyncio.sleep(0)
    trial.cancel()
    with pytest.raises(asyncio.CancelledError):
        await trial

    assert await breaker.call(succeed) == "ok"
    assert breaker.state == "CLOSED"
