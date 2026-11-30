"""Self-tests for the reference circuit breaker the C5 scenario checks FastroAI's dispatch hooks against."""

from typing import Any

import pydantic_ai.exceptions as upstream
import pytest
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, ModelHTTPError

from fastroai import DispatchSkippedError, ErrorCategory
from tests.contract.breaker import Breaker, BreakerOpen, ManualClock, categorize

THRESHOLD = 2
WINDOW = 60.0
COOLDOWN = 30.0
CONNECTION_FAILURES_HAVE_THEIR_OWN_CLASS = hasattr(upstream, "ModelConnectionError")


def server_error() -> ModelHTTPError:
    return ModelHTTPError(503, "scripted-small")


def bad_request() -> ModelHTTPError:
    return ModelHTTPError(400, "scripted-small")


def breaker(clock: ManualClock, threshold: int = THRESHOLD) -> Breaker:
    return Breaker(threshold=threshold, window=WINDOW, cooldown=COOLDOWN, clock=clock)


async def opened(clock: ManualClock) -> Breaker:
    subject = breaker(clock)
    for _ in range(THRESHOLD):
        await subject.before()
        await subject.after(server_error())
    assert subject.state == "open"
    return subject


async def test_threshold_transient_failures_within_the_window_open_the_breaker() -> None:
    clock = ManualClock()
    subject = breaker(clock)

    await subject.before()
    await subject.after(server_error())
    assert subject.state == "closed"
    clock.advance(WINDOW - 1)
    await subject.before()
    await subject.after(server_error())

    assert subject.state == "open"
    assert subject.transitions == [("closed", "open")]


async def test_a_failure_as_old_as_the_window_no_longer_counts() -> None:
    clock = ManualClock()
    subject = breaker(clock)

    await subject.after(server_error())
    clock.advance(WINDOW)
    await subject.after(server_error())

    assert subject.state == "closed"
    clock.advance(1)
    await subject.after(server_error())
    assert subject.state == "open"


async def test_an_open_breaker_refuses_a_dispatch_until_the_cooldown_passes_then_lets_a_probe_through() -> None:
    clock = ManualClock()
    subject = await opened(clock)

    clock.advance(COOLDOWN - 1)
    with pytest.raises(BreakerOpen) as refused:
        await subject.before()
    assert isinstance(refused.value, DispatchSkippedError)
    assert subject.state == "open"

    clock.advance(1)
    await subject.before()

    assert subject.state == "half_open"
    assert subject.transitions == [("closed", "open"), ("open", "half_open")]


async def test_a_probe_that_answers_closes_the_breaker_and_forgets_the_failures() -> None:
    clock = ManualClock()
    subject = await opened(clock)
    clock.advance(COOLDOWN)
    await subject.before()

    await subject.after(None)
    await subject.after(server_error())

    assert subject.state == "closed"
    assert subject.transitions == [("closed", "open"), ("open", "half_open"), ("half_open", "closed")]


async def test_a_probe_that_fails_transiently_reopens_the_breaker_for_a_fresh_cooldown() -> None:
    clock = ManualClock()
    subject = await opened(clock)
    clock.advance(WINDOW)
    await subject.before()

    await subject.after(server_error())

    assert subject.state == "open"
    clock.advance(COOLDOWN - 1)
    with pytest.raises(BreakerOpen):
        await subject.before()
    clock.advance(1)
    await subject.before()
    assert subject.transitions == [
        ("closed", "open"),
        ("open", "half_open"),
        ("half_open", "open"),
        ("open", "half_open"),
    ]


async def test_a_probe_that_fails_for_a_reason_that_does_not_count_leaves_the_breaker_half_open() -> None:
    clock = ManualClock()
    subject = await opened(clock)
    clock.advance(COOLDOWN)
    await subject.before()

    await subject.after(bad_request())

    assert subject.state == "half_open"
    await subject.before()


@pytest.mark.parametrize(
    "error", [bad_request(), ValueError("a bug"), TypeError("a break")], ids=["permanent", "unknown", "type error"]
)
async def test_failures_that_are_not_transient_never_open_the_breaker(error: Exception) -> None:
    subject = breaker(ManualClock(), threshold=1)

    for _ in range(3):
        await subject.before()
        await subject.after(error)

    assert subject.state == "closed"
    assert subject.transitions == []


async def test_a_success_clears_the_failures_before_it() -> None:
    subject = breaker(ManualClock())

    await subject.after(server_error())
    await subject.after(None)
    await subject.after(server_error())

    assert subject.state == "closed"


async def test_a_success_reported_while_open_closes_the_breaker() -> None:
    clock = ManualClock()
    subject = await opened(clock)

    await subject.after(None)

    assert subject.state == "closed"
    assert subject.transitions == [("closed", "open"), ("open", "closed")]


async def test_a_failure_reported_while_open_does_not_extend_the_cooldown() -> None:
    clock = ManualClock()
    subject = await opened(clock)

    clock.advance(COOLDOWN - 1)
    for _ in range(THRESHOLD):
        await subject.after(server_error())
    clock.advance(1)
    await subject.before()

    assert subject.state == "half_open"
    assert subject.transitions == [("closed", "open"), ("open", "half_open")]


def the_installed_version_has(*names: str) -> bool:
    return all(hasattr(upstream, name) for name in names)


def categorised(name: str, **kwargs: Any) -> Exception:
    error_class: Any = getattr(upstream, name)
    return error_class(**kwargs)


def http_cases() -> list[Any]:
    if not hasattr(ModelHTTPError, "for_category"):
        return []
    cases = []
    for name, status, expected in CATEGORISED_HTTP:
        if not the_installed_version_has(name):
            continue
        try:
            error = ModelHTTPError.for_category(getattr(upstream, name), status_code=status, model_name="m")  # type: ignore[attr-defined]
        except TypeError as refused:
            if name != "ModelTimeoutError" or "is not an error category" not in str(refused):
                raise
            continue
        cases.append(pytest.param(error, expected, id=f"http {status} {name}"))
    return cases


EVERY_VERSION = [
    pytest.param(ModelHTTPError(500, "m"), ErrorCategory.TRANSIENT, id="500"),
    pytest.param(ModelHTTPError(503, "m"), ErrorCategory.TRANSIENT, id="503"),
    pytest.param(ModelHTTPError(408, "m"), ErrorCategory.TRANSIENT, id="408"),
    pytest.param(ModelHTTPError(429, "m"), ErrorCategory.TRANSIENT, id="429"),
    pytest.param(ModelHTTPError(400, "m"), ErrorCategory.PERMANENT, id="400"),
    pytest.param(ModelHTTPError(401, "m"), ErrorCategory.PERMANENT, id="401"),
    pytest.param(ModelHTTPError(404, "m"), ErrorCategory.PERMANENT, id="404"),
    pytest.param(ModelHTTPError(302, "m"), ErrorCategory.UNKNOWN, id="302"),
    pytest.param(TimeoutError("slow"), ErrorCategory.TRANSIENT, id="timeout"),
    pytest.param(ValueError("a bug"), ErrorCategory.UNKNOWN, id="value error"),
    pytest.param(TypeError("a break"), ErrorCategory.UNKNOWN, id="type error"),
    pytest.param(
        ModelAPIError("m", "connection refused"),
        ErrorCategory.UNKNOWN if CONNECTION_FAILURES_HAVE_THEIR_OWN_CLASS else ErrorCategory.TRANSIENT,
        id="bare api error",
    ),
    pytest.param(
        FallbackExceptionGroup("all failed", [ModelHTTPError(503, "a"), TimeoutError("b")]),
        ErrorCategory.TRANSIENT,
        id="fallback group all transient",
    ),
    pytest.param(
        FallbackExceptionGroup("all failed", [ModelHTTPError(503, "a"), ModelHTTPError(400, "b")]),
        ErrorCategory.UNKNOWN,
        id="fallback group mixed",
    ),
    pytest.param(
        FallbackExceptionGroup("all failed", [FallbackExceptionGroup("inner", [ModelHTTPError(502, "a")])]),
        ErrorCategory.TRANSIENT,
        id="fallback group nested",
    ),
]

CATEGORISED: list[tuple[str, dict[str, Any], ErrorCategory]] = [
    ("ModelConnectionError", {"model_name": "m", "message": "refused"}, ErrorCategory.TRANSIENT),
    ("ModelTimeoutError", {"model_name": "m", "message": "timed out"}, ErrorCategory.TRANSIENT),
    ("ModelRequestTimeout", {"model_name": "m", "timeout": 5.0}, ErrorCategory.TRANSIENT),
    ("ModelUnavailableError", {"model_name": "m", "message": "down"}, ErrorCategory.TRANSIENT),
    ("ModelOverloadedError", {"model_name": "m", "message": "overloaded", "in_stream": True}, ErrorCategory.TRANSIENT),
    ("ModelRateLimitError", {"model_name": "m", "message": "slow down", "in_stream": True}, ErrorCategory.TRANSIENT),
    ("ModelServerError", {"model_name": "m", "message": "broke", "in_stream": True}, ErrorCategory.TRANSIENT),
    ("ModelQuotaExceededError", {"model_name": "m", "message": "no credit"}, ErrorCategory.RESOURCE_EXHAUSTION),
    ("ModelRequestRejectedError", {"model_name": "m", "message": "rejected"}, ErrorCategory.UNKNOWN),
    ("ModelAuthenticationError", {"model_name": "m", "message": "bad key"}, ErrorCategory.UNKNOWN),
    ("ModelInvalidResponseError", {"model_name": "m", "message": "garbled"}, ErrorCategory.UNKNOWN),
]

CATEGORISED_HTTP = [
    ("ModelQuotaExceededError", 429, ErrorCategory.RESOURCE_EXHAUSTION),
    ("ModelRateLimitError", 429, ErrorCategory.TRANSIENT),
    ("ModelServerError", 500, ErrorCategory.TRANSIENT),
    ("ModelUnavailableError", 503, ErrorCategory.TRANSIENT),
    ("ModelTimeoutError", 408, ErrorCategory.TRANSIENT),
    ("ModelAuthenticationError", 401, ErrorCategory.PERMANENT),
    ("ModelNotFoundError", 404, ErrorCategory.PERMANENT),
    ("ModelRequestRejectedError", 400, ErrorCategory.PERMANENT),
]

ON_THIS_VERSION = [
    pytest.param(categorised(name, **kwargs), expected, id=name)
    for name, kwargs, expected in CATEGORISED
    if the_installed_version_has(name)
] + http_cases()


@pytest.mark.parametrize(("error", "expected"), EVERY_VERSION + ON_THIS_VERSION)
def test_categorize_maps_each_error_the_installed_pydantic_ai_raises(
    error: BaseException, expected: ErrorCategory
) -> None:
    assert categorize(error) is expected


def test_a_version_with_categorised_errors_has_every_class_the_breaker_matches() -> None:
    names = (
        "ModelConnectionError",
        "ModelRequestTimeout",
        "ModelUnavailableError",
        "ModelRateLimitError",
        "ModelServerError",
        "ModelQuotaExceededError",
    )
    assert the_installed_version_has(*names) is CONNECTION_FAILURES_HAVE_THEIR_OWN_CLASS
    assert hasattr(ModelHTTPError, "for_category") is CONNECTION_FAILURES_HAVE_THEIR_OWN_CLASS


def test_the_manual_clock_only_moves_when_advanced() -> None:
    clock = ManualClock()

    assert clock() == 0.0
    clock.advance(2.5)
    assert clock() == 2.5
