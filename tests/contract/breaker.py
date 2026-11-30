"""A reference circuit breaker fed by FastroAI's dispatch hooks, shaped like the one a media-processing worker uses."""

from collections.abc import Callable

import pydantic_ai.exceptions as upstream
from pydantic_ai.exceptions import FallbackExceptionGroup, ModelAPIError, ModelHTTPError

from fastroai import DispatchSkippedError, ErrorCategory


def installed(*names: str) -> tuple[type[BaseException], ...]:
    return tuple(getattr(upstream, name) for name in names if hasattr(upstream, name))


QUOTA = installed("ModelQuotaExceededError")
TRANSIENT_CLASSES = installed(
    "ModelConnectionError", "ModelRequestTimeout", "ModelUnavailableError", "ModelRateLimitError", "ModelServerError"
)
BARE_API_ERROR_IS_A_CONNECTION_FAILURE = not hasattr(upstream, "ModelConnectionError")


def by_status(status: int) -> ErrorCategory:
    if status >= 500 or status in (408, 429):
        return ErrorCategory.TRANSIENT
    if 400 <= status < 500:
        return ErrorCategory.PERMANENT
    return ErrorCategory.UNKNOWN


def categorize(error: BaseException) -> ErrorCategory:
    if isinstance(error, QUOTA):
        return ErrorCategory.RESOURCE_EXHAUSTION
    if isinstance(error, ModelHTTPError):
        return by_status(error.status_code)
    if isinstance(error, (TimeoutError, *TRANSIENT_CLASSES)):
        return ErrorCategory.TRANSIENT
    if BARE_API_ERROR_IS_A_CONNECTION_FAILURE and type(error) is ModelAPIError:
        return ErrorCategory.TRANSIENT
    if isinstance(error, FallbackExceptionGroup):
        members = [categorize(member) for member in error.exceptions]
        return ErrorCategory.TRANSIENT if all(m is ErrorCategory.TRANSIENT for m in members) else ErrorCategory.UNKNOWN
    return ErrorCategory.UNKNOWN


class ManualClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class BreakerOpen(DispatchSkippedError):  # noqa: N818
    def __init__(self, retry_at: float) -> None:
        super().__init__(f"circuit breaker open until t={retry_at}")
        self.retry_at = retry_at


class Breaker:
    def __init__(self, *, threshold: int, window: float, cooldown: float, clock: Callable[[], float]) -> None:
        self.threshold = threshold
        self.window = window
        self.cooldown = cooldown
        self.clock = clock
        self.state = "closed"
        self.transitions: list[tuple[str, str]] = []
        self._failures: list[float] = []
        self._open_until = 0.0

    async def before(self) -> None:
        if self.state != "open":
            return
        if self.clock() < self._open_until:
            raise BreakerOpen(self._open_until)
        self._move("half_open")

    async def after(self, error: Exception | None) -> None:
        if error is None:
            self._failures.clear()
            if self.state != "closed":
                self._move("closed")
            return
        if self.state == "open" or categorize(error) is not ErrorCategory.TRANSIENT:
            return
        now = self.clock()
        if self.state == "half_open":
            self._open(now)
            return
        self._failures = [at for at in self._failures if now - at < self.window] + [now]
        if len(self._failures) >= self.threshold:
            self._open(now)

    def _open(self, now: float) -> None:
        self._open_until = now + self.cooldown
        self._move("open")

    def _move(self, state: str) -> None:
        self.transitions.append((self.state, state))
        self.state = state
