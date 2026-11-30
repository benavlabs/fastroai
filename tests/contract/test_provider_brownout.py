"""C5: a provider brownout.

Locks what a media-processing worker relies on: one circuit breaker per provider, shared by every run and fed by the
agent's dispatch hooks, counts only transient failures, opens at its threshold, and once open short-circuits a run
before any model request, without the after-hook and without retrying, with its own error as the run's failure. After
its cooldown the next run probes the provider and closes it. `ErrorCategory` keeps the names and values such a breaker
maps errors to. The new behaviour is a breaker per model request, which sees a fallback agent's primary fail even when
the backup answers.
"""

from typing import Any

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.usage import RequestUsage

from fastroai import ErrorCategory
from tests.contract.breaker import Breaker, BreakerOpen, ManualClock
from tests.contract.drivers.base import AgentStep, Driver, Outcome
from tests.contract.scripted import Script, http_error, text

THRESHOLD = 2
WINDOW = 60.0
COOLDOWN = 30.0
USAGE = RequestUsage(input_tokens=200, output_tokens=40)


class Brownout:
    def __init__(self, driver: Driver) -> None:
        self.driver = driver
        self.clock = ManualClock()
        self.breaker = Breaker(threshold=THRESHOLD, window=WINDOW, cooldown=COOLDOWN, clock=self.clock)
        self.script = Script(
            "scripted-small",
            [http_error(400), http_error(503), http_error(503), text("3 false starts", usage=USAGE)],
        )
        self.events: list[Any] = []
        self.agent = driver.agent(self.script, on_before_dispatch=self.before, on_after_dispatch=self.after)

    async def before(self) -> None:
        self.events.append("before")
        await self.breaker.before()

    async def after(self, error: Exception | None) -> None:
        self.events.append(("after", error))
        await self.breaker.after(error)

    async def detect(self, *, retries: int = 0) -> Outcome:
        self.events.clear()
        pipeline = self.driver.pipeline(
            {"detect": AgentStep(self.agent, lambda view: "Find false starts")},
            {},
            step_retries={"detect": retries} if retries else None,
        )
        return await self.driver.run(pipeline, {})


def http_status(outcome: Outcome) -> int | None:
    assert outcome.failure is not None
    cause = outcome.failure.cause
    return cause.status_code if isinstance(cause, ModelHTTPError) else None


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_a_shared_breaker_opens_on_transient_failures_short_circuits_while_open_and_closes_after_a_probe(
    driver: Driver,
) -> None:
    brownout = Brownout(driver)

    assert http_status(await brownout.detect()) == 400
    assert http_status(await brownout.detect()) == 503
    assert brownout.breaker.state == "closed"
    assert http_status(await brownout.detect()) == 503
    assert brownout.breaker.state == "open"

    refused = await brownout.detect(retries=2)

    assert refused.failure is not None
    assert refused.failure.step == "detect"
    assert isinstance(refused.failure.cause, BreakerOpen)
    assert brownout.events == ["before"]
    assert len(brownout.script.requests) == 3

    brownout.clock.advance(COOLDOWN)
    probe = await brownout.detect()

    assert probe.failure is None
    assert probe.output == "3 false starts"
    assert brownout.events == ["before", ("after", None)]
    assert brownout.breaker.transitions == [("closed", "open"), ("open", "half_open"), ("half_open", "closed")]
    brownout.script.assert_consumed()


@pytest.mark.keep
def test_error_category_keeps_its_names_and_values() -> None:
    assert {category.name: category.value for category in ErrorCategory} == {
        "TRANSIENT": "transient",
        "PERMANENT": "permanent",
        "RESOURCE_EXHAUSTION": "resource_exhaustion",
        "UNKNOWN": "unknown",
    }


@pytest.mark.new("N-circuit-breaker-per-request", since="1.0.0")
async def test_a_breaker_per_model_request_opens_on_a_fallback_agents_primary_even_when_the_backup_answers(
    driver: Driver,
) -> None:
    clock = ManualClock()
    breaker = driver.circuit_breaker(threshold=THRESHOLD, window=WINDOW, cooldown=COOLDOWN, clock=clock)
    primary = Script("scripted-small", [http_error(503), http_error(503), text("from the primary", usage=USAGE)])
    backup = Script("scripted-large", [text(f"from the backup {n}", usage=USAGE) for n in range(1, 4)])
    agent = driver.agent(primary, fallback=backup, breaker=breaker)

    answers = [(await driver.ask(agent, "Find false starts")).content for _ in range(3)]

    assert answers == ["from the backup 1", "from the backup 2", "from the backup 3"]
    assert len(primary.requests) == 2
    clock.advance(COOLDOWN)
    probe = await driver.ask(agent, "Find false starts")
    assert probe.content == "from the primary"
    assert driver.breaker_transitions(breaker) == [("closed", "open"), ("open", "half_open"), ("half_open", "closed")]
    primary.assert_consumed()
    backup.assert_consumed()
