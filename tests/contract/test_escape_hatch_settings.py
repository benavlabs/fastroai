"""C3: settings on an agent that wraps its own PydanticAI agent.

Locks what a media-processing worker relies on: the temperature, timeout and max_tokens it passes explicitly when it
wraps its own PydanticAI agent reach the model on a call a step makes. The fixes ask that an agent given none of them
sends none, and that a caller's model settings, which a chat SaaS template passes per turn, merge over the agent's
explicit settings.
"""

from typing import Any

import pytest
from pydantic_ai.usage import RequestUsage

from tests.contract.drivers.base import Answer, Driver, FunctionStep, StepView
from tests.contract.scripted import Script, text

USAGE = RequestUsage(input_tokens=200, output_tokens=40)


def sent(script: Script) -> dict[str, Any]:
    (request,) = script.requests
    script.assert_consumed()
    return dict(request.settings or {})


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_the_settings_an_agent_is_given_explicitly_reach_the_model_from_a_step(driver: Driver) -> None:
    script = Script("scripted-small", [text("3 false starts", usage=USAGE)])
    agent = driver.agent(script, temperature=0.2, timeout=30, max_tokens=800)

    async def detect(view: StepView) -> Answer:
        return await view.ask(agent, "Find false starts")

    outcome = await driver.run(driver.pipeline({"detect": FunctionStep(detect)}, {}), {})

    assert outcome.failure is None
    settings = sent(script)
    assert {key: settings.get(key) for key in ("temperature", "timeout", "max_tokens")} == {
        "temperature": 0.2,
        "timeout": 30,
        "max_tokens": 800,
    }


@pytest.mark.fix("F5-no-injected-defaults", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_an_agent_given_no_settings_sends_none(driver: Driver) -> None:
    script = Script("scripted-small", [text("a reply", usage=USAGE)])

    await driver.ask(driver.agent(script), "hello")

    settings = sent(script)
    assert "temperature" not in settings
    assert "max_tokens" not in settings


@pytest.mark.fix("F6-caller-settings-merged", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_caller_settings_merge_over_the_settings_an_agent_is_given(driver: Driver) -> None:
    script = Script("scripted-small", [text("a reply", usage=USAGE)])

    await driver.ask(driver.agent(script, temperature=0.2), "hello", model_settings={"max_tokens": 100})

    settings = sent(script)
    assert (settings.get("temperature"), settings.get("max_tokens")) == (0.2, 100)
