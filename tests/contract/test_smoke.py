"""Smoke scenario: a function step feeds an agent step, and the pipeline reports exact usage and cost."""

import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.usage import RequestUsage

from tests.contract.drivers.base import AgentStep, Driver, FunctionStep, Outcome, StepView, Usage
from tests.contract.pricebook import expected_microcents
from tests.contract.scripted import Script, text

pytestmark = [pytest.mark.keep, pytest.mark.usage_call_break]

SUMMARY_USAGE = RequestUsage(input_tokens=1_200, output_tokens=80, cache_read_tokens=1_000, cache_write_tokens=150)


async def test_a_function_step_feeds_an_agent_step_and_the_pipeline_reports_exact_usage_and_cost(
    driver: Driver,
) -> None:
    script = Script("scripted-small", [text("Two people agree to ship on Friday.", usage=SUMMARY_USAGE)])

    async def load(view: StepView) -> str:
        return " ".join(view.input("transcript").split())

    pipeline = driver.pipeline(
        {
            "load": FunctionStep(load),
            "summarize": AgentStep(driver.agent(script), lambda view: f"Summarize: {view.dependency('load')}"),
        },
        {"summarize": ["load"]},
    )

    outcome = await driver.run(pipeline, {"transcript": "  We ship\n on Friday.   Agreed. "})

    assert outcome == Outcome(
        output="Two people agree to ship on Friday.",
        step_outputs={
            "load": "We ship on Friday. Agreed.",
            "summarize": "Two people agree to ship on Friday.",
        },
        step_usage={
            "summarize": Usage(
                model="scripted-small",
                input_tokens=1_200,
                output_tokens=80,
                cache_read_tokens=1_000,
                cache_write_tokens=150,
                cost_microcents=2_950,
            )
        },
        total_cost_microcents=2_950,
    )
    assert expected_microcents("scripted-small", SUMMARY_USAGE) == 50 * 3 + 80 * 15 + 1_000 * 1 + 150 * 4 == 2_950
    (request,) = script.requests
    assert request.model_name == "scripted-small"
    assert [
        part.content
        for message in request.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ] == ["Summarize: We ship on Friday. Agreed."]
    script.assert_consumed()
