"""C8: tools wrapped in `safe_tool`.

Locks what a chat SaaS template relies on: a research agent's tools sit in a toolset, and a `safe_tool` that runs out
of time or raises returns its `on_timeout` or `on_error` text, with `{error}` filled in, and that text reaches the
model as the tool's result. The fixes ask that `ModelRetry`, `ApprovalRequired` and `CallDeferred` pass through to
PydanticAI instead of being retried and turned into text, so the tool body runs once per call, and that
`max_retries=0` is refused when the tool is decorated, because it would never call the tool.
"""

from typing import Any

import pytest
from pydantic_ai import DeferredToolRequests
from pydantic_ai.exceptions import ApprovalRequired, CallDeferred, ModelRetry
from pydantic_ai.usage import RequestUsage

from fastroai import safe_tool
from tests.contract.drivers.base import Driver
from tests.contract.recorders import Gate
from tests.contract.scripted import Script, text, tool_calls

USAGE = RequestUsage(input_tokens=150, output_tokens=20)
ON_TIMEOUT = "Search is taking too long. Try a narrower query."
ON_ERROR = "Search unavailable: {error}"


def research(driver: Driver, script: Script, tool: Any, **kwargs: Any) -> object:
    return driver.agent(script, tools=[tool], toolset="research", **kwargs)


def search_script() -> Script:
    return Script(
        "scripted-small",
        [tool_calls(("search", {"query": "false starts"}), usage=USAGE), text("I couldn't search.", usage=USAGE)],
    )


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_a_tool_that_runs_out_of_time_returns_its_on_timeout_text_to_the_model(driver: Driver) -> None:
    never = Gate("search never answers")

    @safe_tool(timeout=0.05, max_retries=1, on_timeout=ON_TIMEOUT)
    async def search(query: str) -> str:
        await never.wait()
        return "unreachable"

    script = search_script()

    answer = await driver.ask(research(driver, script, search), "Search for false starts")

    assert answer.content == "I couldn't search."
    assert script.requests[1].tool_returns() == [("search", ON_TIMEOUT)]
    script.assert_consumed()


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_a_tool_that_raises_returns_its_on_error_text_with_the_error_filled_in_to_the_model(
    driver: Driver,
) -> None:
    @safe_tool(max_retries=1, on_error=ON_ERROR)
    async def search(query: str) -> str:
        raise RuntimeError("index offline")

    script = search_script()

    await driver.ask(research(driver, script, search), "Search for false starts")

    ((name, content),) = script.requests[1].tool_returns()
    assert name == "search"
    assert content.startswith("Search unavailable: ")
    assert "index offline" in content
    script.assert_consumed()


@pytest.mark.fix("F9-model-retry-passes-through", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_model_retry_reaches_the_model_as_a_retry_prompt_and_the_body_runs_once_per_call(driver: Driver) -> None:
    ran: list[str] = []

    @safe_tool()
    async def lookup(code: str) -> str:
        ran.append(code)
        if code != "A1":
            raise ModelRetry("no such code, try A1")
        return f"found {code}"

    script = Script(
        "scripted-small",
        [
            tool_calls(("lookup", {"code": "Z9"}), usage=USAGE),
            tool_calls(("lookup", {"code": "A1"}), usage=USAGE),
            text("A1 is in stock.", usage=USAGE),
        ],
    )

    answer = await driver.ask(research(driver, script, lookup), "Is Z9 in stock?")

    assert answer.content == "A1 is in stock."
    script.assert_consumed()
    assert script.requests[1].retry_prompts() == [("lookup", "no such code, try A1")]
    assert ran == ["Z9", "A1"]


@pytest.mark.fix("F9-deferral-passes-through", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
@pytest.mark.parametrize(
    ("deferral", "field"), [(ApprovalRequired, "approvals"), (CallDeferred, "calls")], ids=["approval", "deferred"]
)
async def test_a_deferral_ends_the_run_with_the_call_after_one_request_and_the_body_runs_once(
    driver: Driver, deferral: type[Exception], field: str
) -> None:
    ran: list[str] = []

    @safe_tool()
    async def lookup(code: str) -> str:
        ran.append(code)
        raise deferral

    script = Script(
        "scripted-small",
        [tool_calls(("lookup", {"code": "A1"}), usage=USAGE), text("a spare reply", usage=USAGE)],
    )
    agent = research(driver, script, lookup, output_type=[str, DeferredToolRequests])

    answer = await driver.ask(agent, "Refund order A1")

    assert ran == ["A1"]
    assert isinstance(answer.output, DeferredToolRequests)
    assert [(call.tool_name, call.args) for call in getattr(answer.output, field)] == [("lookup", {"code": "A1"})]
    assert len(script.requests) == 1


@pytest.mark.fix("F9-max-retries-zero-refused", release="0.6.2", raises=AssertionError)
def test_max_retries_zero_is_refused_when_the_tool_is_decorated() -> None:
    async def lookup(code: str) -> str:
        return code

    try:
        safe_tool(max_retries=0)(lookup)
    except ValueError:
        return
    raise AssertionError("safe_tool accepted max_retries=0, so the tool would never run")
