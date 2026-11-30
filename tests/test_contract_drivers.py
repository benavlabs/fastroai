"""Self-tests for the contract drivers, run through the v0 driver."""

import asyncio
from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai import Agent, DeferredToolRequests
from pydantic_ai.exceptions import CallDeferred, ModelHTTPError, UnexpectedModelBehavior, UserError
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, ToolReturnPart, UserPromptPart
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.usage import RequestUsage

from fastroai import AgentStepWrapper, FastroAgent, Pipeline, SafeToolset, StepExecutionError
from tests.contract.breaker import ManualClock
from tests.contract.drivers.base import (
    AgentStep,
    Answer,
    Driver,
    Failure,
    FeatureMissing,
    FunctionStep,
    Incomplete,
    Outcome,
    StepView,
    ToolCall,
    Usage,
)
from tests.contract.drivers.v0 import V0Driver
from tests.contract.pricebook import REAL_MODELS, UNPRICED, Price, calculator, expected_microcents
from tests.contract.recorders import Gate, Pace
from tests.contract.scripted import Script, http_error, streamed, streamed_structured, structured, text, tool_calls
from tests.test_conftest import use_the_repo_pytest_config

SMALL_USAGE = RequestUsage(input_tokens=120, output_tokens=30, cache_read_tokens=20)
LARGE_USAGE = RequestUsage(input_tokens=200, output_tokens=40, cache_write_tokens=50)


def driver() -> Driver:
    return V0Driver()


def prompts(script: Script) -> list[list[Any]]:
    return [
        [
            part.content
            for message in request.messages
            if isinstance(message, ModelRequest)
            for part in message.parts
            if isinstance(part, UserPromptPart)
        ]
        for request in script.requests
    ]


async def test_function_steps_read_pipeline_inputs_and_their_dependencies() -> None:
    async def load(view: StepView) -> str:
        return view.input("document").upper()

    async def count(view: StepView) -> int:
        return len(view.dependency("load"))

    contract = driver()
    pipeline = contract.pipeline({"load": FunctionStep(load), "count": FunctionStep(count)}, {"count": ["load"]})

    outcome = await contract.run(pipeline, {"document": "a short text"})

    assert outcome == Outcome(
        output=12, step_outputs={"load": "A SHORT TEXT", "count": 12}, step_usage={}, total_cost_microcents=0
    )


@pytest.mark.usage_call_break
async def test_an_agent_step_sends_its_prompt_and_reports_exact_usage_and_cost() -> None:
    script = Script("scripted-small", [text("a summary", usage=SMALL_USAGE)])
    contract = driver()
    pipeline = contract.pipeline(
        {"summarize": AgentStep(contract.agent(script), lambda view: f"Summarize: {view.input('document')}")}, {}
    )

    outcome = await contract.run(pipeline, {"document": "a short text"})

    cost = expected_microcents("scripted-small", SMALL_USAGE)
    assert outcome == Outcome(
        output="a summary",
        step_outputs={"summarize": "a summary"},
        step_usage={
            "summarize": Usage(
                model="scripted-small",
                input_tokens=120,
                output_tokens=30,
                cache_read_tokens=20,
                cache_write_tokens=0,
                cost_microcents=cost,
            )
        },
        total_cost_microcents=cost,
    )
    assert cost == 100 * 3 + 30 * 15 + 20 * 1
    assert prompts(script) == [["Summarize: a short text"]]
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_a_pipeline_mixes_function_and_agent_steps_and_totals_the_agent_costs() -> None:
    small = Script("scripted-small", [text("short", usage=SMALL_USAGE)])
    large = Script("scripted-large", [text("long", usage=LARGE_USAGE)])

    async def load(view: StepView) -> str:
        return view.input("document")

    async def join(view: StepView) -> str:
        return f"{view.dependency('brief')}+{view.dependency('full')}"

    contract = driver()
    pipeline = contract.pipeline(
        {
            "load": FunctionStep(load),
            "brief": AgentStep(contract.agent(small), lambda view: f"Brief: {view.dependency('load')}"),
            "full": AgentStep(contract.agent(large), lambda view: f"Full: {view.dependency('load')}"),
            "join": FunctionStep(join),
        },
        {"brief": ["load"], "full": ["load"], "join": ["brief", "full"]},
    )

    outcome = await contract.run(pipeline, {"document": "notes"})

    assert outcome.output == "short+long"
    assert outcome.step_outputs == {"load": "notes", "brief": "short", "full": "long", "join": "short+long"}
    assert set(outcome.step_usage) == {"brief", "full"}
    assert outcome.step_usage["brief"].cost_microcents == expected_microcents("scripted-small", SMALL_USAGE)
    assert outcome.step_usage["full"].model == "scripted-large"
    assert outcome.step_usage["full"].cache_write_tokens == 50
    assert outcome.step_usage["full"].cost_microcents == expected_microcents("scripted-large", LARGE_USAGE)
    assert outcome.total_cost_microcents == expected_microcents("scripted-small", SMALL_USAGE) + expected_microcents(
        "scripted-large", LARGE_USAGE
    )
    assert (prompts(small), prompts(large)) == ([["Brief: notes"]], [["Full: notes"]])
    small.assert_consumed()
    large.assert_consumed()


async def test_the_output_step_picks_the_pipeline_output() -> None:
    async def first(view: StepView) -> str:
        return "first"

    async def second(view: StepView) -> str:
        return "second"

    contract = driver()
    pipeline = contract.pipeline({"a": FunctionStep(first), "b": FunctionStep(second)}, {"b": ["a"]}, output_step="a")

    outcome = await contract.run(pipeline, {})

    assert (outcome.output, outcome.step_outputs) == ("first", {"a": "first", "b": "second"})


async def test_reading_an_input_the_pipeline_was_not_given_fails_instead_of_reading_none() -> None:
    async def read(view: StepView) -> Any:
        return view.input("missing")

    contract = driver()
    pipeline = contract.pipeline({"read": FunctionStep(read)}, {})

    outcome = await contract.run(pipeline, {"document": "present"})

    assert outcome.failure is not None
    assert outcome.failure.step == "read"
    assert type(outcome.failure.cause) is KeyError
    assert outcome.failure.cause.args == ("no pipeline input 'missing'",)


async def test_reading_a_step_on_the_same_level_fails_instead_of_reading_none() -> None:
    async def first(view: StepView) -> str:
        return "first"

    async def second(view: StepView) -> Any:
        return view.dependency("a")

    contract = driver()
    pipeline = contract.pipeline({"a": FunctionStep(first), "b": FunctionStep(second)}, {}, output_step="b")

    outcome = await contract.run(pipeline, {})

    assert outcome.failure is not None
    assert outcome.failure.step == "b"
    assert type(outcome.failure.cause) is ValueError
    assert "'a' not a dependency of 'b'" in str(outcome.failure.cause)


async def test_a_step_input_given_as_none_is_read_as_none() -> None:
    async def read(view: StepView) -> Any:
        return view.input("maybe")

    contract = driver()
    outcome = await contract.run(contract.pipeline({"read": FunctionStep(read)}, {}), {"maybe": None})

    assert outcome.output is None


def test_an_agent_needs_a_script_whose_model_the_pricebook_prices() -> None:
    script = Script(UNPRICED, [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(ValueError, match=f"^scripted model {UNPRICED!r} has no pricebook price$"):
        driver().agent(script)


@pytest.mark.parametrize("model", sorted(REAL_MODELS))
def test_an_agent_can_be_built_on_every_listed_real_model(model: str) -> None:
    script = Script(model, [text("a reply", usage=SMALL_USAGE)], provider=REAL_MODELS[model])

    agent = driver().agent(script)

    assert isinstance(agent, FastroAgent)
    assert script.requests == []


@pytest.mark.usage_call_break
async def test_extra_prices_override_the_price_of_that_one_agent_only() -> None:
    model = "gpt-4o-mini-2024-07-18"
    usage = RequestUsage(input_tokens=2_000, output_tokens=100)
    overridden = Script(model, [text("a reply", usage=usage)], provider=REAL_MODELS[model])
    plain = Script(model, [text("a reply", usage=usage)], provider=REAL_MODELS[model])
    contract = driver()
    agent = contract.agent(overridden, extra_prices={model: Price(input=7, output=11, cache_read=2, cache_write=9)})

    answer = await contract.ask(agent, "hello")
    after = await contract.ask(contract.agent(plain), "hello")

    assert answer.cost_microcents == 2_000 * 7 + 100 * 11
    assert after.cost_microcents == expected_microcents(model, usage) != answer.cost_microcents


@pytest.mark.usage_call_break
@pytest.mark.parametrize("model", ["gemini-2.5-pro", "gpt-4o-2024-08-06", "gpt-4o-mini-2024-07-18"])
async def test_an_agent_on_a_real_model_that_v0_prices_costs_its_genai_prices_price(model: str) -> None:
    usage = RequestUsage(input_tokens=2_000, output_tokens=100)
    script = Script(model, [text("a reply", usage=usage)], provider=REAL_MODELS[model])
    contract = driver()

    answer = await contract.ask(contract.agent(script), "hello")

    assert answer.model == model
    assert answer.cost_microcents == expected_microcents(model, usage) > 0
    script.assert_consumed()


@pytest.mark.usage_call_break
@pytest.mark.parametrize(
    "given",
    [
        {"temperature": 0.2},
        {"temperature": 0.0},
        {"max_tokens": 50},
        {"timeout": 30},
        {"temperature": 0.2, "max_tokens": 50, "timeout": 30},
    ],
    ids=["temperature", "zero temperature", "max_tokens", "timeout", "all three"],
)
async def test_the_escape_hatch_settings_given_to_an_agent_reach_the_model_and_only_those_count_as_set(
    given: dict[str, Any],
) -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])
    contract = driver()
    agent = contract.agent(script, **given)

    async def greet(view: StepView) -> Answer:
        return await view.ask(agent, "greet")

    await contract.run(contract.pipeline({"greet": FunctionStep(greet)}, {}), {})

    (request,) = script.requests
    assert request.settings is not None
    assert {key: request.settings.get(key) for key in given} == given
    assert isinstance(agent, FastroAgent)
    assert agent.config.model_fields_set & {"temperature", "max_tokens", "timeout"} == set(given)
    script.assert_consumed()


def test_an_agent_given_no_escape_hatch_settings_has_none_of_them_set() -> None:
    agent = driver().agent(Script("scripted-small", [text("hi", usage=SMALL_USAGE)]))

    assert isinstance(agent, FastroAgent)
    assert agent.config.model_fields_set & {"temperature", "max_tokens", "timeout"} == set()


@pytest.mark.parametrize(
    ("primary_model", "backup_model"),
    [("scripted-small", UNPRICED), (UNPRICED, "scripted-large")],
)
def test_an_agent_with_a_fallback_needs_both_scripts_priced(primary_model: str, backup_model: str) -> None:
    primary = Script(primary_model, [text("hi", usage=SMALL_USAGE)])
    backup = Script(backup_model, [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(ValueError, match=f"^scripted model {UNPRICED!r} has no pricebook price$"):
        driver().agent(primary, fallback=backup)


@pytest.mark.usage_call_break
async def test_an_agent_with_a_fallback_is_answered_by_the_backup_after_the_primary_fails() -> None:
    primary = Script("scripted-small", [http_error(503)])
    backup = Script("scripted-large", [text("a summary", usage=LARGE_USAGE)])
    contract = driver()
    agent = contract.agent(primary, fallback=backup)

    async def summarize(view: StepView) -> Answer:
        return await view.ask(agent, "summarize")

    outcome = await contract.run(contract.pipeline({"summarize": FunctionStep(summarize)}, {}), {})

    answer = outcome.output
    assert (answer.output, answer.model, answer.request_count) == ("a summary", "scripted-large", 1)
    assert answer.cost_microcents == expected_microcents("scripted-large", LARGE_USAGE)
    assert prompts(primary) == prompts(backup) == [["summarize"]]
    primary.assert_consumed()
    backup.assert_consumed()


@pytest.mark.usage_call_break
async def test_the_dispatch_hooks_an_agent_is_given_fire_around_each_ask_a_step_makes() -> None:
    script = Script("scripted-small", [text("a summary", usage=SMALL_USAGE), http_error(503)])
    events: list[Any] = []

    async def before() -> None:
        events.append("before")

    async def after(error: Exception | None) -> None:
        events.append(("after", error))

    contract = driver()
    agent = contract.agent(script, on_before_dispatch=before, on_after_dispatch=after)

    async def summarize(view: StepView) -> Answer:
        events.append("ask")
        answer = await view.ask(agent, "summarize")
        events.append("answered")
        return answer

    pipeline = contract.pipeline({"summarize": FunctionStep(summarize)}, {})
    answered = await contract.run(pipeline, {})
    failed = await contract.run(pipeline, {})

    assert answered.failure is None
    assert answered.output.content == "a summary"
    assert failed.failure is not None
    error = failed.failure.cause
    assert isinstance(error, ModelHTTPError)
    assert error.status_code == 503
    assert events == ["ask", "before", ("after", None), "answered", "ask", "before", ("after", error)]
    assert events[-1][1] is error
    script.assert_consumed()


def test_v0_has_no_per_request_circuit_breaker() -> None:
    contract = driver()
    script = Script("scripted-small", [text("a summary", usage=SMALL_USAGE)])

    with pytest.raises(FeatureMissing, match="^N-circuit-breaker-per-request$"):
        contract.circuit_breaker(threshold=2, window=60.0, cooldown=30.0, clock=ManualClock())
    with pytest.raises(FeatureMissing, match="^N-circuit-breaker-per-request$"):
        contract.agent(script, breaker=object())
    with pytest.raises(FeatureMissing, match="^N-circuit-breaker-per-request$"):
        contract.breaker_transitions(object())
    assert script.requests == []


@pytest.mark.usage_call_break
async def test_v0_cannot_say_where_an_answers_price_came_from() -> None:
    script = Script("scripted-small", [text("a reply", usage=SMALL_USAGE)])
    contract = driver()
    answer = await contract.ask(contract.agent(script), "hello")

    with pytest.raises(FeatureMissing, match="^N-price-source$"):
        contract.price_source(answer)


def test_feature_missing_is_an_exception_of_its_own() -> None:
    assert issubclass(FeatureMissing, Exception)
    assert not issubclass(FeatureMissing, (AssertionError, NotImplementedError))


def test_the_driver_fixture_yields_the_v0_driver(pytester: pytest.Pytester) -> None:
    use_the_repo_pytest_config(pytester)
    pytester.makeconftest("from tests.contract.conftest import driver\n")
    pytester.makepyfile(
        "from tests.contract.drivers.v0 import V0Driver\n\n"
        "def test_driver(driver):\n"
        "    assert type(driver) is V0Driver\n"
    )

    result = pytester.runpytest("-p", "no:asyncio", "-v")

    result.assert_outcomes(passed=1)
    result.stdout.fnmatch_lines(["*::test_driver[[]v0[]] PASSED*"])


def test_an_agent_step_needs_an_agent_built_by_the_driver() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(TypeError, match="^an agent step needs an agent built by driver.agent\\(\\), got Script$"):
        driver().pipeline({"summarize": AgentStep(script, lambda view: "go")}, {})


async def test_run_needs_a_pipeline_built_by_the_driver() -> None:
    with pytest.raises(TypeError, match="^run needs a pipeline built by driver.pipeline\\(\\), got dict$"):
        await driver().run({"steps": []}, {})


async def test_function_steps_read_the_deps_the_run_was_given() -> None:
    progress: list[str] = []

    async def load(view: StepView) -> str:
        view.deps.append("load")
        return "loaded"

    contract = driver()
    outcome = await contract.run(contract.pipeline({"load": FunctionStep(load)}, {}), {}, deps=progress)

    assert (outcome.output, progress) == ("loaded", ["load"])


async def test_deps_default_to_none() -> None:
    async def read(view: StepView) -> Any:
        return view.deps

    contract = driver()
    outcome = await contract.run(contract.pipeline({"read": FunctionStep(read)}, {}), {})

    assert outcome.output is None


def waiting_agent() -> FastroAgent[str]:
    never = Gate("never", bound=5.0)

    async def waits(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        await never.wait()
        raise AssertionError("the gate never opens")

    return FastroAgent(agent=Agent(FunctionModel(waits, model_name="scripted-small")), cost_calculator=calculator())


@pytest.mark.parametrize(
    "timeouts", [{"step_timeouts": {"slow": 0.05}}, {"timeout": 0.05}], ids=["step timeout", "pipeline timeout"]
)
async def test_a_step_or_pipeline_timeout_bounds_the_agent_call_of_a_step(timeouts: dict[str, Any]) -> None:
    contract = driver()
    pipeline = contract.pipeline({"slow": AgentStep(waiting_agent(), lambda view: "go")}, {}, **timeouts)
    loop = asyncio.get_running_loop()
    started = loop.time()

    outcome = await contract.run(pipeline, {})

    assert outcome.failure is not None
    assert outcome.failure.step == "slow"
    assert type(outcome.failure.cause) is TimeoutError
    assert 0.05 <= loop.time() - started < 1.0


async def test_neither_timeout_bounds_the_body_of_a_function_step() -> None:
    async def sleeps(view: StepView) -> str:
        await asyncio.sleep(0.2)
        return "finished"

    contract = driver()
    pipeline = contract.pipeline({"f": FunctionStep(sleeps)}, {}, step_timeouts={"f": 0.05}, timeout=0.05)

    outcome = await contract.run(pipeline, {})

    assert outcome.output == "finished"


def test_step_timeouts_and_the_pipeline_timeout_reach_the_v0_pipeline_config() -> None:
    async def first(view: StepView) -> str:
        return "first"

    contract = driver()
    pipeline = contract.pipeline(
        {"a": FunctionStep(first), "b": FunctionStep(first)}, {"b": ["a"]}, step_timeouts={"a": 0.2}, timeout=1.5
    )

    assert isinstance(pipeline, Pipeline)
    assert pipeline.config is not None
    assert pipeline.config.timeout == 1.5
    assert {step_id: config.timeout for step_id, config in pipeline.step_configs.items()} == {"a": 0.2}


def test_without_timeouts_the_v0_pipeline_has_no_config() -> None:
    async def first(view: StepView) -> str:
        return "first"

    pipeline = driver().pipeline({"a": FunctionStep(first)}, {})

    assert isinstance(pipeline, Pipeline)
    assert (pipeline.config, pipeline.step_configs) == (None, {})


def test_a_step_timeout_for_an_unknown_step_is_refused() -> None:
    async def first(view: StepView) -> str:
        return "first"

    with pytest.raises(ValueError, match="^step timeouts name unknown steps: \\['missing'\\]$"):
        driver().pipeline({"a": FunctionStep(first)}, {}, step_timeouts={"missing": 0.2})


@pytest.mark.usage_call_break
async def test_a_step_given_one_retry_answers_after_a_503_with_two_requests_and_no_delay() -> None:
    script = Script("scripted-small", [http_error(503), text("a summary", usage=SMALL_USAGE)])
    contract = driver()
    pipeline = contract.pipeline(
        {"summarize": AgentStep(contract.agent(script), lambda view: "summarize")}, {}, step_retries={"summarize": 1}
    )
    loop = asyncio.get_running_loop()
    started = loop.time()

    outcome = await contract.run(pipeline, {})

    assert outcome.failure is None
    assert outcome.output == "a summary"
    assert prompts(script) == [["summarize"], ["summarize"]]
    assert loop.time() - started < 0.5
    script.assert_consumed()


async def test_a_step_given_no_retries_fails_on_a_503_after_one_request() -> None:
    script = Script("scripted-small", [http_error(503), text("a summary", usage=SMALL_USAGE)])
    contract = driver()
    pipeline = contract.pipeline({"summarize": AgentStep(contract.agent(script), lambda view: "summarize")}, {})

    outcome = await contract.run(pipeline, {})

    assert outcome.failure is not None
    assert isinstance(outcome.failure.cause, ModelHTTPError)
    assert outcome.failure.cause.status_code == 503
    assert len(script.requests) == 1


def test_step_retries_and_step_timeouts_merge_into_one_v0_step_config_per_step_without_a_retry_delay() -> None:
    async def first(view: StepView) -> str:
        return "first"

    contract = driver()
    pipeline = contract.pipeline(
        {"a": FunctionStep(first), "b": FunctionStep(first), "c": FunctionStep(first)},
        {"b": ["a"], "c": ["b"]},
        step_timeouts={"a": 0.2, "b": 0.3},
        step_retries={"b": 2, "c": 1},
    )

    assert isinstance(pipeline, Pipeline)
    assert {
        step_id: (config.timeout, config.retries, config.retry_delay)
        for step_id, config in pipeline.step_configs.items()
    } == {"a": (0.2, 0, 0), "b": (0.3, 2, 0), "c": (None, 1, 0)}


def test_step_retries_for_an_unknown_step_are_refused() -> None:
    async def first(view: StepView) -> str:
        return "first"

    with pytest.raises(ValueError, match="^step retries name unknown steps: \\['missing'\\]$"):
        driver().pipeline({"a": FunctionStep(first)}, {}, step_retries={"missing": 1})


class RenderError(Exception):
    pass


async def test_a_step_that_raises_comes_back_as_a_failure_naming_the_step_and_its_cause() -> None:
    error = RenderError("bad clip")

    async def load(view: StepView) -> str:
        return "loaded"

    async def render(view: StepView) -> str:
        raise error

    async def upload(view: StepView) -> str:
        return "uploaded"

    contract = driver()
    pipeline = contract.pipeline(
        {"load": FunctionStep(load), "render": FunctionStep(render), "upload": FunctionStep(upload)},
        {"render": ["load"], "upload": ["render"]},
    )

    outcome = await contract.run(pipeline, {})

    assert outcome == Outcome(
        output=None,
        step_outputs={},
        step_usage={},
        total_cost_microcents=0,
        failure=Failure(step="render", cause=error),
    )
    assert outcome.failure is not None
    assert outcome.failure.cause is error


async def test_a_successful_run_has_no_failure() -> None:
    async def load(view: StepView) -> str:
        return "loaded"

    contract = driver()
    outcome = await contract.run(contract.pipeline({"load": FunctionStep(load)}, {}), {})

    assert outcome.failure is None


async def test_a_cancelled_step_is_stored_as_its_output_on_v0_not_a_failure() -> None:
    async def stop(view: StepView) -> str:
        raise asyncio.CancelledError("stopped")

    contract = driver()
    outcome = await contract.run(contract.pipeline({"stop": FunctionStep(stop)}, {}), {})

    assert outcome.failure is None
    assert list(outcome.step_outputs) == ["stop"]
    assert type(outcome.step_outputs["stop"]) is asyncio.CancelledError
    assert outcome.output is outcome.step_outputs["stop"]


def raising_agent(error: Exception) -> FastroAgent[str]:
    async def raises(messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        raise error

    return FastroAgent(agent=Agent(FunctionModel(raises, model_name="scripted-small")), cost_calculator=calculator())


async def test_the_known_usage_break_escapes_as_a_step_error_so_usage_call_break_can_unwrap_it() -> None:
    contract = driver()
    pipeline = contract.pipeline(
        {"summarize": AgentStep(raising_agent(TypeError("'RunUsage' object is not callable")), lambda view: "go")}, {}
    )

    with pytest.raises(StepExecutionError) as raised:
        await contract.run(pipeline, {})

    assert raised.value.step_id == "summarize"
    assert str(raised.value.original_error) == "'RunUsage' object is not callable"


@pytest.mark.parametrize(
    "error",
    [
        TypeError("unsupported operand type(s) for +: 'RunUsage' and 'int'"),
        ValueError("'RunUsage' object is not callable"),
    ],
)
async def test_any_other_agent_error_comes_back_as_a_failure(error: Exception) -> None:
    contract = driver()
    pipeline = contract.pipeline({"summarize": AgentStep(raising_agent(error), lambda view: "go")}, {})

    outcome = await contract.run(pipeline, {})

    assert outcome.failure == Failure(step="summarize", cause=error)


async def test_a_step_returning_incomplete_stops_the_pipeline_with_its_partial_state() -> None:
    ran: list[str] = []

    async def analyze(view: StepView) -> str:
        ran.append("analyze")
        return "a vague prompt"

    async def gather(view: StepView) -> Incomplete:
        ran.append("gather")
        return Incomplete(data={"topic": view.dependency("analyze")}, context={"missing": ["audience"]})

    async def compose(view: StepView) -> str:
        ran.append("compose")
        return "an essay"

    contract = driver()
    pipeline = contract.pipeline(
        {"analyze": FunctionStep(analyze), "gather": FunctionStep(gather), "compose": FunctionStep(compose)},
        {"gather": ["analyze"], "compose": ["gather"]},
    )

    outcome = await contract.run(pipeline, {})

    state = Incomplete(data={"topic": "a vague prompt"}, context={"missing": ["audience"]})
    assert outcome == Outcome(
        output=None,
        step_outputs={"analyze": "a vague prompt", "gather": state},
        step_usage={},
        total_cost_microcents=0,
        stopped_early=True,
        state=state,
    )
    assert ran == ["analyze", "gather"]


async def test_a_run_that_completes_has_no_state_and_did_not_stop_early() -> None:
    async def analyze(view: StepView) -> str:
        return "clear"

    contract = driver()
    outcome = await contract.run(contract.pipeline({"analyze": FunctionStep(analyze)}, {}), {})

    assert (outcome.stopped_early, outcome.state) == (False, None)


async def test_an_incomplete_without_data_or_context_keeps_both_empty() -> None:
    async def gather(view: StepView) -> Incomplete:
        return Incomplete()

    contract = driver()
    outcome = await contract.run(contract.pipeline({"gather": FunctionStep(gather)}, {}), {})

    assert outcome.state == Incomplete(data=None, context={})
    assert outcome.output == Incomplete()
    assert outcome.stopped_early


@pytest.mark.parametrize(("as_step", "wrapped"), [(None, False), (False, False), (True, True)])
def test_an_agent_step_is_built_through_as_step_only_when_asked(as_step: bool | None, wrapped: bool) -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])
    contract = driver()
    agent = contract.agent(script)
    spec = (
        AgentStep(agent, lambda view: "go") if as_step is None else AgentStep(agent, lambda view: "go", as_step=as_step)
    )

    pipeline = contract.pipeline({"summarize": spec}, {})

    assert isinstance(pipeline, Pipeline)
    assert isinstance(pipeline.steps["summarize"], AgentStepWrapper) is wrapped


@pytest.mark.usage_call_break
async def test_an_as_step_agent_step_sends_its_prompt_from_its_dependency_and_reports_usage_and_cost() -> None:
    script = Script("scripted-large", [text("composed", usage=LARGE_USAGE)])

    async def analyze(view: StepView) -> str:
        return view.input("prompt").upper()

    contract = driver()
    pipeline = contract.pipeline(
        {
            "analyze": FunctionStep(analyze),
            "compose": AgentStep(
                contract.agent(script), lambda view: f"Compose: {view.dependency('analyze')}", as_step=True
            ),
        },
        {"compose": ["analyze"]},
    )

    outcome = await contract.run(pipeline, {"prompt": "a launch note"})

    cost = expected_microcents("scripted-large", LARGE_USAGE)
    assert outcome == Outcome(
        output="composed",
        step_outputs={"analyze": "A LAUNCH NOTE", "compose": "composed"},
        step_usage={
            "compose": Usage(
                model="scripted-large",
                input_tokens=200,
                output_tokens=40,
                cache_read_tokens=0,
                cache_write_tokens=50,
                cost_microcents=cost,
            )
        },
        total_cost_microcents=cost,
    )
    assert prompts(script) == [["Compose: A LAUNCH NOTE"]]
    script.assert_consumed()


def test_an_as_step_agent_step_needs_an_agent_built_by_the_driver() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(TypeError, match="^an agent step needs an agent built by driver.agent\\(\\), got Script$"):
        driver().pipeline({"summarize": AgentStep(script, lambda view: "go", as_step=True)}, {})


@pytest.mark.parametrize(("skip", "requests"), [(True, 0), pytest.param(False, 1, marks=pytest.mark.usage_call_break)])
async def test_an_agent_step_whose_skip_holds_returns_its_skipped_value_without_calling_the_model(
    skip: bool, requests: int
) -> None:
    script = Script("scripted-small", [text("two silences", usage=SMALL_USAGE)][:requests])

    async def load(view: StepView) -> str:
        return "segments"

    contract = driver()
    pipeline = contract.pipeline(
        {
            "load": FunctionStep(load),
            "silences": AgentStep(
                contract.agent(script),
                lambda view: f"Find silences in {view.dependency('load')}",
                skip=lambda view: view.input("skip_audio_checks") and view.dependency("load") == "segments",
                skipped=[],
            ),
        },
        {"silences": ["load"]},
    )

    outcome = await contract.run(pipeline, {"skip_audio_checks": skip})

    assert outcome.step_outputs["silences"] == ([] if skip else "two silences")
    assert set(outcome.step_usage) == (set() if skip else {"silences"})
    assert len(script.requests) == requests
    script.assert_consumed()


def test_an_as_step_agent_step_cannot_skip() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])
    contract = driver()

    with pytest.raises(
        ValueError, match="^an as_step agent step can't skip, because FastroAgent.as_step always calls the model$"
    ):
        contract.pipeline(
            {"summarize": AgentStep(contract.agent(script), lambda view: "go", as_step=True, skip=lambda view: True)},
            {},
        )


@pytest.mark.usage_call_break
async def test_a_step_can_ask_an_agent_and_sees_the_fields_a_chat_template_stores() -> None:
    script = Script("scripted-small", [text("a summary", usage=SMALL_USAGE)])
    contract = driver()
    agent = contract.agent(script)

    async def summarize(view: StepView) -> Answer:
        return await view.ask(agent, f"Summarize: {view.input('document')}")

    outcome = await contract.run(contract.pipeline({"summarize": FunctionStep(summarize)}, {}), {"document": "a text"})

    cost = expected_microcents("scripted-small", SMALL_USAGE)
    assert outcome.output == Answer(
        output="a summary",
        content="a summary",
        model="scripted-small",
        input_tokens=120,
        output_tokens=30,
        total_tokens=150,
        request_count=1,
        cost_microcents=cost,
        tool_calls=(),
        priced=None,
    )
    assert outcome.step_usage["summarize"].cost_microcents == outcome.total_cost_microcents == cost
    assert prompts(script) == [["Summarize: a text"]]
    script.assert_consumed()


class Verdict(BaseModel):
    label: str
    score: int


@pytest.mark.usage_call_break
async def test_an_agent_with_an_output_type_retries_an_invalid_reply_once_and_keeps_the_typed_output() -> None:
    script = Script(
        "scripted-small",
        [
            structured({"label": "clear"}, usage=SMALL_USAGE),
            structured({"label": "clear", "score": 9}, usage=LARGE_USAGE),
        ],
    )
    contract = driver()
    agent = contract.agent(script, output_type=Verdict)

    async def judge(view: StepView) -> Answer:
        return await view.ask(agent, "judge")

    outcome = await contract.run(contract.pipeline({"judge": FunctionStep(judge)}, {}), {})

    answer = outcome.output
    assert answer.output == Verdict(label="clear", score=9)
    assert answer.content == str(Verdict(label="clear", score=9))
    assert answer.content != answer.output
    assert (answer.request_count, answer.input_tokens, answer.output_tokens) == (2, 320, 70)
    script.assert_consumed()


async def test_an_agent_with_an_output_type_raises_when_the_retry_fails_validation_too() -> None:
    script = Script(
        "scripted-small",
        [structured({"label": "clear"}, usage=SMALL_USAGE), structured({"score": 9}, usage=LARGE_USAGE)],
    )
    contract = driver()
    agent = contract.agent(script, output_type=Verdict)

    async def judge(view: StepView) -> Any:
        try:
            return await view.ask(agent, "judge")
        except UnexpectedModelBehavior:
            return "skipped"

    outcome = await contract.run(contract.pipeline({"judge": FunctionStep(judge)}, {}), {})

    assert outcome.failure is None
    assert outcome.output == "skipped"
    script.assert_consumed()


async def test_an_agent_error_reaches_the_step_body_unchanged_so_the_step_can_catch_it() -> None:
    script = Script("scripted-small", [http_error(400)])
    contract = driver()
    agent = contract.agent(script)

    async def summarize(view: StepView) -> Any:
        try:
            return await view.ask(agent, "go")
        except ModelHTTPError as error:
            return ("skipped", error.status_code, error.model_name)

    outcome = await contract.run(contract.pipeline({"summarize": FunctionStep(summarize)}, {}), {})

    assert outcome.failure is None
    assert outcome.output == ("skipped", 400, "scripted-small")
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_a_step_that_asks_twice_reports_each_answer_and_their_summed_usage() -> None:
    small = Script("scripted-small", [text("a draft", usage=SMALL_USAGE)])
    large = Script("scripted-large", [text("a review", usage=LARGE_USAGE)])
    contract = driver()
    drafter, reviewer = contract.agent(small), contract.agent(large)

    async def draft_and_review(view: StepView) -> tuple[Answer, Answer]:
        draft = await view.ask(drafter, "draft")
        return draft, await view.ask(reviewer, f"review: {draft.content}")

    outcome = await contract.run(contract.pipeline({"write": FunctionStep(draft_and_review)}, {}), {})

    draft, review = outcome.output
    small_cost = expected_microcents("scripted-small", SMALL_USAGE)
    large_cost = expected_microcents("scripted-large", LARGE_USAGE)
    assert (draft.model, draft.content, draft.cost_microcents) == ("scripted-small", "a draft", small_cost)
    assert (review.model, review.content, review.cost_microcents) == ("scripted-large", "a review", large_cost)
    usage = outcome.step_usage["write"]
    assert (usage.input_tokens, usage.output_tokens, usage.cost_microcents) == (320, 70, small_cost + large_cost)
    assert prompts(large) == [["review: a draft"]]
    small.assert_consumed()
    large.assert_consumed()


async def test_a_step_can_only_ask_an_agent_built_by_the_driver() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])
    contract = driver()

    async def summarize(view: StepView) -> Answer:
        return await view.ask(script, "go")

    outcome = await contract.run(contract.pipeline({"summarize": FunctionStep(summarize)}, {}), {})

    assert outcome.failure is not None
    assert type(outcome.failure.cause) is TypeError
    assert str(outcome.failure.cause) == "a step can only ask an agent built by driver.agent(), got Script"
    assert script.requests == []


@pytest.mark.usage_call_break
async def test_a_standalone_ask_sends_the_caller_settings_and_returns_the_answer() -> None:
    script = Script("scripted-small", [text("a reply", usage=SMALL_USAGE)])
    contract = driver()

    answer = await contract.ask(contract.agent(script), "hello", model_settings={"max_tokens": 100})

    assert (answer.output, answer.model, answer.request_count) == ("a reply", "scripted-small", 1)
    assert answer.cost_microcents == expected_microcents("scripted-small", SMALL_USAGE)
    (request,) = script.requests
    assert request.settings is not None
    assert request.settings.get("max_tokens") == 100
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_a_standalone_ask_sends_the_history_before_the_prompt() -> None:
    script = Script("scripted-small", [text("Ada", usage=SMALL_USAGE)])
    contract = driver()

    await contract.ask(
        contract.agent(script),
        "What is my name?",
        message_history=[("user", "My name is Ada."), ("assistant", "Nice to meet you, Ada.")],
    )

    (request,) = script.requests
    assert [
        (
            type(message).__name__,
            [part.content for part in message.parts if isinstance(part, UserPromptPart | TextPart)],
        )
        for message in request.messages
    ] == [
        ("ModelRequest", ["My name is Ada."]),
        ("ModelResponse", ["Nice to meet you, Ada."]),
        ("ModelRequest", ["What is my name?"]),
    ]
    script.assert_consumed()


async def test_a_standalone_ask_refuses_a_history_role_other_than_user_or_assistant() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])
    contract = driver()

    with pytest.raises(ValueError, match="^a history message is from 'user' or 'assistant', got 'system'$"):
        await contract.ask(contract.agent(script), "hello", message_history=[("system", "Be brief.")])

    assert script.requests == []


async def test_a_standalone_ask_needs_an_agent_built_by_the_driver() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(TypeError, match="^ask needs an agent built by driver.agent\\(\\), got Script$"):
        await driver().ask(script, "hello")

    assert script.requests == []


async def test_a_standalone_ask_lets_an_agent_error_through_unchanged() -> None:
    script = Script("scripted-small", [http_error(400)])
    contract = driver()

    with pytest.raises(ModelHTTPError) as raised:
        await contract.ask(contract.agent(script), "hello")

    assert (raised.value.status_code, raised.value.model_name) == (400, "scripted-small")
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_an_agent_runs_the_tools_it_is_given_and_the_answer_lists_each_call_in_order() -> None:
    script = Script(
        "scripted-small",
        [
            tool_calls(("lookup", {"code": "A1"}), ("convert", {"amount": 3}), usage=SMALL_USAGE),
            text("A1 is 3 euros", usage=LARGE_USAGE),
        ],
    )
    ran: list[tuple[str, Any]] = []

    async def lookup(code: str) -> str:
        ran.append(("lookup", code))
        return f"found {code}"

    async def convert(amount: int) -> str:
        ran.append(("convert", amount))
        return f"{amount} euros"

    contract = driver()
    answer = await contract.ask(contract.agent(script, tools=[lookup, convert]), "price A1")

    assert ran == [("lookup", "A1"), ("convert", 3)]
    assert answer.tool_calls == (ToolCall("lookup", {"code": "A1"}), ToolCall("convert", {"amount": 3}))
    assert (answer.output, answer.request_count) == ("A1 is 3 euros", 2)
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_a_tool_in_a_named_toolset_runs_and_its_result_reaches_the_next_request() -> None:
    script = Script(
        "scripted-small",
        [tool_calls(("lookup", {"code": "A1"}), usage=SMALL_USAGE), text("A1 is in stock", usage=LARGE_USAGE)],
    )
    ran: list[str] = []

    async def lookup(code: str) -> str:
        ran.append(code)
        return f"found {code}"

    contract = driver()
    answer = await contract.ask(contract.agent(script, tools=[lookup], toolset="research"), "check A1")

    assert ran == ["A1"]
    assert answer.output == "A1 is in stock"
    returns = [
        (part.tool_name, part.content)
        for message in script.requests[1].messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert returns == [("lookup", "found A1")]
    script.assert_consumed()


def test_a_v0_agent_puts_the_tools_of_a_named_toolset_in_one_safe_toolset_with_that_name() -> None:
    async def lookup(code: str) -> str:
        return code

    async def convert(amount: int) -> str:
        return str(amount)

    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])
    agent = driver().agent(script, tools=[lookup, convert], toolset="research")

    assert isinstance(agent, FastroAgent)
    toolsets = [toolset for toolset in agent.agent.toolsets if isinstance(toolset, SafeToolset)]
    assert [(toolset.name, sorted(toolset.tools)) for toolset in toolsets] == [("research", ["convert", "lookup"])]


def test_a_named_toolset_needs_at_least_one_tool() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(ValueError, match="^a toolset groups the tools given, so it needs at least one$"):
        driver().agent(script, toolset="research")


@pytest.mark.usage_call_break
async def test_an_agent_given_a_list_of_output_types_ends_with_whichever_one_the_run_produces() -> None:
    script = Script(
        "scripted-small",
        [text("no lookup needed", usage=SMALL_USAGE), tool_calls(("lookup", {"code": "A1"}), usage=SMALL_USAGE)],
    )

    async def lookup(code: str) -> str:
        raise CallDeferred

    contract = driver()
    agent = contract.agent(script, output_type=[str, DeferredToolRequests], tools=[lookup])
    answered = await contract.ask(agent, "hello")
    deferred = await contract.ask(agent, "check A1")

    assert answered.output == "no lookup needed"
    assert isinstance(deferred.output, DeferredToolRequests)
    assert [(call.tool_name, call.args) for call in deferred.output.calls] == [("lookup", {"code": "A1"})]
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_an_answer_without_tool_calls_lists_none() -> None:
    script = Script("scripted-small", [text("hi", usage=SMALL_USAGE)])
    contract = driver()

    answer = await contract.ask(contract.agent(script), "hello")

    assert answer.tool_calls == ()
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_an_agent_on_the_unpriced_model_runs_when_asked_for_and_v0_cannot_say_whether_it_was_priced() -> None:
    script = Script(UNPRICED, [text("a reply", usage=SMALL_USAGE)])
    contract = driver()

    answer = await contract.ask(contract.agent(script, priced=False), "hello")

    assert (answer.output, answer.model, answer.priced) == ("a reply", UNPRICED, None)
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_v0_cannot_say_whether_an_answer_from_a_priced_model_was_priced() -> None:
    script = Script("scripted-small", [text("a reply", usage=SMALL_USAGE)])
    contract = driver()

    answer = await contract.ask(contract.agent(script), "hello")

    assert answer.priced is None
    script.assert_consumed()


@pytest.mark.parametrize(
    ("primary_model", "backup_model"),
    [("scripted-small", None), ("scripted-small", "scripted-large"), ("gpt-4o-2024-08-06", None)],
    ids=["priced", "fallback", "real"],
)
def test_priced_false_needs_a_script_on_the_unpriced_model(primary_model: str, backup_model: str | None) -> None:
    primary = Script(primary_model, [text("hi", usage=SMALL_USAGE)])
    backup = None if backup_model is None else Script(backup_model, [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(ValueError, match=f"^priced=False needs a script on {UNPRICED!r}$"):
        driver().agent(primary, fallback=backup, priced=False)


@pytest.mark.parametrize(
    ("primary_model", "backup_model"),
    [(UNPRICED, "scripted-large"), ("scripted-small", UNPRICED)],
    ids=["unpriced primary", "unpriced backup"],
)
def test_priced_false_lets_a_fallback_agent_mix_the_unpriced_model_with_a_priced_one(
    primary_model: str, backup_model: str
) -> None:
    primary = Script(primary_model, [text("hi", usage=SMALL_USAGE)])
    backup = Script(backup_model, [text("hi", usage=SMALL_USAGE)])

    assert isinstance(driver().agent(primary, fallback=backup, priced=False), FastroAgent)


@pytest.mark.usage_call_break
async def test_a_fallback_agent_whose_unpriced_primary_fails_is_answered_and_priced_by_its_priced_backup() -> None:
    primary = Script(UNPRICED, [http_error(503)])
    backup = Script("scripted-large", [text("a summary", usage=LARGE_USAGE)])
    contract = driver()

    answer = await contract.ask(contract.agent(primary, fallback=backup, priced=False), "summarize")

    assert (answer.output, answer.model) == ("a summary", "scripted-large")
    assert answer.cost_microcents == expected_microcents("scripted-large", LARGE_USAGE)
    primary.assert_consumed()
    backup.assert_consumed()


def test_priced_false_still_needs_every_other_script_priced() -> None:
    primary = Script(UNPRICED, [text("hi", usage=SMALL_USAGE)])
    backup = Script("scripted-other", [text("hi", usage=SMALL_USAGE)])

    with pytest.raises(ValueError, match="^scripted model 'scripted-other' has no pricebook price$"):
        driver().agent(primary, fallback=backup, priced=False)


@pytest.mark.usage_call_break
async def test_a_paced_stream_comes_back_one_chunk_per_streamed_chunk_and_a_final_chunk_with_the_answer() -> None:
    pace = Pace("greeting")
    script = Script("scripted-small", [streamed("Hello", " brave", " world", pace=pace)])
    contract = driver()

    chunks = await contract.stream(contract.agent(script), "greet me", pace=pace)

    assert [chunk.is_final for chunk in chunks] == [False, False, False, True]
    assert all(chunk.content and chunk.usage is None for chunk in chunks[:-1])
    final = chunks[-1].usage
    assert final is not None
    assert (final.content, final.model, final.input_tokens, final.output_tokens) == (
        "Hello brave world",
        "scripted-small",
        50,
        3,
    )
    assert final.cost_microcents == expected_microcents(
        "scripted-small", RequestUsage(input_tokens=50, output_tokens=3)
    )
    assert pace.received_count == 3
    assert prompts(script) == [["greet me"]]
    script.assert_consumed()


@pytest.mark.usage_call_break
async def test_an_unpaced_stream_comes_back_merged_by_the_debounce() -> None:
    script = Script("scripted-small", [streamed("Hello", " brave", " world")])
    contract = driver()

    chunks = await contract.stream(contract.agent(script), "greet me")

    assert [chunk.is_final for chunk in chunks] == [False, True]
    assert prompts(script) == [["greet me"]]
    script.assert_consumed()


async def test_a_stream_needs_an_agent_built_by_the_driver() -> None:
    script = Script("scripted-small", [streamed("hi")])

    with pytest.raises(TypeError, match="^stream needs an agent built by driver.agent\\(\\), got Script$"):
        await driver().stream(script, "hello")

    assert script.requests == []


async def test_a_stream_of_structured_output_lets_the_agent_error_through_after_its_one_request() -> None:
    script = Script("scripted-small", [streamed_structured('{"label": ', '"clear", "score": 9}')])
    contract = driver()

    with pytest.raises(UserError):
        await contract.stream(contract.agent(script, output_type=Verdict), "judge")

    assert prompts(script) == [["judge"]]
