"""The driver for the FastroAI 0.6 API."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, cast

from pydantic_ai import Agent
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.models.fallback import FallbackModel
from pydantic_ai.settings import ModelSettings

from fastroai import (
    ChatResponse,
    ConversationState,
    ConversationStatus,
    FastroAgent,
    Pipeline,
    PipelineConfig,
    SafeToolset,
    StepConfig,
    StepContext,
    StepExecutionError,
    step,
)
from tests import conftest as suite_conftest
from tests.contract.drivers.base import (
    AgentStep,
    Answer,
    Chunk,
    Failure,
    FeatureMissing,
    FunctionStep,
    Incomplete,
    Outcome,
    ToolCall,
    Usage,
)
from tests.contract.pricebook import PRICES, REAL_MODELS, UNPRICED, Price, calculator
from tests.contract.recorders import Pace
from tests.contract.scripted import Script

MISSING = object()


class View:
    def __init__(self, ctx: StepContext[Any]) -> None:
        self._ctx = ctx

    @property
    def deps(self) -> Any:
        return self._ctx.deps

    def input(self, key: str) -> Any:
        value = self._ctx.get_input(key, MISSING)
        if value is MISSING:
            raise KeyError(f"no pipeline input {key!r}")
        return value

    def dependency(self, step_id: str) -> Any:
        return self._ctx.get_dependency(step_id)

    async def ask(self, agent: object, prompt: str) -> Answer:
        if not isinstance(agent, FastroAgent):
            raise TypeError(f"a step can only ask an agent built by driver.agent(), got {type(agent).__name__}")
        return answer(await self._ctx.run(agent, prompt))


def answer(response: ChatResponse[Any]) -> Answer:
    return Answer(
        output=response.output,
        content=response.content,
        model=response.model,
        input_tokens=response.input_tokens,
        output_tokens=response.output_tokens,
        total_tokens=response.total_tokens,
        request_count=response.request_count,
        cost_microcents=response.cost_microcents,
        tool_calls=tuple(ToolCall(call["tool_name"], call["args"]) for call in response.tool_calls),
        priced=None,
    )


def function_step(spec: FunctionStep) -> Any:
    @step
    async def run(ctx: StepContext[Any]) -> Any:
        result = await spec.body(View(ctx))
        if isinstance(result, Incomplete):
            return ConversationState(
                status=ConversationStatus.INCOMPLETE, data=result.data, context=dict(result.context)
            )
        return result

    return run


def agent_step(spec: AgentStep) -> Any:
    agent = spec.agent
    if not isinstance(agent, FastroAgent):
        raise TypeError(f"an agent step needs an agent built by driver.agent(), got {type(agent).__name__}")
    if spec.as_step:
        if spec.skip is not None:
            raise ValueError("an as_step agent step can't skip, because FastroAgent.as_step always calls the model")
        return agent.as_step(lambda ctx: spec.prompt(View(ctx)))

    @step
    async def run(ctx: StepContext[Any]) -> Any:
        view = View(ctx)
        if spec.skip is not None and spec.skip(view):
            return spec.skipped
        response = await ctx.run(agent, spec.prompt(view))
        return response.output

    return run


class V0Driver:
    features: frozenset[str] = frozenset()

    def agent(
        self,
        script: Script,
        *,
        output_type: type[Any] | Sequence[type[Any]] = str,
        fallback: Script | None = None,
        temperature: float | None = None,
        timeout: int | None = None,
        max_tokens: int | None = None,
        tools: Sequence[Callable[..., Awaitable[Any]]] = (),
        priced: bool = True,
        on_before_dispatch: Callable[[], Awaitable[None]] | None = None,
        on_after_dispatch: Callable[[Exception | None], Awaitable[None]] | None = None,
        breaker: object | None = None,
        toolset: str | None = None,
        extra_prices: Mapping[str, Price] | None = None,
    ) -> FastroAgent[Any]:
        if breaker is not None:
            raise FeatureMissing("N-circuit-breaker-per-request")
        if toolset is not None and not tools:
            raise ValueError("a toolset groups the tools given, so it needs at least one")
        scripts = [script] if fallback is None else [script, fallback]
        for each in scripts:
            unpriced_allowed = not priced and each.model_name == UNPRICED
            if not unpriced_allowed and each.model_name not in PRICES and each.model_name not in REAL_MODELS:
                raise ValueError(f"scripted model {each.model_name!r} has no pricebook price")
        if not priced and all(each.model_name != UNPRICED for each in scripts):
            raise ValueError(f"priced=False needs a script on {UNPRICED!r}")
        model = script.model if fallback is None else FallbackModel(script.model, fallback.model)
        given = {"temperature": temperature, "timeout": timeout, "max_tokens": max_tokens}
        settings: dict[str, Any] = {name: value for name, value in given.items() if value is not None}
        if toolset is None:
            inner = Agent(model, output_type=output_type, tools=list(tools))
        else:
            inner = Agent(model, output_type=output_type, toolsets=[SafeToolset(list(tools), name=toolset)])
        return FastroAgent(
            agent=inner,
            cost_calculator=calculator(extra_prices),
            on_before_dispatch=on_before_dispatch,
            on_after_dispatch=on_after_dispatch,
            **settings,
        )

    def pipeline(
        self,
        steps: Mapping[str, FunctionStep | AgentStep],
        dependencies: Mapping[str, list[str]],
        *,
        output_step: str | None = None,
        step_timeouts: Mapping[str, float] | None = None,
        step_retries: Mapping[str, int] | None = None,
        timeout: float | None = None,
    ) -> Pipeline[Any, dict[str, Any], Any]:
        timeouts = dict(step_timeouts or {})
        retries = dict(step_retries or {})
        for name, given in (("timeouts", timeouts), ("retries", retries)):
            if unknown := sorted(set(given) - set(steps)):
                raise ValueError(f"step {name} name unknown steps: {unknown}")
        return Pipeline(
            name="contract",
            steps={
                step_id: function_step(spec) if isinstance(spec, FunctionStep) else agent_step(spec)
                for step_id, spec in steps.items()
            },
            dependencies=dict(dependencies),
            output_step=output_step,
            config=None if timeout is None else PipelineConfig(timeout=timeout),
            step_configs={
                step_id: StepConfig(timeout=timeouts.get(step_id), retries=retries.get(step_id, 0), retry_delay=0)
                for step_id in timeouts | retries
            },
        )

    async def run(self, pipeline: object, inputs: dict[str, Any], *, deps: Any = None) -> Outcome:
        if not isinstance(pipeline, Pipeline):
            raise TypeError(f"run needs a pipeline built by driver.pipeline(), got {type(pipeline).__name__}")
        try:
            result = await pipeline.execute(inputs, deps)
        except StepExecutionError as error:
            cause = error.original_error
            if type(cause) is TypeError and str(cause) == suite_conftest.USAGE_CALL_BREAK_MESSAGE:
                raise
            return Outcome(
                output=None,
                step_outputs={},
                step_usage={},
                total_cost_microcents=0,
                failure=Failure(step=error.step_id, cause=cause),
            )
        steps = result.usage.steps if result.usage else {}
        return Outcome(
            output=neutral(result.output),
            step_outputs={step_id: neutral(value) for step_id, value in result.step_outputs.items()},
            step_usage={
                step_id: Usage(
                    model=usage.model,
                    input_tokens=usage.input_tokens,
                    output_tokens=usage.output_tokens,
                    cache_read_tokens=usage.cache_read_tokens,
                    cache_write_tokens=usage.cache_write_tokens,
                    cost_microcents=usage.cost_microcents,
                )
                for step_id, usage in steps.items()
            },
            total_cost_microcents=result.usage.total_cost_microcents if result.usage else 0,
            stopped_early=result.stopped_early,
            state=neutral(result.conversation_state) if result.stopped_early else None,
        )

    async def ask(
        self,
        agent: object,
        prompt: str,
        *,
        model_settings: Mapping[str, Any] | None = None,
        message_history: Sequence[tuple[str, str]] = (),
    ) -> Answer:
        if not isinstance(agent, FastroAgent):
            raise TypeError(f"ask needs an agent built by driver.agent(), got {type(agent).__name__}")
        history = [message(role, content) for role, content in message_history]
        settings = None if model_settings is None else cast(ModelSettings, dict(model_settings))
        return answer(await agent.run(prompt, message_history=history or None, model_settings=settings))

    async def stream(self, agent: object, prompt: str, *, pace: Pace | None = None) -> list[Chunk]:
        if not isinstance(agent, FastroAgent):
            raise TypeError(f"stream needs an agent built by driver.agent(), got {type(agent).__name__}")
        chunks = []
        async for chunk in agent.run_stream(prompt):
            usage = None if chunk.usage_data is None else answer(chunk.usage_data)
            chunks.append(Chunk(content=chunk.content, is_final=chunk.is_final, usage=usage))
            if pace is not None and not chunk.is_final:
                pace.received()
        return chunks

    def step_records(self, outcome: Outcome) -> list[Any]:
        raise FeatureMissing("N-step-records")

    def partial_outputs(self, outcome: Outcome) -> dict[str, Any]:
        raise FeatureMissing("N-partial-outputs-on-failure")

    def usage_records(self, answer: Answer) -> list[Any]:
        raise FeatureMissing("N-usage-record-per-response")

    def circuit_breaker(self, *, threshold: int, window: float, cooldown: float, clock: Callable[[], float]) -> object:
        raise FeatureMissing("N-circuit-breaker-per-request")

    def breaker_transitions(self, breaker: object) -> list[tuple[str, str]]:
        raise FeatureMissing("N-circuit-breaker-per-request")

    def price_source(self, answer: Answer) -> str:
        raise FeatureMissing("N-price-source")


def message(role: str, content: str) -> ModelMessage:
    if role == "user":
        return ModelRequest(parts=[UserPromptPart(content)])
    if role == "assistant":
        return ModelResponse(parts=[TextPart(content)])
    raise ValueError(f"a history message is from 'user' or 'assistant', got {role!r}")


def neutral(value: Any) -> Any:
    if isinstance(value, ConversationState) and value.status == ConversationStatus.INCOMPLETE:
        return Incomplete(data=value.data, context=dict(value.context))
    return value
