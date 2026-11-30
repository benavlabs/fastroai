"""The protocol every contract scenario is written against, and the neutral types it speaks."""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from tests.contract.pricebook import Price
from tests.contract.recorders import Pace
from tests.contract.scripted import Script


class FeatureMissing(Exception):  # noqa: N818
    """The driver under test lacks a capability the scenario asks for."""


@dataclass(frozen=True)
class ToolCall:
    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class Answer:
    output: Any
    content: str
    model: str | None
    input_tokens: int
    output_tokens: int
    total_tokens: int
    request_count: int
    cost_microcents: int
    tool_calls: tuple[ToolCall, ...]
    priced: bool | None


@dataclass(frozen=True)
class Chunk:
    content: str
    is_final: bool
    usage: Answer | None


class StepView(Protocol):
    @property
    def deps(self) -> Any: ...

    def input(self, key: str) -> Any: ...

    def dependency(self, step_id: str) -> Any: ...

    async def ask(self, agent: object, prompt: str) -> Answer: ...


@dataclass(frozen=True)
class FunctionStep:
    body: Callable[[StepView], Awaitable[Any]]


@dataclass(frozen=True)
class AgentStep:
    agent: object
    prompt: Callable[[StepView], str]
    as_step: bool = False
    skip: Callable[[StepView], bool] | None = None
    skipped: Any = None


@dataclass(frozen=True)
class Usage:
    model: str | None
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    cost_microcents: int


@dataclass(frozen=True)
class Incomplete:
    data: Any = None
    context: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Failure:
    step: str
    cause: BaseException


@dataclass(frozen=True)
class Outcome:
    output: Any
    step_outputs: dict[str, Any]
    step_usage: dict[str, Usage]
    total_cost_microcents: int
    failure: Failure | None = None
    stopped_early: bool = False
    state: Incomplete | None = None


class Driver(Protocol):
    features: frozenset[str]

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
    ) -> object: ...

    def pipeline(
        self,
        steps: Mapping[str, FunctionStep | AgentStep],
        dependencies: Mapping[str, list[str]],
        *,
        output_step: str | None = None,
        step_timeouts: Mapping[str, float] | None = None,
        step_retries: Mapping[str, int] | None = None,
        timeout: float | None = None,
    ) -> object: ...

    async def run(self, pipeline: object, inputs: dict[str, Any], *, deps: Any = None) -> Outcome: ...

    async def ask(
        self,
        agent: object,
        prompt: str,
        *,
        model_settings: Mapping[str, Any] | None = None,
        message_history: Sequence[tuple[str, str]] = (),
    ) -> Answer: ...

    async def stream(self, agent: object, prompt: str, *, pace: Pace | None = None) -> list[Chunk]: ...

    def step_records(self, outcome: Outcome) -> list[Any]: ...

    def partial_outputs(self, outcome: Outcome) -> dict[str, Any]: ...

    def usage_records(self, answer: Answer) -> list[Any]: ...

    def circuit_breaker(
        self, *, threshold: int, window: float, cooldown: float, clock: Callable[[], float]
    ) -> object: ...

    def breaker_transitions(self, breaker: object) -> list[tuple[str, str]]: ...

    def price_source(self, answer: Answer) -> str: ...
