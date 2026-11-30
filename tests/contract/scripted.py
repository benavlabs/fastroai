"""FunctionModels that answer from a fixed script and record every request they get."""

import dataclasses
import json
from collections.abc import AsyncIterator, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NoReturn

from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponsePart,
    RetryPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, DeltaToolCalls, FunctionModel
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from tests.contract.pricebook import REAL_MODELS
from tests.contract.recorders import Intervals, Meeting, Pace


class ScriptError(Exception):
    """A scripted model got a request its script can't answer."""


@dataclass(frozen=True)
class Reply:
    kind: Literal["text", "tool_calls", "structured"]
    content: str | tuple[tuple[str, dict[str, Any] | str], ...] | dict[str, Any]
    usage: RequestUsage
    meet: Meeting | None = None
    span: tuple[Intervals, str] | None = None

    def __post_init__(self) -> None:
        if not self.usage.has_values():
            raise ValueError("a scripted reply needs non-zero usage, or FunctionModel replaces it with an estimate")
        object.__setattr__(self, "usage", dataclasses.replace(self.usage))


def text(
    content: str, *, usage: RequestUsage, meet: Meeting | None = None, span: tuple[Intervals, str] | None = None
) -> Reply:
    return Reply("text", content, usage, meet, span)


def tool_calls(*calls: tuple[str, dict[str, Any] | str], usage: RequestUsage) -> Reply:
    if not calls:
        raise ValueError("a tool_calls reply needs at least one tool call")
    for name, args in calls:
        checked_args(name, args)
    return Reply("tool_calls", calls, usage)


def checked_args(name: str, args: dict[str, Any] | str) -> None:
    if isinstance(args, str) and not isinstance(json_object(args), dict):
        raise ValueError(f"tool call {name!r} has string args that are not a JSON object: {args}")


def json_object(args: str) -> Any:
    try:
        return json.loads(args)
    except json.JSONDecodeError:
        return None


def structured(
    output: dict[str, Any],
    *,
    usage: RequestUsage,
    meet: Meeting | None = None,
    span: tuple[Intervals, str] | None = None,
) -> Reply:
    return Reply("structured", output, usage, meet, span)


@dataclass(frozen=True)
class HTTPError:
    status: int

    def __post_init__(self) -> None:
        if self.status not in (503, 400):
            raise ValueError(f"a scripted HTTP error is a 503 or 400, got {self.status}")


def http_error(status: int) -> HTTPError:
    return HTTPError(status)


@dataclass(frozen=True)
class Streamed:
    chunks: tuple[str, ...]
    pace: Pace | None = None
    structured: bool = False
    tool_call: tuple[str, dict[str, Any] | str] | None = None

    def __post_init__(self) -> None:
        if not self.chunks:
            raise ValueError("a streamed reply needs at least one chunk")


def streamed(
    *chunks: str, pace: Pace | None = None, tool_call: tuple[str, dict[str, Any] | str] | None = None
) -> Streamed:
    if tool_call is not None:
        checked_args(*tool_call)
    return Streamed(chunks, pace, tool_call=tool_call)


def streamed_structured(*fragments: str, pace: Pace | None = None) -> Streamed:
    if not isinstance(json_object("".join(fragments)), dict):
        raise ValueError(f"a streamed structured reply's fragments must join into a JSON object, got {fragments!r}")
    return Streamed(fragments, pace, structured=True)


@dataclass(frozen=True)
class Request:
    model_name: str
    settings: ModelSettings | None
    messages: list[ModelMessage]

    def _sent(self) -> list[Any]:
        last = self.messages[-1] if self.messages else None
        return list(last.parts) if isinstance(last, ModelRequest) else []

    def tool_returns(self) -> list[tuple[str, Any]]:
        return [
            (part.tool_name, part.content)
            for part in self._sent()
            if isinstance(part, ToolReturnPart) and getattr(part, "outcome", None) != "retried"
        ]

    def retry_prompts(self) -> list[tuple[str | None, Any]]:
        return [
            (part.tool_name, part.content)
            for part in self._sent()
            if isinstance(part, RetryPromptPart)
            or (isinstance(part, ToolReturnPart) and getattr(part, "outcome", None) == "retried")
        ]


class Script:
    def __init__(
        self, model_name: str, replies: Sequence[Reply | HTTPError | Streamed], *, provider: str | None = None
    ) -> None:
        scripted = bool(model_name) and model_name == model_name.lower() and not set(":/") & set(model_name)
        if not scripted and model_name not in REAL_MODELS:
            raise ValueError(
                f"a scripted model name must be lowercase with no ':' or '/', or a listed real model id, got {model_name!r}"
            )
        if provider is not None and any(isinstance(reply, Streamed) for reply in replies):
            raise ValueError("a script with a provider can only send non-streamed replies")
        self.model_name = model_name
        self.provider = provider
        self.replies = list(replies)
        self.requests: list[Request] = []
        self.errors: list[str] = []
        self.model = FunctionModel(self._respond, stream_function=self._stream, model_name=model_name)

    def _next(self, messages: list[ModelMessage], info: AgentInfo, *, stream: bool) -> tuple[int, Reply | Streamed]:
        settings = None if info.model_settings is None else ModelSettings(**info.model_settings)
        self.requests.append(Request(self.model_name, settings, messages))
        number = len(self.requests)
        if number > len(self.replies):
            self._fail(f"request {number} ran past the {len(self.replies)} scripted replies")
        reply = self.replies[number - 1]
        if isinstance(reply, HTTPError):
            raise ModelHTTPError(
                reply.status, self.model_name, {"error": f"scripted {reply.status} on request {number}"}
            )
        if isinstance(reply, Streamed) != stream:
            if stream:
                self._fail(f"request {number} is streamed but its scripted reply is not")
            self._fail(f"request {number} is not streamed but its scripted reply is")
        return number, reply

    async def _respond(self, messages: list[ModelMessage], info: AgentInfo) -> ModelResponse:
        number, reply = self._next(messages, info, stream=False)
        assert isinstance(reply, Reply)
        if reply.span is None:
            return await self._answer(reply, info, number)
        intervals, name = reply.span
        async with intervals.span(name):
            return await self._answer(reply, info, number)

    async def _answer(self, reply: Reply, info: AgentInfo, number: int) -> ModelResponse:
        if reply.meet is not None:
            try:
                await reply.meet.arrive()
            except AssertionError as error:
                self._fail(f"request {number}: {error}")
        return ModelResponse(parts=self._parts(reply, info, number), usage=reply.usage, provider_name=self.provider)

    async def _stream(self, messages: list[ModelMessage], info: AgentInfo) -> AsyncIterator[str | DeltaToolCalls]:
        number, reply = self._next(messages, info, stream=True)
        assert isinstance(reply, Streamed)
        if reply.structured and len(info.output_tools) != 1:
            self._fail(
                f"request {number} has a structured stream, which needs 1 output tool, not {len(info.output_tools)}"
            )
        for position, chunk in enumerate(reply.chunks, start=1):
            if position > 1 and reply.pace is not None:
                try:
                    await reply.pace.before(position)
                except AssertionError as error:
                    self._fail(f"request {number}: {error}")
            if reply.structured:
                first = position == 1
                yield {
                    0: DeltaToolCall(
                        name=info.output_tools[0].name if first else None,
                        json_args=chunk,
                        tool_call_id=f"call-{number}-1" if first else None,
                    )
                }
            else:
                yield chunk
        if reply.tool_call is not None:
            name, args = reply.tool_call
            yield {
                0: DeltaToolCall(
                    name=name,
                    json_args=args if isinstance(args, str) else json.dumps(args),
                    tool_call_id=f"call-{number}-1",
                )
            }

    def _parts(self, reply: Reply, info: AgentInfo, number: int) -> list[ModelResponsePart]:
        if reply.kind == "text":
            assert isinstance(reply.content, str)
            return [TextPart(reply.content)]
        if reply.kind == "tool_calls":
            assert isinstance(reply.content, tuple)
            return [
                ToolCallPart(name, args, tool_call_id=f"call-{number}-{position}")
                for position, (name, args) in enumerate(reply.content, start=1)
            ]
        assert isinstance(reply.content, dict)
        if len(info.output_tools) != 1:
            self._fail(
                f"request {number} has a structured reply, which needs 1 output tool, not {len(info.output_tools)}"
            )
        return [ToolCallPart(info.output_tools[0].name, reply.content, tool_call_id=f"call-{number}-1")]

    def _fail(self, message: str) -> NoReturn:
        self.errors.append(message)
        raise ScriptError(message)

    def assert_consumed(self) -> None:
        assert not self.errors, self.errors
        assert len(self.requests) == len(self.replies), (
            f"{len(self.requests)} requests for {len(self.replies)} scripted replies"
        )
