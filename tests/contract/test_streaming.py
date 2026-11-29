"""C9: a streamed answer.

Locks what a chat SaaS template relies on: a streamed answer ends with a final chunk that carries the usage and the
cost the template stores. The fixes ask that each chunk carries only its delta, that structured output streams its
partials instead of raising, and that a stream whose model calls a tool after its text runs the tool once and streams
the reply to its result.
"""

import pytest
from pydantic import BaseModel
from pydantic_ai.exceptions import UserError
from pydantic_ai.usage import RequestUsage

from tests.contract.drivers.base import Chunk, Driver
from tests.contract.pricebook import expected_microcents
from tests.contract.recorders import Pace
from tests.contract.scripted import Script, streamed, streamed_structured

WORDS = ("Hello", " brave", " world")


async def paced_greeting(driver: Driver) -> tuple[Script, list[Chunk]]:
    pace = Pace("greeting")
    script = Script("scripted-small", [streamed(*WORDS, pace=pace)])
    chunks = await driver.stream(driver.agent(script), "greet me", pace=pace)
    script.assert_consumed()
    return script, chunks


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_the_final_chunk_carries_the_usage_and_its_price(driver: Driver) -> None:
    _, chunks = await paced_greeting(driver)

    assert [chunk.is_final for chunk in chunks] == [False] * len(WORDS) + [True]
    for chunk, word in zip(chunks[:-1], WORDS, strict=True):
        assert chunk.content.endswith(word.strip())
    final = chunks[-1].usage
    assert final is not None
    assert final.content == "".join(WORDS)
    assert final.cost_microcents == expected_microcents(
        "scripted-small", RequestUsage(input_tokens=final.input_tokens, output_tokens=final.output_tokens)
    )
    assert (final.input_tokens, final.output_tokens) == (50, len(WORDS))


@pytest.mark.fix("F7-stream-content-is-delta", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_each_chunk_carries_only_its_delta(driver: Driver) -> None:
    _, chunks = await paced_greeting(driver)

    deltas = [chunk.content for chunk in chunks if not chunk.is_final]
    assert len(deltas) >= 2
    assert deltas == list(WORDS)


class Note(BaseModel):
    text: str


@pytest.mark.fix("F7-structured-output-streams", release="0.6.2", raises=UserError)
async def test_structured_output_streams_its_partials(driver: Driver) -> None:
    pace = Pace("note")
    script = Script("scripted-small", [streamed_structured('{"text": "Hel', "lo wor", 'ld"}', pace=pace)])

    chunks = await driver.stream(driver.agent(script, output_type=Note), "note it", pace=pace)

    assert len([chunk for chunk in chunks if not chunk.is_final]) >= 2
    final = chunks[-1].usage
    assert final is not None
    assert final.output == Note(text="Hello world")


@pytest.mark.fix("V2-stream-completes-tool-loop", release="0.7.0", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_a_tool_called_after_the_text_runs_once_and_its_result_reaches_the_streamed_reply(
    driver: Driver,
) -> None:
    script = Script(
        "scripted-small",
        [streamed("Checking", tool_call=("lookup", {"code": "A1"})), streamed("Found", " A1")],
    )
    ran = []

    async def lookup(code: str) -> str:
        ran.append(code)
        return f"found {code}"

    chunks = await driver.stream(driver.agent(script, tools=[lookup]), "look up A1")

    assert ran == ["A1"]
    final = chunks[-1].usage
    assert final is not None
    assert final.content == "Found A1"
    script.assert_consumed()
