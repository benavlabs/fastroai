"""C2: a chunked agent step.

Locks what a media-processing worker relies on: one step asks a structured-output agent that falls back to a second
model, once per chunk of a transcript, and skips a chunk whose answer never validates while keeping the others. The
loop deliberately catches only UnexpectedModelBehavior, not Exception as the media-processing worker does, so the
TypeError that reading usage raises on pydantic-ai 2.0 to 2.63 isn't swallowed.
"""

from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai.exceptions import UnexpectedModelBehavior
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.usage import RequestUsage

from tests.contract.drivers.base import Answer, Driver, FunctionStep, StepView
from tests.contract.pricebook import expected_microcents
from tests.contract.scripted import Script, http_error, structured

CHUNKS = ["chunk 1", "chunk 2", "chunk 3", "chunk 4"]
CHUNK_1_USAGE = RequestUsage(input_tokens=400, output_tokens=40)
CHUNK_2_PRIMARY_USAGE = RequestUsage(input_tokens=500, output_tokens=30)
CHUNK_2_BACKUP_USAGE = RequestUsage(input_tokens=600, output_tokens=50)
CHUNK_3_FIRST_USAGE = RequestUsage(input_tokens=450, output_tokens=25)
CHUNK_3_RETRY_USAGE = RequestUsage(input_tokens=520, output_tokens=25)
CHUNK_4_USAGE = RequestUsage(input_tokens=380, output_tokens=35)


class Finding(BaseModel):
    label: str
    start: int


class ChunkedAnalysis:
    def __init__(self, driver: Driver) -> None:
        self.primary = Script(
            "scripted-small",
            [
                structured({"label": "false start", "start": 3}, usage=CHUNK_1_USAGE),
                structured({"label": "filler"}, usage=CHUNK_2_PRIMARY_USAGE),
                http_error(503),
                structured({"start": 1}, usage=CHUNK_3_FIRST_USAGE),
                structured({"label": "pause"}, usage=CHUNK_3_RETRY_USAGE),
                structured({"label": "repeat", "start": 7}, usage=CHUNK_4_USAGE),
            ],
        )
        self.backup = Script(
            "scripted-large", [structured({"label": "filler", "start": 12}, usage=CHUNK_2_BACKUP_USAGE)]
        )
        self.agent = driver.agent(self.primary, output_type=Finding, fallback=self.backup)
        self.asked: list[str] = []
        self.answers: dict[str, Answer] = {}
        self.skipped: list[str] = []
        self.steps = {"detect": FunctionStep(self.detect)}

    async def detect(self, view: StepView) -> list[Finding]:
        findings = []
        for chunk in view.input("chunks"):
            self.asked.append(chunk)
            try:
                answer = await view.ask(self.agent, f"Find disfluencies in: {chunk}")
            except UnexpectedModelBehavior:
                self.skipped.append(chunk)
                continue
            self.answers[chunk] = answer
            findings.append(answer.output)
        return findings


def first_prompts(script: Script) -> list[Any]:
    return [
        part.content
        for request in script.requests
        for message in request.messages[:1]
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


async def analyze(driver: Driver) -> tuple[ChunkedAnalysis, Any]:
    analysis = ChunkedAnalysis(driver)
    outcome = await driver.run(driver.pipeline(analysis.steps, {}), {"chunks": CHUNKS})
    return analysis, outcome


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_each_chunk_is_asked_once_and_a_chunk_that_never_validates_is_skipped(driver: Driver) -> None:
    analysis, outcome = await analyze(driver)

    assert outcome.failure is None
    assert outcome.output == [
        Finding(label="false start", start=3),
        Finding(label="filler", start=12),
        Finding(label="repeat", start=7),
    ]
    assert analysis.asked == CHUNKS
    assert analysis.skipped == ["chunk 3"]
    assert {chunk: (answer.model, answer.request_count) for chunk, answer in analysis.answers.items()} == {
        "chunk 1": ("scripted-small", 1),
        "chunk 2": ("scripted-large", 2),
        "chunk 4": ("scripted-small", 1),
    }
    assert analysis.answers["chunk 1"].cost_microcents == expected_microcents("scripted-small", CHUNK_1_USAGE)
    assert analysis.answers["chunk 4"].cost_microcents == expected_microcents("scripted-small", CHUNK_4_USAGE)
    assert (len(analysis.primary.requests), len(analysis.backup.requests)) == (6, 1)
    assert first_prompts(analysis.primary) == [f"Find disfluencies in: chunk {number}" for number in (1, 2, 2, 3, 3, 4)]
    assert first_prompts(analysis.backup) == ["Find disfluencies in: chunk 2"]
    analysis.primary.assert_consumed()
    analysis.backup.assert_consumed()


@pytest.mark.fix("F1-each-response-priced-with-its-own-model", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_a_chunk_answered_by_two_models_is_priced_per_response(driver: Driver) -> None:
    analysis, _ = await analyze(driver)

    assert analysis.answers["chunk 2"].cost_microcents == expected_microcents(
        "scripted-small", CHUNK_2_PRIMARY_USAGE
    ) + expected_microcents("scripted-large", CHUNK_2_BACKUP_USAGE)


@pytest.mark.fix("F12-failed-chunk-usage-recorded", release="1.0.0", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_the_tokens_of_a_skipped_chunk_count_in_the_step_usage(driver: Driver) -> None:
    _, outcome = await analyze(driver)

    usages = [
        CHUNK_1_USAGE,
        CHUNK_2_PRIMARY_USAGE,
        CHUNK_2_BACKUP_USAGE,
        CHUNK_3_FIRST_USAGE,
        CHUNK_3_RETRY_USAGE,
        CHUNK_4_USAGE,
    ]
    usage = outcome.step_usage["detect"]
    assert (usage.input_tokens, usage.output_tokens) == (
        sum(each.input_tokens for each in usages),
        sum(each.output_tokens for each in usages),
    )
