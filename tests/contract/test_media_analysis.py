"""C1: a media-analysis DAG.

Locks what a media-processing worker relies on: a load step and a transcription agent feed five detectors and
enrichers that run in parallel, two of which skip themselves when the input says there is nothing to check; a
validation step and a five-way build fan in; progress is reported through deps; and per-step usage, models and the
total cost come back exact.
"""

import asyncio
from typing import Any

import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.usage import RequestUsage

from tests.contract.drivers.base import AgentStep, Driver, FunctionStep, StepView, Usage
from tests.contract.pricebook import expected_microcents
from tests.contract.recorders import Gate, Intervals, Meeting, Progress
from tests.contract.scripted import Script, text

TRANSCRIBE_USAGE = RequestUsage(input_tokens=1_000, output_tokens=200, cache_read_tokens=400)
FALSE_STARTS_USAGE = RequestUsage(input_tokens=1_200, output_tokens=60, cache_write_tokens=200)
PROFANITY_USAGE = RequestUsage(input_tokens=1_200, output_tokens=30)
TRANSCRIPT = "we ship on friday"
DEPENDENCIES = {
    "transcribe": ["load"],
    "silences": ["transcribe"],
    "false_starts": ["transcribe"],
    "profanity": ["transcribe"],
    "pauses": ["transcribe"],
    "assets": ["transcribe"],
    "validate": ["silences", "false_starts"],
    "build": ["transcribe", "validate", "profanity", "pauses", "assets"],
    "persist": ["build"],
}
DETECTORS = ["silences", "false_starts", "profanity", "pauses", "assets"]


def skips_audio_checks(view: StepView) -> bool:
    return bool(view.input("skip_audio_checks"))


class MediaAnalysis:
    def __init__(self, driver: Driver, *, skip_audio_checks: bool, persist_gate: Gate | None = None) -> None:
        self.intervals = Intervals()
        self.meeting = Meeting("detectors", parties=3 if skip_audio_checks else 5)
        self.transcriber = Script("scripted-small", [text(TRANSCRIPT, usage=TRANSCRIBE_USAGE)])
        false_starts = (
            []
            if skip_audio_checks
            else [
                text(
                    "1 false start",
                    usage=FALSE_STARTS_USAGE,
                    meet=self.meeting,
                    span=(self.intervals, "false_starts"),
                )
            ]
        )
        self.false_starts = Script("scripted-large", false_starts)
        self.profanity = Script(
            "scripted-small",
            [text("no profanity", usage=PROFANITY_USAGE, meet=self.meeting, span=(self.intervals, "profanity"))],
        )
        self.persist_gate = persist_gate
        self.steps: dict[str, FunctionStep | AgentStep] = {
            "load": FunctionStep(self.load),
            "transcribe": AgentStep(
                driver.agent(self.transcriber), lambda view: f"Transcribe: {', '.join(view.dependency('load'))}"
            ),
            "silences": FunctionStep(self.silences),
            "false_starts": AgentStep(
                driver.agent(self.false_starts),
                lambda view: f"Find false starts in: {view.dependency('transcribe')}",
                skip=skips_audio_checks,
                skipped="",
            ),
            "profanity": AgentStep(
                driver.agent(self.profanity), lambda view: f"Find profanity in: {view.dependency('transcribe')}"
            ),
            "pauses": FunctionStep(self.pauses),
            "assets": FunctionStep(self.assets),
            "validate": FunctionStep(self.validate),
            "build": FunctionStep(self.build),
            "persist": FunctionStep(self.persist),
        }

    async def load(self, view: StepView) -> list[str]:
        async with self.intervals.span("load"):
            await view.deps.publish("load", 10)
            return view.input("media").split()

    async def silences(self, view: StepView) -> list[float]:
        if view.input("skip_audio_checks"):
            return []
        async with self.intervals.span("silences"):
            await self.meeting.arrive()
            return [1.5, 4.0]

    async def pauses(self, view: StepView) -> list[float]:
        async with self.intervals.span("pauses"):
            await self.meeting.arrive()
            return [2.5]

    async def assets(self, view: StepView) -> list[str]:
        async with self.intervals.span("assets"):
            await self.meeting.arrive()
            return ["logo", "music"]

    async def validate(self, view: StepView) -> dict[str, Any]:
        async with self.intervals.span("validate"):
            await view.deps.publish("validate", 70)
            return {"silences": view.dependency("silences"), "false_starts": view.dependency("false_starts")}

    async def build(self, view: StepView) -> str:
        async with self.intervals.span("build"):
            await view.deps.publish("build", 90)
            validated = view.dependency("validate")
            return (
                f"{view.dependency('transcribe')}"
                f" | silences={len(validated['silences'])}"
                f" | false_starts={validated['false_starts'] or 'skipped'}"
                f" | {view.dependency('profanity')}"
                f" | pauses={len(view.dependency('pauses'))}"
                f" | assets={','.join(view.dependency('assets'))}"
            )

    async def persist(self, view: StepView) -> str:
        async with self.intervals.span("persist"):
            if self.persist_gate is not None:
                await self.persist_gate.wait()
            await view.deps.publish("persist", 100)
            return f"saved: {view.dependency('build')}"


def prompts(script: Script) -> list[Any]:
    return [
        part.content
        for request in script.requests
        for message in request.messages
        if isinstance(message, ModelRequest)
        for part in message.parts
        if isinstance(part, UserPromptPart)
    ]


def usage(model: str, request: RequestUsage) -> Usage:
    return Usage(
        model=model,
        input_tokens=request.input_tokens,
        output_tokens=request.output_tokens,
        cache_read_tokens=request.cache_read_tokens,
        cache_write_tokens=request.cache_write_tokens,
        cost_microcents=expected_microcents(model, request),
    )


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_the_full_analysis_runs_detectors_in_parallel_and_reports_exact_usage_cost_and_progress(
    driver: Driver,
) -> None:
    analysis = MediaAnalysis(driver, skip_audio_checks=False)
    progress = Progress()
    pipeline = driver.pipeline(
        analysis.steps, DEPENDENCIES, step_timeouts={"transcribe": 5.0, "false_starts": 5.0, "profanity": 5.0}
    )

    outcome = await driver.run(pipeline, {"media": "intro body outro", "skip_audio_checks": False}, deps=progress)

    build = f"{TRANSCRIPT} | silences=2 | false_starts=1 false start | no profanity | pauses=1 | assets=logo,music"
    assert outcome.failure is None
    assert outcome.output == f"saved: {build}"
    assert outcome.step_outputs == {
        "load": ["intro", "body", "outro"],
        "transcribe": TRANSCRIPT,
        "silences": [1.5, 4.0],
        "false_starts": "1 false start",
        "profanity": "no profanity",
        "pauses": [2.5],
        "assets": ["logo", "music"],
        "validate": {"silences": [1.5, 4.0], "false_starts": "1 false start"},
        "build": build,
        "persist": f"saved: {build}",
    }
    assert outcome.step_usage == {
        "transcribe": usage("scripted-small", TRANSCRIBE_USAGE),
        "false_starts": usage("scripted-large", FALSE_STARTS_USAGE),
        "profanity": usage("scripted-small", PROFANITY_USAGE),
    }
    assert [outcome.step_usage[step].cost_microcents for step in ("transcribe", "false_starts", "profanity")] == [
        600 * 3 + 200 * 15 + 400 * 1,
        1_000 * 5 + 60 * 25 + 200 * 7,
        1_200 * 3 + 30 * 15,
    ]
    assert outcome.total_cost_microcents == 5_200 + 7_900 + 4_050
    assert progress.events == [("load", 10), ("validate", 70), ("build", 90), ("persist", 100)]
    analysis.intervals.assert_overlap(*DETECTORS)
    for detector in DETECTORS:
        analysis.intervals.assert_order("load", detector, "validate", "build", "persist")
    assert prompts(analysis.transcriber) == ["Transcribe: intro, body, outro"]
    assert prompts(analysis.false_starts) == [f"Find false starts in: {TRANSCRIPT}"]
    assert prompts(analysis.profanity) == [f"Find profanity in: {TRANSCRIPT}"]
    for script in (analysis.transcriber, analysis.false_starts, analysis.profanity):
        script.assert_consumed()


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_skipped_detectors_make_no_requests_and_the_build_still_gets_their_empty_values(driver: Driver) -> None:
    analysis = MediaAnalysis(driver, skip_audio_checks=True)
    progress = Progress()
    pipeline = driver.pipeline(analysis.steps, DEPENDENCIES)

    outcome = await driver.run(pipeline, {"media": "intro body outro", "skip_audio_checks": True}, deps=progress)

    build = f"{TRANSCRIPT} | silences=0 | false_starts=skipped | no profanity | pauses=1 | assets=logo,music"
    assert outcome.failure is None
    assert outcome.output == f"saved: {build}"
    assert (outcome.step_outputs["silences"], outcome.step_outputs["false_starts"]) == ([], "")
    assert outcome.step_outputs["validate"] == {"silences": [], "false_starts": ""}
    assert outcome.step_outputs["build"] == build
    assert analysis.false_starts.requests == []
    assert set(outcome.step_usage) == {"transcribe", "profanity"}
    assert outcome.total_cost_microcents == 5_200 + 4_050
    assert progress.events == [("load", 10), ("validate", 70), ("build", 90), ("persist", 100)]
    analysis.intervals.assert_overlap("profanity", "pauses", "assets")
    for script in (analysis.transcriber, analysis.false_starts, analysis.profanity):
        script.assert_consumed()


@pytest.mark.fix("F10-step-timeout-bounds-the-step-body", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_a_step_timeout_bounds_the_body_of_a_function_step(driver: Driver) -> None:
    analysis = MediaAnalysis(driver, skip_audio_checks=False, persist_gate=Gate("persist", bound=0.3))
    pipeline = driver.pipeline(analysis.steps, DEPENDENCIES, step_timeouts={"persist": 0.05})
    loop = asyncio.get_running_loop()
    started = loop.time()

    outcome = await driver.run(pipeline, {"media": "intro body outro", "skip_audio_checks": False}, deps=Progress())

    assert outcome.failure is not None
    assert outcome.failure.step == "persist"
    assert type(outcome.failure.cause) is TimeoutError
    assert loop.time() - started < 0.25


@pytest.mark.fix("F10-pipeline-timeout-bounds-the-run", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_the_pipeline_timeout_bounds_the_whole_run(driver: Driver) -> None:
    analysis = MediaAnalysis(driver, skip_audio_checks=False, persist_gate=Gate("persist", bound=0.3))
    pipeline = driver.pipeline(analysis.steps, DEPENDENCIES, step_timeouts={"persist": 1.0}, timeout=0.1)
    loop = asyncio.get_running_loop()
    started = loop.time()

    outcome = await driver.run(pipeline, {"media": "intro body outro", "skip_audio_checks": False}, deps=Progress())

    assert outcome.failure is not None
    assert type(outcome.failure.cause) is TimeoutError
    assert loop.time() - started < 0.25
    assert "persist" in analysis.intervals.ends


@pytest.mark.new("N-step-records", since="1.0.0")
@pytest.mark.usage_call_break
async def test_each_agent_call_leaves_a_record_attributed_to_its_step(driver: Driver) -> None:
    analysis = MediaAnalysis(driver, skip_audio_checks=False)
    pipeline = driver.pipeline(analysis.steps, DEPENDENCIES)

    outcome = await driver.run(pipeline, {"media": "intro body outro", "skip_audio_checks": False}, deps=Progress())

    records = driver.step_records(outcome)
    assert sorted((record.step, record.model, record.cost_microcents) for record in records) == [
        ("false_starts", "scripted-large", 7_900),
        ("profanity", "scripted-small", 4_050),
        ("transcribe", "scripted-small", 5_200),
    ]
