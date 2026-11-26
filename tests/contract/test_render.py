"""C4: a render DAG of three non-agent steps.

Locks what a render worker relies on: when a step raises a domain error the run reports which step failed and the
error itself, later steps never start, and an outer task-level deadline around the run cancels it promptly.
"""

import asyncio

import pytest

from tests.contract.drivers.base import Driver, FunctionStep, StepView
from tests.contract.recorders import Gate, Intervals

DEPENDENCIES = {"apply_cuts": ["download_clips"], "upload_export": ["apply_cuts"]}


class RenderError(Exception):
    pass


class Render:
    def __init__(self, *, cut_gate: Gate | None = None) -> None:
        self.intervals = Intervals()
        self.cut_gate = cut_gate
        self.error = RenderError("clip 2 is corrupt")
        self.steps: dict[str, FunctionStep] = {
            "download_clips": FunctionStep(self.download_clips),
            "apply_cuts": FunctionStep(self.apply_cuts),
            "upload_export": FunctionStep(self.upload_export),
        }

    async def download_clips(self, view: StepView) -> list[str]:
        async with self.intervals.span("download_clips"):
            return view.input("clips")

    async def apply_cuts(self, view: StepView) -> str:
        async with self.intervals.span("apply_cuts"):
            if self.cut_gate is not None:
                await self.cut_gate.wait()
            clips = view.dependency("download_clips")
            if "corrupt" in clips:
                raise self.error
            return "+".join(clips)

    async def upload_export(self, view: StepView) -> str:
        async with self.intervals.span("upload_export"):
            return f"exports/{view.dependency('apply_cuts')}.mp4"


@pytest.mark.keep
async def test_a_render_that_succeeds_uploads_the_cut_export(driver: Driver) -> None:
    render = Render()

    outcome = await driver.run(driver.pipeline(render.steps, DEPENDENCIES), {"clips": ["intro", "body"]})

    assert outcome.failure is None
    assert outcome.output == "exports/intro+body.mp4"
    assert outcome.step_outputs == {
        "download_clips": ["intro", "body"],
        "apply_cuts": "intro+body",
        "upload_export": "exports/intro+body.mp4",
    }
    render.intervals.assert_order("download_clips", "apply_cuts", "upload_export")


@pytest.mark.keep
async def test_a_domain_error_names_the_failing_step_and_stops_later_steps(driver: Driver) -> None:
    render = Render()

    outcome = await driver.run(driver.pipeline(render.steps, DEPENDENCIES), {"clips": ["intro", "corrupt"]})

    assert outcome.failure is not None
    assert outcome.failure.step == "apply_cuts"
    assert outcome.failure.cause is render.error
    render.intervals.assert_order("download_clips", "apply_cuts")
    assert set(render.intervals.starts) == {"download_clips", "apply_cuts"}


@pytest.mark.keep
async def test_an_outer_deadline_around_the_run_cancels_it_before_later_steps_start(driver: Driver) -> None:
    render = Render(cut_gate=Gate("cuts", bound=5.0))
    pipeline = driver.pipeline(render.steps, DEPENDENCIES)
    loop = asyncio.get_running_loop()
    started = loop.time()

    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.1):
            await driver.run(pipeline, {"clips": ["intro", "body"]})

    assert 0.1 <= loop.time() - started < 0.5
    assert set(render.intervals.starts) == {"download_clips", "apply_cuts"}
    assert set(render.intervals.ends) == {"download_clips", "apply_cuts"}


@pytest.mark.fix("F10-pipeline-timeout-bounds-the-run", release="0.6.2", raises=AssertionError)
async def test_the_pipeline_timeout_bounds_the_whole_render(driver: Driver) -> None:
    render = Render(cut_gate=Gate("cuts", bound=0.3))
    pipeline = driver.pipeline(render.steps, DEPENDENCIES, step_timeouts={"apply_cuts": 1.0}, timeout=0.1)
    loop = asyncio.get_running_loop()
    started = loop.time()

    outcome = await driver.run(pipeline, {"clips": ["intro", "body"]})

    assert outcome.failure is not None
    assert type(outcome.failure.cause) is TimeoutError
    assert loop.time() - started < 0.25
    assert "upload_export" not in render.intervals.starts
    assert "apply_cuts" in render.intervals.ends


@pytest.mark.new("N-partial-outputs-on-failure", since="1.0.0")
async def test_a_failed_render_returns_the_outputs_of_the_steps_that_finished(driver: Driver) -> None:
    render = Render()

    outcome = await driver.run(driver.pipeline(render.steps, DEPENDENCIES), {"clips": ["intro", "corrupt"]})

    assert driver.partial_outputs(outcome) == {"download_clips": ["intro", "corrupt"]}
