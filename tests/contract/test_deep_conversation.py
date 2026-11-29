"""C7: a deep conversation turn.

Locks what a chat SaaS template relies on: an analysis agent feeds a thinking step and a research agent in
parallel, a composing agent built with as_step drafts the answer, and a refining step reads the analysis it never
declared as a dependency. A vague prompt stops the turn early with the partial state the caller asks the user about,
either in the thinking step or, as the template does it, in the analysis step itself, which then stops the turn alone
on the first level before any other step runs.
"""

from typing import Any

import pytest
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.usage import RequestUsage

from tests.contract.drivers.base import AgentStep, Driver, FunctionStep, Incomplete, StepView, Usage
from tests.contract.pricebook import expected_microcents
from tests.contract.scripted import Script, text

ANALYZE_USAGE = RequestUsage(input_tokens=300, output_tokens=20)
RESEARCH_USAGE = RequestUsage(input_tokens=900, output_tokens=120, cache_read_tokens=600)
COMPOSE_USAGE = RequestUsage(input_tokens=1_100, output_tokens=300, cache_write_tokens=100)
MISSING = Incomplete(data={"prompt": "write something"}, context={"missing": ["audience", "goal"]})


class Conversation:
    def __init__(
        self,
        driver: Driver,
        *,
        analysis: str,
        think_id: str = "think",
        research_id: str = "research",
        stop_in_analyze: bool = False,
    ) -> None:
        vague = analysis == "vague" or stop_in_analyze
        self.think_id = think_id
        self.research_id = research_id
        self.analyzer = Script("scripted-small", [text(analysis, usage=ANALYZE_USAGE)])
        self.analyzer_agent = driver.agent(self.analyzer)
        self.researcher = Script(
            "scripted-large", [] if stop_in_analyze else [text("three facts", usage=RESEARCH_USAGE)]
        )
        self.composer = Script("scripted-small", [] if vague else [text("a draft", usage=COMPOSE_USAGE)])
        self.steps: dict[str, FunctionStep | AgentStep] = {
            "analyze": FunctionStep(self.analyze)
            if stop_in_analyze
            else AgentStep(self.analyzer_agent, lambda view: f"Analyze: {view.input('prompt')}"),
            think_id: FunctionStep(self.think),
            research_id: AgentStep(
                driver.agent(self.researcher), lambda view: f"Research: {view.dependency('analyze')}"
            ),
            "compose": AgentStep(
                driver.agent(self.composer),
                lambda view: f"Compose from {view.dependency(think_id)} and {view.dependency(research_id)}",
                as_step=True,
            ),
            "refine": FunctionStep(self.refine),
        }
        self.dependencies = {
            think_id: ["analyze"],
            research_id: ["analyze"],
            "compose": [think_id, research_id],
            "refine": ["compose"],
        }

    async def analyze(self, view: StepView) -> Any:
        answer = await view.ask(self.analyzer_agent, f"Analyze: {view.input('prompt')}")
        analysis = answer.output
        _, _, question = analysis.partition("|")
        return Incomplete(data=analysis, context={"clarifying_question": question})

    async def think(self, view: StepView) -> Any:
        if view.dependency("analyze") == "vague":
            return Incomplete(data={"prompt": view.input("prompt")}, context={"missing": ["audience", "goal"]})
        return f"outline for {view.dependency('analyze')}"

    async def refine(self, view: StepView) -> str:
        return f"{view.dependency('compose')}, refined for {view.dependency('analyze')}"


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
async def test_a_clear_prompt_runs_the_whole_turn_and_refine_reads_the_undeclared_analysis(driver: Driver) -> None:
    conversation = Conversation(driver, analysis="a launch note")

    outcome = await driver.run(driver.pipeline(conversation.steps, conversation.dependencies), {"prompt": "launch"})

    assert outcome.failure is None
    assert not outcome.stopped_early
    assert outcome.state is None
    assert outcome.output == "a draft, refined for a launch note"
    assert outcome.step_outputs == {
        "analyze": "a launch note",
        "think": "outline for a launch note",
        "research": "three facts",
        "compose": "a draft",
        "refine": "a draft, refined for a launch note",
    }
    assert outcome.step_usage == {
        "analyze": usage("scripted-small", ANALYZE_USAGE),
        "research": usage("scripted-large", RESEARCH_USAGE),
        "compose": usage("scripted-small", COMPOSE_USAGE),
    }
    assert outcome.total_cost_microcents == (300 * 3 + 20 * 15) + (300 * 5 + 120 * 25 + 600 * 2) + (
        1_000 * 3 + 300 * 15 + 100 * 4
    )
    assert prompts(conversation.analyzer) == ["Analyze: launch"]
    assert prompts(conversation.researcher) == ["Research: a launch note"]
    assert prompts(conversation.composer) == ["Compose from outline for a launch note and three facts"]
    for script in (conversation.analyzer, conversation.researcher, conversation.composer):
        script.assert_consumed()


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_a_vague_prompt_stops_the_turn_early_with_the_partial_state(driver: Driver) -> None:
    conversation = Conversation(driver, analysis="vague")

    outcome = await driver.run(
        driver.pipeline(conversation.steps, conversation.dependencies), {"prompt": "write something"}
    )

    assert outcome.failure is None
    assert outcome.stopped_early
    assert outcome.state == MISSING
    assert outcome.step_outputs["analyze"] == "vague"
    assert outcome.step_outputs["think"] == MISSING
    assert "compose" not in outcome.step_outputs
    assert "refine" not in outcome.step_outputs
    assert outcome.step_usage["analyze"] == usage("scripted-small", ANALYZE_USAGE)
    assert "compose" not in outcome.step_usage
    assert prompts(conversation.researcher) == ["Research: vague"]
    for script in (conversation.analyzer, conversation.researcher, conversation.composer):
        script.assert_consumed()


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_an_analysis_that_finds_the_prompt_vague_stops_the_turn_alone_on_the_first_level(driver: Driver) -> None:
    conversation = Conversation(driver, analysis="unclear|Who is the note for?", stop_in_analyze=True)

    outcome = await driver.run(driver.pipeline(conversation.steps, conversation.dependencies), {"prompt": "write it"})

    asked = Incomplete(data="unclear|Who is the note for?", context={"clarifying_question": "Who is the note for?"})
    assert outcome.failure is None
    assert outcome.stopped_early
    assert outcome.state == asked
    assert outcome.step_outputs == {"analyze": asked}
    assert outcome.step_usage == {"analyze": usage("scripted-small", ANALYZE_USAGE)}
    assert outcome.total_cost_microcents == 300 * 3 + 20 * 15
    assert prompts(conversation.analyzer) == ["Analyze: write it"]
    assert conversation.researcher.requests == []
    assert conversation.composer.requests == []
    for script in (conversation.analyzer, conversation.researcher, conversation.composer):
        script.assert_consumed()


@pytest.mark.fix("F12-incomplete-stop-keeps-sibling-outputs-and-usage", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_a_stop_keeps_every_sibling_output_and_usage_whatever_the_step_ids(driver: Driver) -> None:
    lost = []
    for variant in range(30):
        stop_sorts_first = variant % 2 == 0
        conversation = Conversation(
            driver,
            analysis="vague",
            think_id=f"{'a' if stop_sorts_first else 'z'}_think_{variant}",
            research_id=f"m_research_{variant}",
        )
        outcome = await driver.run(
            driver.pipeline(conversation.steps, conversation.dependencies), {"prompt": "write something"}
        )
        assert outcome.stopped_early
        if outcome.step_outputs.get(conversation.research_id) != "three facts" or (
            outcome.step_usage.get(conversation.research_id) != usage("scripted-large", RESEARCH_USAGE)
        ):
            lost.append(variant)

    assert lost == []
