"""C6: a support chat turn.

Locks what a chat SaaS template relies on: a turn runs an agent with the conversation so far as history and a
per-turn settings override, a tool call made along the way is reported by name, and the template stores the answer's
content, model, token counts and cost in microcents (1e-6 USD). The fixes ask that tool arguments a provider sends as
a JSON string are reported parsed, that the structured output's own tool isn't reported as a tool call, and that an
answer from a model FastroAI can't price says so through `priced` rather than a bare cost of 0. The new behaviour is
one usage record per response, keyed so the same response is never counted twice.
"""

from typing import Any

import pytest
from pydantic import BaseModel
from pydantic_ai.messages import ModelRequest, ModelResponse, TextPart, UserPromptPart
from pydantic_ai.usage import RequestUsage

from tests.contract.drivers.base import Answer, Driver, ToolCall
from tests.contract.pricebook import UNPRICED, expected_microcents
from tests.contract.scripted import Script, structured, text, tool_calls

QUESTION = "Where is my order 42?"
FOLLOW_UP = "Can it arrive sooner?"
LOOKUP_USAGE = RequestUsage(input_tokens=300, output_tokens=20)
REPLY_USAGE = RequestUsage(input_tokens=380, output_tokens=25)
FOLLOW_UP_USAGE = RequestUsage(input_tokens=450, output_tokens=30)


class SupportChat:
    def __init__(self, driver: Driver) -> None:
        self.script = Script(
            "scripted-small",
            [
                tool_calls(("lookup_order", '{"order_id": "42"}'), usage=LOOKUP_USAGE),
                text("Order 42 ships Friday.", usage=REPLY_USAGE),
                text("Express shipping gets it there Thursday.", usage=FOLLOW_UP_USAGE),
            ],
        )
        self.looked_up: list[str] = []
        self.agent = driver.agent(self.script, tools=[self.lookup_order])
        self.driver = driver

    async def lookup_order(self, order_id: str) -> str:
        self.looked_up.append(order_id)
        return f"order {order_id} ships Friday"

    async def first_turn(self) -> Answer:
        return await self.driver.ask(self.agent, QUESTION)

    async def second_turn(self, first: Answer) -> Answer:
        return await self.driver.ask(
            self.agent,
            FOLLOW_UP,
            model_settings={"max_tokens": 200},
            message_history=[("user", QUESTION), ("assistant", first.content)],
        )


def conversation(request_messages: list[Any]) -> list[tuple[str, Any]]:
    return [
        ("user" if isinstance(message, ModelRequest) else "assistant", part.content)
        for message in request_messages
        if isinstance(message, ModelRequest | ModelResponse)
        for part in message.parts
        if isinstance(part, UserPromptPart | TextPart)
    ]


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_a_turn_with_a_tool_call_stores_its_content_model_tokens_and_cost(driver: Driver) -> None:
    chat = SupportChat(driver)

    first = await chat.first_turn()

    assert chat.looked_up == ["42"]
    assert [call.name for call in first.tool_calls] == ["lookup_order"]
    assert (first.content, first.model, first.request_count) == ("Order 42 ships Friday.", "scripted-small", 2)
    assert (first.input_tokens, first.output_tokens, first.total_tokens) == (680, 45, 725)
    assert first.cost_microcents == expected_microcents("scripted-small", LOOKUP_USAGE) + expected_microcents(
        "scripted-small", REPLY_USAGE
    )
    assert first.cost_microcents == 680 * 3 + 45 * 15


@pytest.mark.keep
@pytest.mark.usage_call_break
async def test_the_next_turn_sends_the_stored_conversation_as_history_and_its_settings_override(
    driver: Driver,
) -> None:
    chat = SupportChat(driver)
    first = await chat.first_turn()

    second = await chat.second_turn(first)

    assert second.content == "Express shipping gets it there Thursday."
    follow_up = chat.script.requests[-1]
    assert conversation(follow_up.messages) == [
        ("user", QUESTION),
        ("assistant", "Order 42 ships Friday."),
        ("user", FOLLOW_UP),
    ]
    assert follow_up.settings is not None
    assert follow_up.settings.get("max_tokens") == 200
    chat.script.assert_consumed()


@pytest.mark.fix("F8-string-tool-args-parsed", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_tool_arguments_sent_as_a_json_string_are_reported_parsed(driver: Driver) -> None:
    first = await SupportChat(driver).first_turn()

    assert first.tool_calls == (ToolCall("lookup_order", {"order_id": "42"}),)


class Ticket(BaseModel):
    topic: str
    urgent: bool


@pytest.mark.fix("F8-output-tool-not-in-tool-calls", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_the_structured_output_tool_is_not_reported_as_a_tool_call(driver: Driver) -> None:
    script = Script(
        "scripted-small",
        [
            tool_calls(("lookup_order", {"order_id": "42"}), usage=LOOKUP_USAGE),
            structured({"topic": "shipping", "urgent": False}, usage=REPLY_USAGE),
        ],
    )

    async def lookup_order(order_id: str) -> str:
        return f"order {order_id} ships Friday"

    answer = await driver.ask(driver.agent(script, output_type=Ticket, tools=[lookup_order]), QUESTION)

    assert answer.output == Ticket(topic="shipping", urgent=False)
    assert answer.tool_calls == (ToolCall("lookup_order", {"order_id": "42"}),)


@pytest.mark.fix("F3-unpriced-is-not-zero", release="0.6.2", raises=AssertionError)
@pytest.mark.usage_call_break
async def test_an_answer_from_a_model_that_cannot_be_priced_says_so(driver: Driver) -> None:
    script = Script(UNPRICED, [text("Order 42 ships Friday.", usage=REPLY_USAGE)])

    answer = await driver.ask(driver.agent(script, priced=False), QUESTION)

    assert answer.priced is False


@pytest.mark.new("N-usage-record-per-response", since="1.0.0")
@pytest.mark.usage_call_break
async def test_each_response_leaves_one_usage_record_that_reading_twice_does_not_double(driver: Driver) -> None:
    chat = SupportChat(driver)
    first = await chat.first_turn()
    second = await chat.second_turn(first)

    records = driver.usage_records(first)
    follow_up = driver.usage_records(second)

    assert [(record.model, record.input_tokens, record.output_tokens) for record in records] == [
        ("scripted-small", 300, 20),
        ("scripted-small", 380, 25),
    ]
    assert [(record.model, record.input_tokens, record.output_tokens) for record in follow_up] == [
        ("scripted-small", 450, 30)
    ]
    assert len({record.key for record in records + follow_up}) == 3
    assert [record.key for record in driver.usage_records(first)] == [record.key for record in records]
