"""The suite refuses real model requests, as CONTRIBUTING.md says."""

import re
from pathlib import Path

import pytest

from fastroai import FastroAgent

pytestmark = pytest.mark.keep

CONTRIBUTING = Path(__file__).resolve().parents[2] / "CONTRIBUTING.md"
GUARD_LINE = "The test suite refuses real model requests"
GUARD_FLAG = "ALLOW_MODEL_REQUESTS"


def guard_line() -> str:
    testing = CONTRIBUTING.read_text().split("\n## Testing\n", 1)[1].split("\n## ", 1)[0]
    (line,) = [line for line in testing.splitlines() if line.startswith(GUARD_LINE)]
    return line


async def test_an_unscripted_model_request_fails_before_anything_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:9/v1")
    agent: FastroAgent[str] = FastroAgent()

    with pytest.raises(RuntimeError, match=f"{GUARD_FLAG} is False"):
        await agent.run("This request must never leave the test run.")


def test_contributing_states_the_guard_and_the_error_it_raises() -> None:
    assert re.findall(r"`([^`]+)`", guard_line()) == [GUARD_FLAG, RuntimeError.__name__]
