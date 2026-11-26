"""Suite-wide pytest hooks."""

from collections.abc import Iterator
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.specifiers import SpecifierSet
from packaging.version import Version
from pydantic_ai import models

from fastroai import StepExecutionError

USAGE_CALL_BREAK = SpecifierSet(">=2.0,<2.64")
USAGE_CALL_BREAK_REASON = "result.usage() raises TypeError on pydantic-ai >=2.0,<2.64"
USAGE_CALL_BREAK_MESSAGE = "'RunUsage' object is not callable"
CONTRACT = Path(__file__).resolve().parent / "contract"


@pytest.fixture(scope="session", autouse=True)
def refuse_model_requests() -> Iterator[None]:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(models, "ALLOW_MODEL_REQUESTS", False)
        yield


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    for item in items:
        contract_marker = item.get_closest_marker("fix") or item.get_closest_marker("new")
        if contract_marker and not item.path.resolve().is_relative_to(CONTRACT.resolve()):
            raise pytest.UsageError(f"{item.nodeid}: fix and new markers belong under tests/contract only")
    if Version(version("pydantic-ai-slim")) not in USAGE_CALL_BREAK:
        return
    for item in items:
        if item.get_closest_marker("usage_call_break"):
            item.add_marker(pytest.mark.xfail(strict=True, raises=TypeError, reason=USAGE_CALL_BREAK_REASON))


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Iterator[None]:
    try:
        return (yield)
    except StepExecutionError as error:
        cause = error.original_error
        if (
            Version(version("pydantic-ai-slim")) in USAGE_CALL_BREAK
            and item.get_closest_marker("usage_call_break")
            and type(cause) is TypeError
            and str(cause) == USAGE_CALL_BREAK_MESSAGE
        ):
            raise cause from error
        raise
