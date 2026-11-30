"""Contract suite hooks."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import pytest
from packaging.version import Version

import fastroai
from tests import conftest as suite_conftest
from tests.contract.drivers.base import Driver, FeatureMissing
from tests.contract.drivers.v0 import V0Driver
from tests.contract.fixed import FIXED

FIX_USAGE = 'use @pytest.mark.fix("<id>", release="<version>", raises=<exception class>)'
NEW_USAGE = 'use @pytest.mark.new("<id>", since="<version>")'
LOCKED_FASTROAI = "0.6.0"
WORKSPACE = Path(__file__).resolve().parents[2]
PYPROJECT = WORKSPACE / "pyproject.toml"
SOURCE = WORKSPACE / "fastroai"
DRIVERS: dict[str, type[Driver]] = {"v0": V0Driver}


def fastroai_axis(installed: str, origin: Path) -> str:
    from_source = origin.resolve().is_relative_to(SOURCE)
    branch = tomllib.loads(PYPROJECT.read_text())["project"]["version"]
    if from_source and installed == branch:
        return "branch"
    if not from_source and installed == LOCKED_FASTROAI:
        return "locked"
    raise pytest.UsageError(
        f"fastroai {installed} imported from {origin} is neither the branch ({branch} from {SOURCE}) "
        f"nor the locked release ({LOCKED_FASTROAI} from an installed package)"
    )


def current_axis() -> str:
    return fastroai_axis(version("fastroai"), Path(fastroai.__file__))


def fixed_ids() -> frozenset[str]:
    return FIXED if current_axis() == "branch" else frozenset()


def fix_marker_arguments(item: pytest.Item, marker: pytest.Mark) -> tuple[str, type[BaseException]]:
    kwargs = marker.kwargs
    raises = kwargs.get("raises")
    if (
        len(marker.args) == 1
        and isinstance(marker.args[0], str)
        and marker.args[0]
        and set(kwargs) == {"release", "raises"}
        and isinstance(kwargs["release"], str)
        and kwargs["release"]
        and isinstance(raises, type)
        and issubclass(raises, BaseException)
    ):
        return marker.args[0], raises
    raise pytest.UsageError(f"{item.nodeid}: {FIX_USAGE}, got {marker.args} {marker.kwargs}")


def new_marker_arguments(item: pytest.Item, marker: pytest.Mark) -> str:
    kwargs = marker.kwargs
    if (
        len(marker.args) == 1
        and isinstance(marker.args[0], str)
        and marker.args[0]
        and set(kwargs) == {"since"}
        and isinstance(kwargs["since"], str)
        and kwargs["since"]
    ):
        return marker.args[0]
    raise pytest.UsageError(f"{item.nodeid}: {NEW_USAGE}, got {marker.args} {marker.kwargs}")


def mark_fix(item: pytest.Item, fixed: frozenset[str]) -> None:
    markers = list(item.iter_markers("fix"))
    if not markers:
        return
    if len(markers) > 1:
        raise pytest.UsageError(f"{item.nodeid}: carries {len(markers)} fix markers, give each bug its own test")
    fix_id, raises = fix_marker_arguments(item, markers[0])
    if fix_id not in fixed:
        item.add_marker(pytest.mark.xfail(strict=True, raises=raises, reason=fix_id))


def mark_new(item: pytest.Item) -> None:
    markers = list(item.iter_markers("new"))
    if not markers:
        return
    if len(markers) > 1:
        raise pytest.UsageError(f"{item.nodeid}: carries {len(markers)} new markers, give each feature its own test")
    feature = new_marker_arguments(item, markers[0])
    callspec = getattr(item, "callspec", None)
    if callspec is None or "driver" not in callspec.params:
        raise pytest.UsageError(f"{item.nodeid}: a new test must take the driver fixture")
    if feature in callspec.params["driver"].features:
        return
    broken = Version(version("pydantic-ai-slim")) in suite_conftest.USAGE_CALL_BREAK
    if broken and item.get_closest_marker("usage_call_break"):
        item.add_marker(
            pytest.mark.xfail(strict=True, raises=(TypeError, FeatureMissing), reason=feature), append=False
        )
    else:
        item.add_marker(pytest.mark.xfail(strict=True, raises=FeatureMissing, reason=feature))


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    fixed = fixed_ids()
    for item in items:
        if item.get_closest_marker("fix") and item.get_closest_marker("new"):
            raise pytest.UsageError(
                f"{item.nodeid}: carries both fix and new, give the bug and the feature their own tests"
            )
        mark_fix(item, fixed)
        mark_new(item)


@pytest.fixture(params=list(DRIVERS.values()), ids=list(DRIVERS))
def driver(request: pytest.FixtureRequest) -> Driver:
    return request.param()
