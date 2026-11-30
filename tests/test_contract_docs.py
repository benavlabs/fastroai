"""Tests that docs/contract.md states what the contract suite and its CI job actually do."""

import ast
import re
import tomllib
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pydantic_ai.models
import pytest
import yaml  # type: ignore[import-untyped]
from packaging.specifiers import SpecifierSet
from packaging.version import Version

from tests import conftest as suite_conftest
from tests.contract import conftest as contract_conftest
from tests.contract.pricebook import PRICES, UNPRICED
from tests.contract.test_guard import GUARD_FLAG

ROOT = Path(__file__).resolve().parent.parent
DOC = ROOT / "docs" / "contract.md"
CONTRACT = ROOT / "tests" / "contract"
JOBS = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text())["jobs"]
UNGUARDED_EXCLUDED = {
    "__init__",
    "function",
    "test",
    "fallback",
    "wrapper",
    "instrumented",
    "concurrency",
    "_batch_model",
}
CODE = re.compile(r"`([^`]+)`")


class MkDocsLoader(yaml.SafeLoader):
    pass


MkDocsLoader.add_multi_constructor("tag:yaml.org,2002:python/", lambda loader, suffix, node: suffix)


def section(heading: str) -> str:
    (body,) = [
        part.split("\n", 1)[1] for part in DOC.read_text().split("\n## ")[1:] if part.split("\n", 1)[0] == heading
    ]
    return body


def table(heading: str) -> list[list[str]]:
    rows = [line.strip().strip("|").split("|") for line in section(heading).splitlines() if line.startswith("|")]
    return [[cell.strip() for cell in row] for row in rows[2:]]


def codes(text: str) -> list[str]:
    return CODE.findall(text)


def unguarded_models() -> set[str]:
    root = Path(pydantic_ai.models.__file__).parent
    found = set()
    for path in sorted(root.rglob("*.py")):
        if path.stem in UNGUARDED_EXCLUDED:
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.ClassDef) and any(
                isinstance(item, ast.FunctionDef | ast.AsyncFunctionDef)
                and item.name == "request"
                and not guarded(item)
                for item in node.body
            ):
                found.add(path.relative_to(root).with_suffix("").as_posix())
    return found


def guarded(request: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for node in ast.walk(request):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "check_allow_model_requests"
        ):
            return True
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "request"
            and isinstance(node.func.value, ast.Call)
            and isinstance(node.func.value.func, ast.Name)
            and node.func.value.func.id == "super"
        ):
            return True
        if (
            isinstance(node, ast.Attribute)
            and node.attr == "wrapped"
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            return True
    return False


def test_the_intro_names_the_one_scripted_model_the_pricebook_leaves_unpriced() -> None:
    intro = DOC.read_text().split("\n## ")[0]
    assert UNPRICED not in PRICES
    assert UNPRICED in codes(intro)
    assert "priced=False" in codes(intro)


def test_the_intro_explains_a_red_streaming_keep_on_an_unpinned_cell() -> None:
    intro = DOC.read_text().split("\n## ")[0]
    assert "tests/contract/test_streaming.py" in codes(intro)
    for job in ("compat", "contract-locked"):
        cells = JOBS[job]["strategy"]["matrix"]["pydantic-ai"]
        unpinned = {cell["name"] for cell in cells if "==" not in cell["spec"]}
        assert unpinned == {span for span in codes(intro) if span in {cell["name"] for cell in cells}}


def test_the_doc_is_in_the_mkdocs_nav() -> None:
    nav: list[Any] = yaml.load((ROOT / "mkdocs.yml").read_text(), Loader=MkDocsLoader)["nav"]
    assert {"Contract Suite": "contract.md"} in nav


def test_every_path_the_doc_names_exists() -> None:
    paths = [span for span in codes(DOC.read_text()) if re.fullmatch(r"(tests|fastroai|docs|\.github)/[\w./-]+", span)]
    assert "tests/contract/fixed.py" in paths
    assert [path for path in paths if not (ROOT / path).exists()] == []


def test_the_marker_table_lists_every_registered_marker() -> None:
    registered = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"]["ini_options"]["markers"]
    assert [codes(row[0]) for row in table("Markers")] == [[marker.split(":")[0]] for marker in registered]


def test_the_markers_section_states_where_fix_and_new_belong() -> None:
    assert "`fix` and `new` belong under `tests/contract` only; on a test anywhere else they stop the run." in section(
        "Markers"
    )
    assert suite_conftest.CONTRACT == ROOT / "tests" / "contract"


def test_the_drivers_table_lists_every_driver_the_fixture_yields() -> None:
    rows = table("Drivers")
    assert [codes(row[0]) for row in rows] == [[name] for name in contract_conftest.DRIVERS]
    assert [codes(row[1]) for row in rows] == [
        [f"tests/contract/drivers/{name}.py"] for name in contract_conftest.DRIVERS
    ]


def test_the_ci_section_states_the_locked_release_and_every_cell_of_the_contract_locked_job() -> None:
    job = JOBS["contract-locked"]
    text = section("The contract-locked job")
    assert f"`{job['env']['FASTROAI_LOCKED']}`" in text
    assert [codes(row[0]) for row in table("The contract-locked job")] == [
        [cell["spec"]] for cell in job["strategy"]["matrix"]["pydantic-ai"]
    ]
    labels = {row[1]: codes(row[0]) for row in table("The contract-locked job")}
    locked = {cell["name"]: cell["spec"] for cell in job["strategy"]["matrix"]["pydantic-ai"]}["locked"]
    assert labels["The version in `uv.lock`."] == [locked]
    assert labels["The latest 1.x."] == ["pydantic-ai<2"]
    pythons = [span for span in codes(text) if re.fullmatch(r"3\.\d+", span)]
    assert pythons == job["strategy"]["matrix"]["python-version"]


def test_the_usage_break_section_states_the_range_the_suite_conftest_uses() -> None:
    (stated,) = [span for span in codes(section("The usage() break")) if span.startswith((">", "<", "="))]
    assert SpecifierSet(stated) == suite_conftest.USAGE_CALL_BREAK
    (combined,) = [line for line in section("The usage() break").splitlines() if line.startswith("A `new` test")]
    assert codes(combined) == ["new", "usage_call_break", "TypeError", "FeatureMissing"]
    claims = {row[1]: codes(row[0]) for row in table("The contract-locked job")}
    (last_broken,) = claims["The last release where `usage()` breaks."]
    (first_fixed,) = claims["The first release where it works again."]
    assert Version(last_broken.removeprefix("pydantic-ai==")) in suite_conftest.USAGE_CALL_BREAK
    assert Version(first_fixed.removeprefix("pydantic-ai==")) not in suite_conftest.USAGE_CALL_BREAK
    assert Version(first_fixed.removeprefix("pydantic-ai==")).release == (2, 64, 0)


def test_the_guard_section_names_the_flag_and_the_models_it_misses_on_the_installed_pydantic_ai() -> None:
    text = section("Real model requests")
    assert f"`{GUARD_FLAG}`" in text
    major = f"{Version(version('pydantic-ai-slim')).major}.x"
    stated = {row[0]: set(codes(row[1])) for row in table("Real model requests")}
    assert set(stated) == {"1.x", "2.x"}
    assert stated[major] == unguarded_models()


@pytest.mark.parametrize(
    ("source", "unguarded"),
    [
        ("class M:\n    async def request(self):\n        check_allow_model_requests()\n", False),
        ("class M:\n    async def request(self):\n        return await super().request()\n", False),
        ("class M:\n    async def request(self):\n        return await self.wrapped.request()\n", False),
        ("class M:\n    async def request(self):\n        return await self.client.send()\n", True),
        ("class M:\n    async def request(self):\n        return other.wrapped\n", True),
        (
            "class M:\n    async def request(self):\n        other.wrapped\n        check_allow_model_requests()\n",
            False,
        ),
        ("class M:\n    def request(self):\n        return self.client.send()\n", True),
    ],
)
def test_guarded_reads_how_a_model_request_reaches_the_guard(source: str, unguarded: bool) -> None:
    (cls,) = [node for node in ast.parse(source).body if isinstance(node, ast.ClassDef)]
    (request,) = cls.body
    assert isinstance(request, ast.FunctionDef | ast.AsyncFunctionDef)
    assert guarded(request) is not unguarded


def builds(source: str, models: set[str]) -> list[str]:
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            modules = [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
        elif isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        else:
            modules = []
        found += [module for module in modules if module.removeprefix("pydantic_ai.models.") in models]
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            found += [node.value for model in models if node.value.startswith(f"{model}:")]
    return found


def test_builds_finds_every_way_a_contract_test_could_build_an_unguarded_model() -> None:
    source = (
        "from pydantic_ai.models.bedrock import BedrockConverseModel\n"
        "from pydantic_ai.models import outlines\n"
        "import pydantic_ai.models.mcp_sampling\n"
        "agent = Agent('bedrock:claude')\n"
        "safe = Agent('openai:gpt-4o')\n"
        "from pydantic_ai.models.function import FunctionModel\n"
    )
    assert builds(source, {"bedrock", "outlines", "mcp_sampling"}) == [
        "pydantic_ai.models.bedrock",
        "pydantic_ai.models.outlines",
        "pydantic_ai.models.mcp_sampling",
        "bedrock:claude",
    ]


def test_no_contract_test_builds_a_model_the_guard_misses() -> None:
    assert "No contract test builds one of these models." in section("Real model requests")
    models = {model for row in table("Real model requests") for model in codes(row[1])}
    paths = sorted(CONTRACT.rglob("*.py"))
    assert CONTRACT / "drivers" / "v0.py" in paths
    found = {str(path.relative_to(CONTRACT)): builds(path.read_text(), models) for path in paths}
    assert {path: uses for path, uses in found.items() if uses} == {}
