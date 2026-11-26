"""Tests that the contract-locked CI job runs the contract suite against the released fastroai it names."""

import tomllib
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]

from tests.contract import conftest as contract_conftest
from tests.test_contributing import shell_commands

ROOT = Path(__file__).resolve().parent.parent
JOBS = yaml.safe_load((ROOT / ".github" / "workflows" / "tests.yml").read_text())["jobs"]


def commands(job: dict[str, Any]) -> list[list[str]]:
    return [command for step in job["steps"] for command in shell_commands(step)]


def locked_pydantic_ai() -> str:
    packages = tomllib.loads((ROOT / "uv.lock").read_text())["package"]
    (version,) = {package["version"] for package in packages if package["name"] == "pydantic-ai"}
    return version


def test_the_job_names_the_locked_release_the_contract_conftest_expects() -> None:
    assert JOBS["contract-locked"]["env"]["FASTROAI_LOCKED"] == contract_conftest.LOCKED_FASTROAI


def test_the_job_installs_the_release_without_deps_and_runs_only_the_contract_suite_in_importlib_mode() -> None:
    job_commands = commands(JOBS["contract-locked"])
    assert ["uv", "pip", "install", "--no-deps", "fastroai==$FASTROAI_LOCKED"] in job_commands
    assert ["uv", "run", "--no-sync", "pytest", "--import-mode=importlib", "tests/contract"] in job_commands
    assert ["uv", "run", "--no-sync", "pytest"] not in job_commands


def test_the_job_checks_the_fastroai_under_test_without_the_workspace_on_the_path() -> None:
    (step,) = [step for step in JOBS["contract-locked"]["steps"] if step.get("name") == "Check fastroai under test"]
    assert [command[:6] for command in shell_commands(step)] == [["uv", "run", "--no-sync", "python", "-P", "-"]]


def test_the_job_installs_the_release_before_the_cells_pydantic_ai_and_checks_both() -> None:
    names = [step.get("name") for step in JOBS["contract-locked"]["steps"]]
    order = [
        "Install dependencies with lock file",
        "Install the locked fastroai release",
        "Install PydanticAI for this cell",
        "Report versions",
        "Check PydanticAI version",
        "Check fastroai under test",
        "Run contract tests",
    ]
    assert [name for name in names if name in order] == order


def test_the_job_covers_the_locked_pydantic_ai_and_every_compat_cell_on_the_tested_pythons() -> None:
    matrix = JOBS["contract-locked"]["strategy"]["matrix"]
    version = locked_pydantic_ai()
    locked_cell = {"name": "locked", "spec": f"pydantic-ai=={version}", "expect": f"=={version}"}
    assert matrix["pydantic-ai"] == [locked_cell, *JOBS["compat"]["strategy"]["matrix"]["pydantic-ai"]]
    assert matrix["python-version"] == JOBS["tests"]["strategy"]["matrix"]["python-version"]
    assert JOBS["contract-locked"]["strategy"]["fail-fast"] is False
