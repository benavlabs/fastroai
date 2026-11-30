# Contract Suite

**The behaviour FastroAI keeps, fixes or adds from one release to the next.**

`tests/contract` holds scenarios written once against a small driver, so the same assertions run against the 0.6 API today and the 1.0 API later. They only check what a user can observe: outputs, step outputs, usage, cost, errors, the requests that reached the model and timing. Scripted models from `tests/contract/scripted.py` answer the scenarios' requests, prices come from `tests/contract/pricebook.py` so every cost is an exact number of microcents, and `tests/contract/recorders.py` records timing and progress without sleeps. A paced streamed reply still waits out PydanticAI's stream debounce between chunks, so each chunk reaches the consumer on its own. The streaming KEEP in `tests/contract/test_streaming.py` checks the final chunk's cost against the usage it reports before it pins PydanticAI's own token estimate for the scripted stream, so if it goes red on a cell that leaves PydanticAI unpinned (`1.x latest` or `latest`) only on the token numbers, PydanticAI changed that estimate, not FastroAI. One scripted model, `scripted-unpriced`, has no price on purpose, so a scenario can check what FastroAI reports for a model it can't price; a driver builds an agent on it only when the scenario asks for `priced=False`.

## Markers

Every contract test carries exactly one of `keep`, `fix` or `new`. `fix` and `new` belong under `tests/contract` only; on a test anywhere else they stop the run.

| Marker | Meaning |
|---|---|
| `keep` | Behaviour that must pass on every matrix cell. |
| `fix(id, release, raises)` | A known bug. The test is a strict xfail on the declared exception until its id is listed in `tests/contract/fixed.py`. |
| `new(id, since)` | A later feature. The test is a strict xfail through `FeatureMissing` on a driver that lacks it. |
| `usage_call_break` | The test runs a real agent, so it is a strict xfail on the PydanticAI versions where `usage()` breaks. |

A malformed `fix` or `new` marker, two `fix` markers or two `new` markers on one test, a test with both `fix` and `new`, or a `new` test without the `driver` fixture stops the run. The commit that fixes a bug adds its id to `tests/contract/fixed.py`, which turns its test into an ordinary passing test.

## Drivers

Drivers raise `FeatureMissing`, from `tests/contract/drivers/base.py`, for anything they can't do. Each scenario takes the `driver` fixture and runs once per driver.

| Driver | File | API |
|---|---|---|
| `v0` | `tests/contract/drivers/v0.py` | FastroAI 0.6 |

## The contract-locked job

The `contract-locked` job in `.github/workflows/tests.yml` runs `tests/contract` against the released FastroAI `0.6.0`, the version both consumers lock, instead of the branch. It installs the release over the locked sync, checks that the release is what Python imports, and runs pytest in importlib mode so the workspace source can't shadow it. On that job a listed fix stays a strict xfail, because the release doesn't have it. If the installed version and the import path disagree, the run stops instead of guessing.

It runs on Python `3.11` and `3.13`, once per PydanticAI cell:

| PydanticAI | Cell |
|---|---|
| `pydantic-ai==1.26.0` | The version in `uv.lock`. |
| `pydantic-ai<2` | The latest 1.x. |
| `pydantic-ai==2.63.0` | The last release where `usage()` breaks. |
| `pydantic-ai==2.64.0` | The first release where it works again. |
| `pydantic-ai` | The latest release. |

## The usage() break

On PydanticAI `>=2.0,<2.64`, calling `usage()` on a run result raises `TypeError`, so every FastroAgent run fails there. Tests marked `usage_call_break` are a strict xfail on that range, including pipeline tests, where the error arrives wrapped in a step error.

A `new` test that also carries `usage_call_break` is a strict xfail on either `TypeError` or `FeatureMissing` on that range, when its driver lacks the feature.

## Real model requests

The suite sets PydanticAI's `ALLOW_MODEL_REQUESTS` to off for the whole run, so a test that reaches a real provider fails before anything is sent. A few PydanticAI models never check that flag, so the guard doesn't cover them:

| PydanticAI | Models the guard doesn't cover |
|---|---|
| 1.x | `bedrock`, `mcp_sampling`, `outlines` |
| 2.x | `mcp_sampling` |

No contract test builds one of these models.
