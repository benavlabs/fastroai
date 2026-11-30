"""Whole-dollar prices for scripted models, so every contract cost is an exact integer of microcents, and the real
model ids a script may answer as, each priced from genai-prices at its provider."""

import dataclasses
from collections.abc import Mapping
from dataclasses import dataclass

from genai_prices import Usage, calc_price
from pydantic_ai.usage import RequestUsage, RunUsage

from fastroai import CostCalculator


@dataclass(frozen=True)
class Price:
    input: int
    output: int
    cache_read: int
    cache_write: int

    def __post_init__(self) -> None:
        for field in dataclasses.fields(self):
            rate = getattr(self, field.name)
            if type(rate) is not int or rate <= 0:
                raise ValueError(
                    f"the {field.name} price must be a positive whole number of dollars per Mtok, got {rate!r}"
                )


PRICES: dict[str, Price] = {
    "scripted-small": Price(input=3, output=15, cache_read=1, cache_write=4),
    "scripted-large": Price(input=5, output=25, cache_read=2, cache_write=7),
}
UNPRICED = "scripted-unpriced"
REAL_MODELS: dict[str, str] = {
    "gemini-2.5-pro": "google-gla",
    "anthropic.claude-3-5-sonnet-20240620-v1:0": "bedrock",
    "ft:gpt-4o-mini-2024-07-18:acme::a1b2c3": "openai",
    "openai/gpt-4o": "openrouter",
    "gpt-4o-2024-08-06": "openai",
    "gpt-4o-mini-2024-07-18": "openai",
}


def calculator(extra_prices: Mapping[str, Price] | None = None) -> CostCalculator:
    for model in extra_prices or {}:
        if model in PRICES or model == UNPRICED:
            raise ValueError(f"extra prices are for real models, not the scripted {model!r}")
    return CostCalculator(
        pricing_overrides={
            model: {
                "input_per_mtok": float(price.input),
                "output_per_mtok": float(price.output),
                "cache_read_per_mtok": float(price.cache_read),
                "cache_write_per_mtok": float(price.cache_write),
            }
            for model, price in (PRICES | dict(extra_prices or {})).items()
        }
    )


def real_microcents(model: str, usage: RequestUsage | RunUsage) -> int:
    price = calc_price(
        Usage(
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            cache_read_tokens=usage.cache_read_tokens,
            cache_write_tokens=usage.cache_write_tokens,
        ),
        model_ref=model,
        provider_id=REAL_MODELS[model],
    )
    microcents = price.total_price * 1_000_000
    if microcents != microcents.to_integral_value():
        raise ValueError(f"{model!r} prices {usage} at {microcents} microcents, not a whole number")
    return int(microcents)


def expected_microcents(model: str, usage: RequestUsage | RunUsage) -> int:
    if model not in PRICES and model not in REAL_MODELS:
        raise ValueError(f"no pricebook price for {model!r}")
    if usage.input_audio_tokens or usage.output_audio_tokens or usage.cache_audio_read_tokens:
        raise ValueError("the pricebook has no audio prices")
    cached = usage.cache_read_tokens + usage.cache_write_tokens
    if cached > usage.input_tokens:
        raise ValueError(f"cache tokens {cached} exceed input tokens {usage.input_tokens}")
    if model in REAL_MODELS:
        return real_microcents(model, usage)
    price = PRICES[model]
    return (
        (usage.input_tokens - cached) * price.input
        + usage.output_tokens * price.output
        + usage.cache_read_tokens * price.cache_read
        + usage.cache_write_tokens * price.cache_write
    )
