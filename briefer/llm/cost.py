"""briefer/llm/cost.py — pricing tables + CostRecord emission.

Prices come from canon/pricing.md (per MILLION tokens, input/output). This is the
single place the book computes dollars. Output tokens cost ~4-5x input — the
rule of thumb taught in Ch.1.
"""

from __future__ import annotations

from briefer.schemas import CostRecord

# (input_per_million, output_per_million) — canon/pricing.md, mid-2026.
PRICES: dict[str, tuple[float, float]] = {
    # Anthropic
    "claude-haiku-4-5": (1.0, 5.0),
    "claude-sonnet-4-6": (3.0, 15.0),
    "claude-sonnet-5": (3.0, 15.0),
    "claude-opus-4-8": (5.0, 25.0),
    # OpenAI
    "gpt-5.4": (2.50, 15.0),
    "gpt-5.5": (5.0, 30.0),
    "gpt-5.4-mini": (0.75, 4.50),
    "gpt-5.4-nano": (0.20, 1.25),
}

# Cache-read multiplier on input (Anthropic ~0.1x; OpenAI cached input ~0.1x).
CACHE_READ_MULTIPLIER = 0.1


def price_of(model: str) -> tuple[float, float]:
    """Return (input_$/M, output_$/M); raise on unknown model."""
    try:
        return PRICES[model]
    except KeyError as e:
        raise KeyError(
            f"No canon price for model {model!r}; add it to canon/pricing.md"
        ) from e




def compute_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
    *,
    cached_input_tokens: int = 0,
    latency_ms: float | None = None,
) -> CostRecord:
    """Build a CostRecord. Cached input tokens are billed at the cache-read rate."""
    input_price,output_price = price_of(model)
	
    fresh_input_tokens = max(input_tokens - cached_input_tokens,0)
	
    input_cost = fresh_input_tokens*input_price/1000000
    input_cached_cost = cached_input_tokens*input_price*CACHE_READ_MULTIPLIER/1000000
    output_cost =output_tokens*output_price/1000000

    return CostRecord(
        model = model,
        input_tokens = input_tokens,
        output_tokens = output_tokens,
        cached_input_tokens = cached_input_tokens,
        input_cost_usd = round(input_cost+input_cached_cost, 8),
        output_cost_usd = round(output_cost, 8),
        total_cost_usd = round(input_cost+output_cost+input_cached_cost, 8),
        latency_ms = latency_ms
)




def cost_of(model: str, input_tokens:int, output_tokens:int) -> float:
	if model not in PRICES:
		raise ValueError(f"Unknown Model: {model}")

	input_price,output_price = PRICES[model]


	input_cost = input_tokens*input_price/1000000
	output_cost = output_tokens*output_price/1000000

	return input_cost + output_cost