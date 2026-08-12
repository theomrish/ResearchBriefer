import pytest
from briefer.llm.cost import compute_cost
from briefer.schemas import CostRecord


def test_compute_cost_returns_cost_record():
    rec = compute_cost("claude-sonnet-4-6", 150, 40)
    assert isinstance(rec, CostRecord)


def test_compute_cost_no_cache_sonnet():
    # 150 input * $3.00/M + 40 output * $15.00/M
    # = $0.000450 + $0.000600 = $0.001050
    rec = compute_cost("claude-sonnet-4-6", 150, 40)
    assert abs(rec.input_cost_usd  - 0.000450) < 1e-9, rec.input_cost_usd
    assert abs(rec.output_cost_usd - 0.000600) < 1e-9, rec.output_cost_usd
    assert abs(rec.total_cost_usd  - 0.001050) < 1e-9, rec.total_cost_usd


def test_compute_cost_no_cache_haiku():
    # 200 input * $1.00/M + 60 output * $5.00/M
    # = $0.000200 + $0.000300 = $0.000500
    rec = compute_cost("claude-haiku-4-5", 200, 60)
    assert abs(rec.input_cost_usd  - 0.000200) < 1e-9
    assert abs(rec.output_cost_usd - 0.000300) < 1e-9
    assert abs(rec.total_cost_usd  - 0.000500) < 1e-9


def test_compute_cost_with_cache():
    # 1_000_000 total input, 1_000_000 cached, 0 non-cached
    # cached cost  = 1_000_000 * 3.00 * 0.1 / 1_000_000 = $0.300000
    # output cost  = 1_000_000 * 15.0 / 1_000_000       = $15.000000
    rec = compute_cost("claude-sonnet-4-6", 1_000_000, 1_000_000,
                       cached_input_tokens=1_000_000)
    assert abs(rec.input_cost_usd  - 0.300000) < 1e-6
    assert abs(rec.output_cost_usd - 15.0)     < 1e-6


def test_compute_cost_cached_exceeds_input_clamps_to_zero():
    # cached_input_tokens > input_tokens → billable_input clamps to 0 via max(..., 0)
    rec = compute_cost("claude-sonnet-4-6", 100, 0, cached_input_tokens=200)
    # Only cached portion matters; non-cached billable = max(100-200, 0) = 0
    # cached cost = 100 * 3.00 * 0.1 / 1_000_000 = $0.00000030
    assert rec.input_cost_usd >= 0.0
    assert rec.total_cost_usd >= 0.0


def test_compute_cost_stores_model_and_tokens():
    rec = compute_cost("claude-haiku-4-5", 50, 20)
    assert rec.model == "claude-haiku-4-5"
    assert rec.input_tokens == 50
    assert rec.output_tokens == 20


def test_compute_cost_stores_latency():
    rec = compute_cost("claude-haiku-4-5", 50, 20, latency_ms=123.4)
    assert rec.latency_ms == pytest.approx(123.4)


def test_compute_cost_unknown_model_raises():
    with pytest.raises(KeyError):
        compute_cost("unknown-model-xyz", 100, 50)


def test_output_dominates_cost():
    # The 5x rule: at sonnet pricing, output per-token rate is 5x input.
    # With equal token counts, output should cost exactly 5x input.
    rec = compute_cost("claude-sonnet-4-6", 1000, 1000)
    assert abs(rec.output_cost_usd / rec.input_cost_usd - 5.0) < 0.001
