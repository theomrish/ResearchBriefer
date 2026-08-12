import pytest
from briefer.llm.cost import cost_of


def test_haiku_exact():
    # $1/M input, $5/M output
    assert cost_of("claude-haiku-4-5", 500, 100) == pytest.approx(0.0010, rel=1e-4)


def test_sonnet_exact():
    # $3/M input, $15/M output
    assert cost_of("claude-sonnet-4-6", 500, 100) == pytest.approx(0.0030, rel=1e-4)


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        cost_of("gpt-99-turbo", 100, 100)


def test_output_more_expensive_than_input():
    # output tokens cost more — this should hold for every model
    in_only = cost_of("claude-sonnet-4-6", 1000, 0)
    out_only = cost_of("claude-sonnet-4-6", 0, 1000)
    assert out_only > in_only