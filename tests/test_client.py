"""Tests for LLMClient.chat(). All provider calls are mocked."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from briefer.llm.client import LLMClient, _provider
from briefer.schemas import CostRecord


# ------------------------------------------------------------------ #
# _provider() helper
# ------------------------------------------------------------------ #

def test_provider_claude():
    assert _provider("claude-sonnet-4-6") == "anthropic"


def test_provider_gpt():
    assert _provider("gpt-5.4") == "openai"


def test_provider_unknown_raises():
    with pytest.raises(ValueError):
        _provider("llama-3")


# ------------------------------------------------------------------ #
# LLMClient.chat() — Anthropic branch
# ------------------------------------------------------------------ #

def _make_anthropic_response(text: str, in_tok: int, out_tok: int,
                              cached: int = 0):
    """Build a fake Anthropic Messages response object."""
    block = SimpleNamespace(type="text", text=text)
    usage = SimpleNamespace(
        input_tokens=in_tok,
        output_tokens=out_tok,
        cache_read_input_tokens=cached,
    )
    return SimpleNamespace(content=[block], usage=usage)


def test_chat_anthropic_returns_text_and_cost_record():
    client = LLMClient.__new__(LLMClient)
    client.model = "claude-sonnet-4-6"
    client._anthropic = MagicMock()
    client._openai = MagicMock()

    fake_resp = _make_anthropic_response("Supports.", 97, 3)
    client._anthropic.messages.create.return_value = fake_resp

    text, cost = client.chat([{"role": "user", "content": "Test"}])

    assert text == "Supports."
    assert isinstance(cost, CostRecord)
    assert cost.input_tokens == 97
    assert cost.output_tokens == 3
    assert cost.model == "claude-sonnet-4-6"


def test_chat_anthropic_system_becomes_array():
    """system kwarg must arrive at the SDK as a list of content blocks."""
    client = LLMClient.__new__(LLMClient)
    client.model = "claude-sonnet-4-6"
    client._anthropic = MagicMock()
    client._openai = MagicMock()
    client._anthropic.messages.create.return_value = _make_anthropic_response("ok", 10, 2)

    client.chat([{"role": "user", "content": "hi"}], system="You are an analyst.")

    call_kwargs = client._anthropic.messages.create.call_args.kwargs
    assert "system" in call_kwargs, "system kwarg must be forwarded to SDK"
    sys_val = call_kwargs["system"]
    assert isinstance(sys_val, list), "system must be a list of content blocks"
    assert sys_val[0]["type"] == "text"
    assert sys_val[0]["text"] == "You are an analyst."


def test_chat_anthropic_no_system_omits_system_key():
    """When system=None, the SDK call must not include a system key at all."""
    client = LLMClient.__new__(LLMClient)
    client.model = "claude-sonnet-4-6"
    client._anthropic = MagicMock()
    client._openai = MagicMock()
    client._anthropic.messages.create.return_value = _make_anthropic_response("ok", 10, 2)

    client.chat([{"role": "user", "content": "hi"}])

    call_kwargs = client._anthropic.messages.create.call_args.kwargs
    assert "system" not in call_kwargs


def test_chat_anthropic_max_tokens_always_present():
    """max_tokens must always be forwarded — Anthropic has no default."""
    client = LLMClient.__new__(LLMClient)
    client.model = "claude-sonnet-4-6"
    client._anthropic = MagicMock()
    client._openai = MagicMock()
    client._anthropic.messages.create.return_value = _make_anthropic_response("ok", 10, 2)

    client.chat([{"role": "user", "content": "hi"}], max_tokens=80)

    call_kwargs = client._anthropic.messages.create.call_args.kwargs
    assert call_kwargs.get("max_tokens") == 80


def test_chat_cost_arithmetic():
    """CostRecord dollar values must match compute_cost arithmetic."""
    client = LLMClient.__new__(LLMClient)
    client.model = "claude-sonnet-4-6"
    client._anthropic = MagicMock()
    client._openai = MagicMock()
    client._anthropic.messages.create.return_value = _make_anthropic_response("x", 150, 40)

    _, cost = client.chat([{"role": "user", "content": "x"}])

    # 150 * 3.00/M = $0.000450 input; 40 * 15.00/M = $0.000600 output
    assert abs(cost.input_cost_usd  - 0.000450) < 1e-9
    assert abs(cost.output_cost_usd - 0.000600) < 1e-9
    assert abs(cost.total_cost_usd  - 0.001050) < 1e-9


def test_chat_records_latency():
    """CostRecord.latency_ms must be a positive float."""
    client = LLMClient.__new__(LLMClient)
    client.model = "claude-sonnet-4-6"
    client._anthropic = MagicMock()
    client._openai = MagicMock()
    client._anthropic.messages.create.return_value = _make_anthropic_response("x", 10, 2)

    _, cost = client.chat([{"role": "user", "content": "x"}])

    assert cost.latency_ms is not None
    assert cost.latency_ms > 0


# ------------------------------------------------------------------ #
# LLMClient.chat() — OpenAI branch
# ------------------------------------------------------------------ #

def _make_openai_response(text: str, in_tok: int, out_tok: int):
    details = SimpleNamespace(cached_tokens=0)
    usage = SimpleNamespace(
        input_tokens=in_tok,
        output_tokens=out_tok,
        input_tokens_details=details,
    )
    return SimpleNamespace(output_text=text, usage=usage)


def test_chat_openai_returns_text_and_cost_record():
    client = LLMClient.__new__(LLMClient)
    client.model = "gpt-5.4"
    client._anthropic = MagicMock()
    client._openai = MagicMock()

    fake_resp = _make_openai_response("Refutes.", 80, 5)
    client._openai.responses.create.return_value = fake_resp

    text, cost = client.chat([{"role": "user", "content": "Test"}])

    assert text == "Refutes."
    assert isinstance(cost, CostRecord)
    assert cost.input_tokens == 80
    assert cost.output_tokens == 5
    assert cost.model == "gpt-5.4"
