# briefer/llm/client.py  (skeleton — your job: implement LLMClient.chat())
"""Provider-agnostic LLM client.

Created in Ch.1 (chat() + CostRecord). Extended in Ch.3 (structured()) and
Ch.11 (stream()). Never re-created from scratch in later chapters — they import
and extend this class. `client` is the shared default instance used everywhere.

Provider inference from model id prefix:
  'claude-*'  ->  Anthropic Messages API
  'gpt-*'     ->  OpenAI Responses API
"""

from __future__ import annotations

import time
from typing import Iterator

from anthropic import Anthropic
from openai import OpenAI
from pydantic import BaseModel

from briefer.config import settings
from briefer.llm.cost import compute_cost
from briefer.obs.log import get_logger
from briefer.schemas import CostRecord

logger = get_logger(__name__)


def _provider(model: str) -> str:
    """Infer the provider from the model id prefix."""
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith("gpt"):
        return "openai"
    raise ValueError(
        f"Cannot infer provider from model id {model!r}. "
        "Expected a model id starting with 'claude-' (Anthropic) "
        "or 'gpt-' (OpenAI)."
    )


class LLMClient:
    """Thin wrapper unifying Anthropic + OpenAI behind a single chat() interface."""

    def __init__(self, model: str | None = None) -> None:
        self.model = model or settings.default_model
        self._anthropic = Anthropic(api_key=settings.anthropic_api_key)
        self._openai = OpenAI(api_key=settings.openai_api_key)

    # YOUR TASK: implement chat() below.
    # See the interface spec and failing tests in Assignment 1.1.
    
    def chat(
    self,
    messages: list[dict],
    *,
    system: str | None = None,
    model: str | None = None,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    ) -> tuple[str, CostRecord]:
        model = model or self.model
        provider = _provider(model)
        start = time.perf_counter()
        if provider == "anthropic":
            kwargs = {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature
            }

            if system is not None:
                kwargs["system"] = [{"type": "text", "text": system}]

            resp = self._anthropic.messages.create(**kwargs)

            parts = []
            for block in resp.content:
                if block.type == "text":
                    parts.append(block.text)
            text = "".join(parts)

            in_tok  = resp.usage.input_tokens
            out_tok = resp.usage.output_tokens
            cached  = getattr(resp.usage, "cache_read_input_tokens", 0) or 0
        else:
            resp = self._openai.responses.create(
                model=model,
                input=messages,
                instructions=system,
                max_output_tokens=max_tokens,
                temperature=temperature,
            )

            text = resp.output_text
            in_tok = resp.usage.input_tokens
            out_tok = resp.usage.output_tokens
            details = getattr(resp.usage, "input_tokens_details", None)
            cached = getattr(details, "cached_tokens", 0) or 0
        # --- BLANK B: milliseconds elapsed since `start` ---
        latency_ms = (time.perf_counter()-start) * 1000

        # --- BLANK C: call your own compute_cost ---
        cost = compute_cost(model,in_tok,out_tok,cached_input_tokens=cached,latency_ms=latency_ms)

        logger.info(
            f"{model} in={in_tok} out={out_tok} cached={cached} "
            f"cost=${cost.total_cost_usd:.6f} latency={latency_ms:.0f}ms"
        )

        return text, cost          

    def structured(
        self,
        messages: list[dict],
        response_model: type[BaseModel],
        *,
        system: str | None = None,
        model: str | None = None,
        max_retries: int = 2,
        temperature: float = 0.0,
    ) -> tuple[BaseModel, CostRecord]:
        raise NotImplementedError  # Ch.3 — requires Instructor + Pydantic

    def stream(
        self,
        messages: list[dict],
        *,
        system: str | None = None,
        model: str | None = None,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        raise NotImplementedError  # Ch.11 — requires the streaming endpoint


# The shared default instance. Import this object everywhere; do not construct
# a new LLMClient per module or per call. One set of HTTP sessions, shared.
client = LLMClient()