# briefer/capstone_l1.py  — runnable script demonstrating Layer L1
"""
Capstone Layer L1: summarize one Article into a one-line research finding.

This is the first real output from ResearchBriefer — a typed LLM call with full
cost accounting. Layers L2+ will build directly on the client.chat() used here.

Run with:
    python -m briefer.capstone_l1
"""

from __future__ import annotations

from briefer.llm.client import client
from briefer.schemas import Article


SYSTEM = (
    "You are a research analyst summarizing a source for someone tracking a topic. "     ## Sets the role
    "Respond with exactly one sentence. "                                                ## Constrains the length
    "State the finding's stance toward the topic — supports, refutes, or uncertain — "   ## <- Stances (supports, refutes, uncertain)
    "and the single most important reason. No preamble. No hedging. No second sentence." ## Justifications
)


def research_finding_for(item: Article) -> tuple[str, float]:
    """Return (one-line research finding, cost in USD) for the given Article.

    Args:
        item: An Article whose title will be summarized.

    Returns:
        Tuple of (finding text, total cost in USD).
    """
    messages = [
        {
            "role": "user",
            "content": f"Article: {item.title}",
        }
    ]

    text, cost = client.chat(
        messages,
        system=SYSTEM,
        max_tokens=80,       # one sentence should fit in ~20–50 tokens; 80 is a safe ceiling
        temperature=0.0,     # deterministic — the same article should always get the same finding
    )

    print(f"\n{'='*60}")
    print(f"Article  : {item.title}")
    if item.topic:
        print(f"Topic    : {item.topic}")
    print(f"{'='*60}")
    print(f"Finding  : {text.strip()}")
    print(f"{'='*60}")
    print(f"Model    : {cost.model}")
    print(f"Tokens   : {cost.input_tokens} in / {cost.output_tokens} out")
    print(f"In cost  : ${cost.input_cost_usd:.6f}")
    print(f"Out cost : ${cost.output_cost_usd:.6f}")
    print(f"Total    : ${cost.total_cost_usd:.6f}")
    if cost.latency_ms:
        print(f"Latency  : {cost.latency_ms:.0f}ms")

    return text.strip(), cost.total_cost_usd


if __name__ == "__main__":
    items = [
        Article(
            title="New DOE-funded study finds grid-scale battery storage capacity grew "
                  "42% year-over-year, though lithium cathode supply remains a bottleneck",
            source="DOE Grid Report",
            topic="battery-storage",
        ),
        Article(
            title="Meta-analysis of 38 sleep studies finds no significant link between "
                  "moderate caffeine intake and sleep quality in adults under 40",
            source="Journal of Sleep Research",
            topic="caffeine-and-sleep",
        ),
        Article(
            title="Stanford survey of 4,000 knowledge workers finds fully remote employees "
                  "report 18% lower promotion rates than hybrid peers, controlling for tenure",
            source="Stanford GSB",
            topic="remote-work-productivity",
        ),
    ]

    total_cost = 0.0
    for item in items:
        _, cost = research_finding_for(item)
        total_cost += cost

    print(f"\nTotal cost for {len(items)} articles: ${total_cost:.6f}")
