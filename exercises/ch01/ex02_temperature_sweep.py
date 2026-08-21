"""Assignment 1.2 — how temperature affects output consistency."""

from briefer.llm.client import client
from briefer.capstone_l1 import SYSTEM

ARTICLE_TITLE = (
    "New DOE-funded study finds grid-scale battery storage capacity grew "
    "42% year-over-year, though lithium cathode supply remains a bottleneck"
)


def main() -> None:
    messages = [{"role": "user", "content": f"Article: {ARTICLE_TITLE}"}]

    for temp in [0.0, 0.3, 0.7, 1.0]:
        texts = []

        for _ in range(10):
            text, cost = client.chat(
                messages,
                system=SYSTEM,
                max_tokens=80,
                temperature=temp,
            )
            texts.append(text.strip())

        unique = len(set(texts))
        print(f"\nT={temp}  →  {unique} unique response(s) out of 10")
        for t in set(texts):
            print(f"   • {t}")


if __name__ == "__main__":
    main()