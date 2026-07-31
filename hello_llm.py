from __future__ import annotations

from briefer import settings, log
from anthropic import Anthropic


def main() -> None:
    """Make the first API call."""
    client = Anthropic(api_key=settings.anthropic_api_key)

    message = client.messages.create(
        model="claude-haiku-4-5",
        max_tokens=100,
        system="You are a helpful research assistant.",
        messages=[
            {
                "role": "user",
                "content": "In one sentence, why has commercializing solid-state batteries been so hard?",
            }
        ],
    )

    response_text = message.content[0].text
    log.info(f"Response: {response_text}")
    log.info(f"Input tokens: {message.usage.input_tokens}")
    log.info(f"Output tokens: {message.usage.output_tokens}")

    # Compute cost
    input_cost = (message.usage.input_tokens / 1_000_000) * 1  # $1/M for Haiku input
    output_cost = (message.usage.output_tokens / 1_000_000) * 5  # $5/M for Haiku output
    total_cost = input_cost + output_cost

    log.info(f"Cost: ${total_cost:.6f}")


if __name__ == "__main__":
    main()