from briefer import settings,log
from briefer.llm.cost import cost_of
from anthropic import Anthropic
from openai import OpenAI

def main() -> None:
    """Make the first API call."""
    client_oa = OpenAI(api_key=settings.openai_api_key)
    client = Anthropic(api_key=settings.anthropic_api_key)
    results = {}
    for model in ["claude-haiku-4-5", "claude-sonnet-4-6"]:
        message = client.messages.create(
        model=model,
        max_tokens=100,
        system="You are a helpful research assistant.",
        messages=[
        {
        "role": "user",
        "content": "In one sentence, why has commercializing solid-state batteries been so hard?",
        }
        ],
        )

        input_tokens = message.usage.input_tokens
        output_tokens = message.usage.output_tokens
        cost = cost_of(model,input_tokens,output_tokens)
        results[model] = cost
        log.info(f"{model}: in={input_tokens} out={output_tokens} cost=${cost:.6f}")

    response = client_oa.chat.completions.create(
        model="gpt-5.4-mini",
        messages=[
            {"role": "system", "content": "You are a helpful research assistant."},
            {"role": "user", "content": "In one sentence, why has commercializing solid-state batteries been so hard?"},
        ],
    )
    input_tokens = response.usage.prompt_tokens
    output_tokens = response.usage.completion_tokens
    cost = cost_of("gpt-5.4-mini", input_tokens, output_tokens)
    results["gpt-5.4-mini"] = cost
    log.info(f"gpt-5.4-mini: in={input_tokens} out={output_tokens} cost=${cost:.6f}")

    cheapest = min(results.values())
    for model, cost in results.items():
        log.info(f"{model}: ${cost:.6f}  ({cost/cheapest:.2f}x the cheapest)")

if __name__ == "__main__":
    main()