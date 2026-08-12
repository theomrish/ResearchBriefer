from briefer import log
from briefer.llm.cost import cost_of


CALLS_PER_RUN = 5
RUNS_PER_DAY = 1000
DAYS = 30

IN_TOKENS = 800
OUT_TOKENS = 300

def main() -> None:
    results = {}
    for model in ["claude-sonnet-4-6","claude-haiku-4-5"]:
        per_call = cost_of(model, IN_TOKENS, OUT_TOKENS)
        per_run = per_call * CALLS_PER_RUN
        per_day = per_run * RUNS_PER_DAY
        per_month = per_day * DAYS
        results[model] = per_month
        log.info(f"{model}: in={IN_TOKENS} out={OUT_TOKENS} Per Run=${per_run:.6f} Per Day=${per_day:.2f} Per Month=${per_month:.2f}")
    cheapest = min(results.values())
    dearest = max(results.values())
    log.info(f"Cheapest: ${cheapest:.2f} Dearest: ${dearest:.2f} ({dearest/cheapest:.2f}x the cheapest) Total Savings: ${dearest-cheapest:.2f}")
if __name__ == "__main__":
    main()

