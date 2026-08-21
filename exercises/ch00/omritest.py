from briefer.llm import cost
from briefer import log
model = "claude-haiku-4-5"
price = cost.price_of(model)
log.info(f"The price of {model} is {price}")