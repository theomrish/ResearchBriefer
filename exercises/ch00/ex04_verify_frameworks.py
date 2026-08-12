from importlib.metadata import version

import langchain
import langgraph
import langsmith

print(f"langchain: {version('langchain')}")
print(f"langgraph: {version('langgraph')}")
print(f"langsmith: {version('langsmith')}")