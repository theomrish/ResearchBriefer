"""briefer/playground.py — the local Playground bridge (course-provided).

A tiny FastAPI server the webapp's Playground talks to so you can "chat" with
the agent you're building — at ANY point in the course. It detects which layers
you've implemented and routes each question to the highest working one, falling
back gracefully:

    Supervisor.invoke (L10) → Harness.run (L8) → client.structured/Finding (L3)
    → client.chat (L1)

Run it (from the capstone package, with your .env keys set):

    python -m briefer.playground        # serves http://localhost:8000

Your API keys are read from the environment server-side; the browser never sees
them. This file is given to you — you don't implement it; it only *calls* the
code you write.
"""

from __future__ import annotations

import inspect
import json
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool

app = FastAPI(title="ResearchBriefer Playground bridge")

# Wide-open CORS: this is a single-user local dev tool, and the browser calls it
# from the Vite dev origin (localhost:5173/5174) or the built preview.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------- #
# Capability detection
# --------------------------------------------------------------------------- #
def _implemented(fn: Any) -> bool:
    """Heuristic: a stub whose body is `raise NotImplementedError` is unbuilt.

    Learners implement by replacing that body, so its absence == implemented.
    Unreadable source (C-level, etc.) is treated as implemented.
    """
    try:
        src = inspect.getsource(fn)
    except (OSError, TypeError):
        return True
    return "raise NotImplementedError" not in src


def _probe(importer) -> bool:
    try:
        return bool(importer())
    except Exception:
        return False


# Ordered "answer" ladder, richest first. Each probe returns True when that layer
# is importable AND implemented.
def _has_supervisor() -> bool:
    from briefer.graph.supervisor import Supervisor
    return _implemented(Supervisor.invoke)


def _has_harness() -> bool:
    from briefer.agent.harness import Harness
    return _implemented(Harness.run)


def _has_structured() -> bool:
    from briefer.llm.client import LLMClient
    return _implemented(LLMClient.structured)


def _has_chat() -> bool:
    from briefer.llm.client import LLMClient
    return _implemented(LLMClient.chat)


LADDER = [
    ("L10", "multi-agent brief", _has_supervisor),
    ("L8", "autonomous brief", _has_harness),
    ("L3", "validated finding", _has_structured),
    ("L1", "one-line finding", _has_chat),
]


@app.get("/capabilities")
def capabilities() -> dict:
    rungs = [{"layer": layer, "label": label, "ready": _probe(fn)} for layer, label, fn in LADDER]
    served = next((r for r in rungs if r["ready"]), None)
    return {
        "ready": served is not None,
        "servedBy": served,          # the rung that will answer, or None
        "ladder": rungs,             # full ladder for the UI to show progress
    }


# --------------------------------------------------------------------------- #
# Ask
# --------------------------------------------------------------------------- #
class AskBody(BaseModel):
    question: str
    topic: str | None = None


def _run(topic: str, question: str) -> tuple[str, dict]:
    """Route to the highest working layer. Returns (served_layer, payload)."""
    slug = (topic or question or "topic").strip().lower().replace(" ", "-")[:60] or "topic"

    # Importing the @tool modules registers them in the ToolRegistry, so the
    # agent/graph layers can look tools up by name. (No-op before Chapter 7.)
    for _mod in ("briefer.tools.websearch", "briefer.tools.fetch", "briefer.tools.documents"):
        try:
            __import__(_mod)
        except Exception:
            pass

    if _probe(_has_supervisor):
        from briefer.graph.supervisor import Supervisor
        from briefer.schemas import ResearchRequest
        brief = Supervisor().invoke(ResearchRequest(topic=slug, question=question))
        return "L10", {"kind": "brief", "brief": brief.model_dump(mode="json")}

    if _probe(_has_harness):
        from briefer.agent.harness import Harness
        brief = Harness(topic=slug).run(question)
        return "L8", {"kind": "brief", "brief": brief.model_dump(mode="json")}

    if _probe(_has_structured):
        from briefer.llm.client import client
        from briefer.schemas import Finding
        finding, cost = client.structured(
            [{"role": "user", "content": question}],
            Finding,
            system="You are a research analyst. Return one Finding about the question.",
        )
        return "L3", {"kind": "finding", "finding": finding.model_dump(mode="json"),
                      "cost": cost.model_dump(mode="json")}

    if _probe(_has_chat):
        from briefer.llm.client import client
        text, cost = client.chat(
            [{"role": "user", "content": question}],
            system=("You are a research analyst. Answer in exactly one sentence: state the "
                    "stance (supports / refutes / uncertain) and the single most important reason."),
            max_tokens=120,
        )
        return "L1", {"kind": "text", "text": text.strip(), "cost": cost.model_dump(mode="json")}

    raise RuntimeError("No layer implemented yet — build L1 (client.chat) first.")


@app.post("/ask")
async def ask(body: AskBody) -> EventSourceResponse:
    async def events():
        cap = capabilities()
        yield {"event": "meta", "data": json.dumps(cap)}
        if not cap["ready"]:
            yield {"event": "error",
                   "data": "No layer implemented yet — build Chapter 1's client.chat() first."}
            return
        try:
            served, payload = await run_in_threadpool(_run, body.topic or "", body.question)
            payload["servedBy"] = served
            yield {"event": "result", "data": json.dumps(payload)}
        except NotImplementedError:
            yield {"event": "error", "data": "That layer isn't implemented yet — keep building!"}
        except Exception as e:  # keys missing, provider error, etc.
            yield {"event": "error", "data": f"{type(e).__name__}: {e}"}

    return EventSourceResponse(events())


def main() -> None:  # `python -m briefer.playground`
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")


if __name__ == "__main__":
    main()
