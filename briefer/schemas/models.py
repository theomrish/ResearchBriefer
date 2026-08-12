"""canon/domain_models.py — FROZEN domain models for ResearchBriefer.

This module is the single source of truth for every research-domain object the
book uses. Every chapter IMPORTS these models; no chapter redefines them. The
book *introduces* each model in the chapter where it is first needed, but the
canonical definition lives here so all chapters agree on field names, types, and
semantics.

Conventions (canon, identical across all chapters):
  * Pydantic v2.
  * `from __future__ import annotations` at top of every module.
  * Type hints everywhere; field descriptions on every field so the prose can
    describe them consistently.

In the shipped capstone these are re-exported from `briefer/schemas/`.
"""

from __future__ import annotations

from datetime import date, datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# --------------------------------------------------------------------------- #
# Enumerations
# --------------------------------------------------------------------------- #
class Stance(str, Enum):
    """How one piece of evidence relates to the research question."""

    SUPPORTS = "supports"
    REFUTES = "refutes"
    UNCERTAIN = "uncertain"


class DocType(str, Enum):
    """The source-document types ResearchBriefer ingests."""

    ARTICLE = "article"
    REPORT = "report"
    PAPER = "paper"
    WEBPAGE = "webpage"
    TRANSCRIPT = "transcript"


class CaveatSeverity(str, Enum):
    """Severity bucket for a caveat / limitation on the research."""

    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


# --------------------------------------------------------------------------- #
# Primitive research objects (introduced Ch.1)
# --------------------------------------------------------------------------- #
class Topic(BaseModel):
    """The subject of a research brief, identified by a stable slug."""

    slug: str = Field(description="Lowercase kebab-case identifier, e.g. 'solid-state-batteries'.")
    title: Optional[str] = Field(
        default=None, description="Human-readable topic title, if known."
    )

    @field_validator("slug")
    @classmethod
    def _slugify(cls, v: str) -> str:
        v = v.strip().lower()
        if not v:
            raise ValueError("slug must be a non-empty string")
        return v


class Article(BaseModel):
    """A single article/news hit about a topic (from web search)."""

    title: str = Field(description="The article title/headline as published.")
    body: Optional[str] = Field(default=None, description="Optional article body.")
    source: Optional[str] = Field(default=None, description="Publisher name.")
    url: Optional[str] = Field(default=None, description="Canonical article URL.")
    published_at: Optional[datetime] = Field(
        default=None, description="Publication timestamp (UTC)."
    )
    topic: Optional[str] = Field(
        default=None, description="Primary topic slug the item concerns."
    )


class SourceDoc(BaseModel):
    """An ingestible source document (or a retrievable chunk-bearing doc)."""

    topic: str = Field(description="Topic slug the document belongs to.")
    doc_type: DocType = Field(description="article / report / paper / webpage / transcript.")
    published: Optional[date] = Field(
        default=None, description="Publication date the document covers, if known."
    )
    url: Optional[str] = Field(default=None, description="Source URL of the document.")
    text: Optional[str] = Field(
        default=None, description="Raw extracted text, when loaded for ingestion."
    )


class WebPage(BaseModel):
    """A fetched web page (the result of following a URL)."""

    url: str = Field(description="The fetched URL.")
    title: Optional[str] = Field(default=None, description="Page title, if extracted.")
    text: str = Field(description="Extracted main text of the page.")
    fetched_at: datetime = Field(description="Fetch timestamp (UTC).")


# --------------------------------------------------------------------------- #
# Cost & observability (introduced Ch.1, expanded Ch.4 / Ch.11)
# --------------------------------------------------------------------------- #
class CostRecord(BaseModel):
    """Token + dollar accounting for a single LLM call.

    Emitted by `briefer.llm.client` on every call. Aggregated into a
    per-request cost view by the Ch.11 dashboard.
    """

    model: str = Field(description="Model id used for the call.")
    input_tokens: int = Field(description="Prompt/input tokens billed.")
    output_tokens: int = Field(description="Completion/output tokens billed.")
    cached_input_tokens: int = Field(
        default=0, description="Input tokens served from prompt cache (discounted)."
    )
    input_cost_usd: float = Field(description="Dollar cost of input tokens.")
    output_cost_usd: float = Field(description="Dollar cost of output tokens.")
    total_cost_usd: float = Field(description="input_cost_usd + output_cost_usd.")
    latency_ms: Optional[float] = Field(
        default=None, description="Wall-clock latency of the call in milliseconds."
    )


# --------------------------------------------------------------------------- #
# The finding (introduced Ch.3) and caveats (Ch.3/Ch.7)
# --------------------------------------------------------------------------- #
class Finding(BaseModel):
    """A validated, structured interpretation of one piece of evidence.

    This is the core L3 output: the moment ResearchBriefer stops returning free
    text and starts returning a typed object the rest of the pipeline can trust.
    """

    stance: Stance = Field(description="How the evidence bears on the question: supports/refutes/uncertain.")
    claim: str = Field(
        min_length=1, description="One- to three-sentence assertion the evidence establishes."
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Model's self-reported confidence in [0,1]."
    )
    evidence: list[str] = Field(
        default_factory=list,
        description="Verbatim snippets from the source supporting the claim.",
    )


class Caveat(BaseModel):
    """A discrete limitation, gap, or conflicting-evidence note on the research."""

    label: str = Field(description="Short caveat label, e.g. 'single-source claim'.")
    severity: CaveatSeverity = Field(description="low / medium / high.")
    rationale: str = Field(description="Why this limits confidence, grounded in the source.")
    citation_ids: list[str] = Field(
        default_factory=list,
        description="Ids of Citations supporting this caveat (see Citation.id).",
    )


# --------------------------------------------------------------------------- #
# Retrieval & citations (introduced Ch.5)
# --------------------------------------------------------------------------- #
class Citation(BaseModel):
    """A pointer to the source span that grounds a claim."""

    id: str = Field(description="Stable id, referenced by Caveat/ResearchBrief.")
    source: str = Field(description="Document name or URL the span came from.")
    quote: str = Field(description="Verbatim quoted span supporting the claim.")
    loc: Optional[str] = Field(
        default=None, description="Locator: page/section/chunk index."
    )


# --------------------------------------------------------------------------- #
# Requests, specialist findings, briefs (introduced Ch.2 / Ch.10 / Ch.8)
# --------------------------------------------------------------------------- #
class ResearchRequest(BaseModel):
    """A request to research a topic. Drives dynamic prompt construction (Ch.2)."""

    topic: str = Field(description="Topic slug to research.")
    question: str = Field(description="The user's research question.")
    persona: str = Field(
        default="balanced",
        description="Research persona key, e.g. 'skeptical' | 'exploratory' | 'balanced'.",
    )
    depth: Optional[str] = Field(
        default=None, description="Optional research depth, e.g. 'quick', 'standard', 'deep'."
    )


class SpecialistFindings(BaseModel):
    """One specialist worker agent's contribution to a brief (Ch.10)."""

    specialist: str = Field(description="Worker name, e.g. 'RecentDevelopmentsResearcher'.")
    stance: Stance = Field(description="This specialist's directional read.")
    summary: str = Field(description="The specialist's reasoned summary.")
    confidence: float = Field(ge=0.0, le=1.0, description="Self-reported confidence.")
    citations: list[Citation] = Field(
        default_factory=list, description="Evidence backing these findings."
    )
    caveats: list[Caveat] = Field(
        default_factory=list, description="Caveats this specialist surfaced."
    )


class ResearchBrief(BaseModel):
    """The final synthesized, cited research brief ResearchBriefer produces (Ch.8+)."""

    topic: str = Field(description="Topic slug the brief concerns.")
    question: str = Field(description="The originating research question.")
    headline: str = Field(description="One-line synthesized answer.")
    overall_stance: Stance = Field(description="Reconciled overall stance on the question.")
    body: str = Field(description="The full prose brief.")
    specialist_findings: list[SpecialistFindings] = Field(
        default_factory=list, description="Per-specialist findings (multi-agent)."
    )
    caveats: list[Caveat] = Field(
        default_factory=list, description="Consolidated caveats / limitations."
    )
    citations: list[Citation] = Field(
        default_factory=list, description="All sources cited in the brief."
    )
    cost: Optional[CostRecord] = Field(
        default=None, description="Aggregated cost of producing this brief."
    )
    disclaimer: str = Field(
        default=(
            "This is automated research for informational purposes only. It may "
            "contain errors or omissions; verify against the cited primary sources."
        ),
        description="Accuracy disclaimer attached to every brief (Ch.9).",
    )
