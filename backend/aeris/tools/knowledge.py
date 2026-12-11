"""Knowledge tool (docs/07 §9, ADR-0010): consult_knowledge."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aeris.knowledge.store import conditions_hold, get_kb
from aeris.tools.base import Tool, ToolContext


class ConsultKnowledgeInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: str = Field(description="what you need to know, e.g. 'validation for grouped customers with repeated rows'")
    k: int = Field(4, ge=1, le=8, description="number of practice cards")
    include_passages: bool = Field(False, description="also return source passages (longer, cite-able)")


class KnowledgeCardOut(BaseModel):
    id: str
    title: str
    guidance: str
    rationale: str
    discipline: str
    severity: str
    conditions: list[str]
    applies_now: bool = Field(description="all of the card's conditions hold for the current dataset/run")
    sources: list[str]


class PassageOut(BaseModel):
    heading: str
    text: str
    url: str
    license: str


class ConsultKnowledgeOutput(BaseModel):
    cards: list[KnowledgeCardOut]
    passages: list[PassageOut]
    related_concepts: list[str]
    knowledge_version: str


class ConsultKnowledge(Tool):
    name = "consult_knowledge"
    group = "meta"
    description = ("Look up professional data-science practice (validation design, leakage, metrics, imbalance, "
                   "tuning, calibration, fairness, statistics...) in the built-in knowledge graph. Read-only; use it "
                   "before unusual decisions and cite card ids in your rationale.")
    Input = ConsultKnowledgeInput
    Output = ConsultKnowledgeOutput

    def run(self, inp: ConsultKnowledgeInput, ctx: ToolContext) -> ConsultKnowledgeOutput:
        from aeris.agent.context import run_signals

        kb = get_kb(ctx.app.workspace.root)
        signals = run_signals(ctx.project, ctx.state)
        embed_fn = _embed_fn(ctx, kb)
        kinds: tuple[Literal["card", "chunk"], ...] = ("card", "chunk") if inp.include_passages else ("card",)
        hits = kb.search(inp.query, k=inp.k + (3 if inp.include_passages else 0), kinds=kinds, embed_fn=embed_fn)
        cards: list[KnowledgeCardOut] = []
        passages: list[PassageOut] = []
        for h in hits:
            if h.card is not None and len(cards) < inp.k:
                c = h.card
                urls = sorted({ch.url for x in c.chunk_ids if (ch := kb.chunk(x)) is not None})[:3]
                cards.append(KnowledgeCardOut(id=c.id, title=c.title, guidance=c.guidance, rationale=c.rationale,
                                              discipline=c.discipline, severity=c.severity, conditions=c.conditions,
                                              applies_now=conditions_hold(c.conditions, signals), sources=urls))
            elif h.chunk is not None and len(passages) < 3:
                passages.append(PassageOut(heading=h.chunk.heading, text=h.chunk.text[:700], url=h.chunk.url,
                                           license=h.chunk.license))
        concept_ids = kb.concepts_for(inp.query + " " + " ".join(c.title for c in cards), limit=4)
        related = []
        for cid in concept_ids:
            for n in kb.neighbors(cid, limit=3):
                related.append(f"{kb.concepts[cid].name} -{n['rel']}-> {n['name']}")
        return ConsultKnowledgeOutput(cards=cards, passages=passages, related_concepts=related[:8],
                                      knowledge_version=kb.version)

    def summarize(self, out: ConsultKnowledgeOutput) -> str:
        if not out.cards:
            return "no matching practice"
        return "; ".join(f"[{c.id}] {c.title}: {c.guidance[:160]}" for c in out.cards)


def _embed_fn(ctx: ToolContext, kb):
    llm = ctx.llm
    if llm is None or kb.embedding_model is None or getattr(llm, "mock", None) is not None:
        return None
    from aeris.llm.policy import allowed
    from aeris.llm.providers import PROVIDERS

    if not PROVIDERS[kb.embedding_model.split(":", 1)[0]].configured or not allowed(kb.embedding_model):
        return None  # lexical + graph retrieval only

    def fn(texts: list[str]):
        return llm.embed(texts, model_ref=kb.embedding_model, dimensions=kb.embedding_dims)[0]

    return fn


TOOLS: list[Tool] = [ConsultKnowledge()]
