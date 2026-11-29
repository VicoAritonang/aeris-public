"""Knowledge base routes (docs/11 §1b, ADR-0010): stats, search, cards, disciplines and graph neighbourhoods."""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Query

from aeris.api.deps import app_ctx
from aeris.knowledge.store import get_kb
from aeris.services.context import AppContext

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])


@router.get("/stats")
def stats(app: AppContext = Depends(app_ctx)):
    kb = get_kb(app.workspace.root)
    return {**kb.stats(), "manifests": [m.model_dump() for m in kb.manifests]}


@router.get("/search")
def search(q: str = Query(..., min_length=2), k: int = Query(8, ge=1, le=30),
           kind: Literal["all", "card", "chunk"] = "all", phase: str | None = None, discipline: str | None = None,
           app: AppContext = Depends(app_ctx)):
    kb = get_kb(app.workspace.root)
    kinds: tuple = ("card", "chunk") if kind == "all" else (kind,)
    hits = kb.search(q, k=k, kinds=kinds, phase=phase, discipline=discipline)
    concept_ids = kb.concepts_for(q + " " + " ".join(h.card.title for h in hits if h.card), limit=6)
    return {"hits": [h.as_dict() for h in hits], "concepts": concept_ids, "version": kb.version}


@router.get("/disciplines")
def disciplines(app: AppContext = Depends(app_ctx)):
    kb = get_kb(app.workspace.root)
    counts: dict[str, int] = {}
    for c in kb.cards:
        counts[c.discipline] = counts.get(c.discipline, 0) + 1
    return [{**d.model_dump(), "n_cards": counts.get(d.id, 0)} for d in kb.disciplines.values()]


@router.get("/cards")
def cards(discipline: str | None = None, phase: str | None = None, severity: str | None = None,
          limit: int = Query(200, ge=1, le=2000), app: AppContext = Depends(app_ctx)):
    kb = get_kb(app.workspace.root)
    out = [c for c in kb.cards if (discipline is None or c.discipline == discipline)
           and (phase is None or phase in c.phases) and (severity is None or c.severity == severity)]
    return [c.model_dump() for c in out[:limit]]


@router.get("/cards/{card_id}")
def card(card_id: str, app: AppContext = Depends(app_ctx)):
    kb = get_kb(app.workspace.root)
    c = kb.card(card_id)
    if c is None:
        raise HTTPException(404, f"unknown card {card_id}")
    chunks = [ch.model_dump() for x in c.chunk_ids if (ch := kb.chunk(x)) is not None]
    return {**c.model_dump(), "evidence": chunks,
            "concepts_detail": [kb.concepts[x].model_dump() for x in c.concepts if x in kb.concepts]}


@router.get("/graph")
def graph(concept: list[str] = Query(default_factory=list), q: str | None = None, depth: int = Query(1, ge=1, le=3),
          max_nodes: int = Query(60, ge=5, le=300), app: AppContext = Depends(app_ctx)):
    """Concept neighbourhood as node-link JSON. Seeds: explicit concept ids, or concepts matched in `q`."""
    kb = get_kb(app.workspace.root)
    seeds = list(concept) or (kb.concepts_for(q, limit=4) if q else [])
    if not seeds:
        # default view: the most connected concepts
        deg: dict[str, int] = {}
        for r in kb.relations:
            deg[r.src] = deg.get(r.src, 0) + 1
            deg[r.dst] = deg.get(r.dst, 0) + 1
        seeds = [k for k, _ in sorted(deg.items(), key=lambda x: -x[1])[:6]]
    return {"seeds": seeds, **kb.subgraph(seeds, depth=depth, max_nodes=max_nodes)}
