"""Knowledge base builder (ADR-0010, docs/19 §3): fetch -> chunk -> LLM extraction -> canonicalize -> synthesize
-> embed -> write. Re-runs are cheap: downloads and LLM responses are cached in `cache_dir`.

`aeris knowledge build` runs this for the built-in sources (maintainers) or for a workspace's own sources
(`<workspace>/knowledge/sources.yaml`, users). Costs are tracked and capped with `max_usd`.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

from aeris.knowledge.schema import (
    Chunk,
    ChunkExtraction,
    Concept,
    Discipline,
    DisciplineSynthesis,
    Manifest,
    PracticeCard,
    Relation,
    Source,
    XCard,
)
from aeris.knowledge.store import BM25, tokenize
from aeris.knowledge.text import chunk_sections, fetch, to_sections

TAXONOMY_PATH = Path(__file__).parent / "taxonomy.yaml"
SOURCES_PATH = Path(__file__).parent / "sources.yaml"
PHASES = ["UNDERSTAND", "EDA", "PREPARE", "BASELINE", "SEARCH", "REFINE", "FINALIZE", "REPORT"]
Log = Callable[[str], None]


def load_taxonomy() -> dict:
    return yaml.safe_load(TAXONOMY_PATH.read_text(encoding="utf-8"))


def load_sources(path: Path) -> list[Source]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [Source.model_validate(s) for s in data.get("sources") or []]


def slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")[:80]


def _norm_name(name: str) -> str:
    n = re.sub(r"\s+", " ", name.strip().strip("\"'`").lower())
    return re.sub(r"^(the|a|an) ", "", n)


@dataclass
class BuildConfig:
    out_dir: Path
    cache_dir: Path
    sources: list[Source]
    extraction_model: str = "openai:gpt-4.1-mini"
    synthesis_model: str | None = "openai:gpt-5.5"
    embedding_model: str | None = "openai:text-embedding-3-small"
    embedding_dims: int = 512
    max_usd: float = 8.0
    workers: int = 8
    origin: str = "extracted"
    id_prefix: str = ""
    log: Log = field(default=print)


class _Budget:
    def __init__(self, max_usd: float):
        self.max_usd = max_usd
        self.spent = 0.0
        self.lock = threading.Lock()

    def check(self, est: float) -> None:
        from aeris.llm.adapter import BudgetExhausted

        if self.spent + est > self.max_usd:
            raise BudgetExhausted(f"knowledge build budget ${self.max_usd:.2f} reached (spent ${self.spent:.2f})")

    def add(self, usd: float) -> None:
        with self.lock:
            self.spent += usd


def _extraction_prompt(tax: dict) -> str:
    disc = "\n".join(f"- {k}: {v['description']}" for k, v in tax["disciplines"].items())
    cond = "\n".join(f"- {k}: {v}" for k, v in tax["conditions"].items())
    rels = "\n".join(f"- {k}: {v}" for k, v in tax["relations"].items())
    return f"""You build a knowledge graph of professional data-science practice for an autonomous tabular-ML agent.
From ONE source passage, extract:
1. concepts (0-8): techniques, metrics, model families, pitfalls, principles, data issues, statistics, libraries.
   Use short canonical lowercase names ("stratified k-fold", "target encoding", "data leakage", "roc auc").
2. relations (0-8) between YOUR listed concepts, using only these predicates:
{rels}
3. practice cards (0-2; 3 only for passages dense with distinct practices): concrete, actionable guidance a
   senior data scientist would follow on tabular data, saying WHAT to do and WHEN, not just "check X".
   Skip API trivia (argument names, CLI flags), installation, history, biographies and anything not actionable.
   Write in your own words; never copy sentences. Each card has a discipline, the workflow phases where it applies
   ({", ".join(PHASES)}), and conditions: dataset signals that must ALL hold for the card to apply (leave empty if
   the practice is always relevant). Use only these condition ids:
{cond}
Disciplines:
{disc}
Severity: warning = ignoring it gives wrong/optimistic results; advice = usually improves results; info = context.
Only state what the passage supports. Return empty lists if the passage has nothing useful."""


def _synthesis_prompt() -> str:
    return """You are a principal data scientist (Kaggle grandmaster and industry lead) curating the playbook of an
autonomous tabular-ML agent. For the given discipline you receive its description, the practice cards already
extracted from documentation, and evidence excerpts. Write:
1. overview: the discipline's core principles in 120-200 words, concrete and opinionated, for tabular ML.
2. cards: 5-10 high-value professional practices that are MISSING or underrepresented in the existing cards
   (e.g. competition-proven and industry-proven techniques, sanity checks, failure modes). Be specific and
   correct; prefer widely accepted practice over novelty. Each card: discipline id, phases, conditions (from the
   allowed condition ids only), severity. Never duplicate an existing card."""


class Builder:
    def __init__(self, cfg: BuildConfig, llm=None):
        from aeris.llm.adapter import LLMClient

        self.cfg = cfg
        self.tax = load_taxonomy()
        self.budget = _Budget(cfg.max_usd)
        routes = {"extract": {"model": cfg.extraction_model, "fallbacks": []}}
        if cfg.synthesis_model:
            routes["synth"] = {"model": cfg.synthesis_model, "fallbacks": []}
        self.llm = llm or LLMClient(routes=routes, cache_dir=cfg.cache_dir / "llm", budget_check=self.budget.check)
        self.log = cfg.log

    # ------------------------------------------------------------------ steps
    def chunks(self) -> list[Chunk]:
        cfg = self.cfg

        def one(src: Source) -> list[Chunk]:
            try:
                return chunk_sections(src, to_sections(src, fetch(src, cfg.cache_dir / "raw")))
            except Exception as e:
                self.log(f"  ! {src.id}: {str(e)[:160]}")
                return []

        with ThreadPoolExecutor(4) as ex:
            parts = list(ex.map(one, cfg.sources))
        out = [c for p in parts for c in p]
        if cfg.id_prefix:
            for c in out:
                c.id = cfg.id_prefix + c.id
        self.log(f"chunks: {len(out)} from {sum(1 for p in parts if p)}/{len(cfg.sources)} sources")
        return out

    def extract(self, chunks: list[Chunk]) -> dict[str, ChunkExtraction]:
        system = _extraction_prompt(self.tax)
        titles = {s.id: s.title or s.id for s in self.cfg.sources}
        done: dict[str, ChunkExtraction] = {}
        lock = threading.Lock()
        from aeris.llm.adapter import BudgetExhausted

        stop = threading.Event()

        def one(c: Chunk) -> None:
            if stop.is_set():
                return
            user = (f"Source: {titles.get(c.source_id, c.source_id)} ({c.url})\nSection: {c.heading}\n"
                    f"Discipline hints: {', '.join(c.disciplines)}\n\nPASSAGE:\n{c.text}")
            try:
                res = self.llm.call("extract", [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    response_model=ChunkExtraction, temperature=0.0, max_output_tokens=1400,
                                    purpose="knowledge_extract")
            except BudgetExhausted as e:
                stop.set()
                self.log(f"  ! {e}")
                return
            except Exception as e:
                self.log(f"  ! extract {c.id}: {str(e)[:160]}")
                return
            self.budget.add(res.cost_usd)
            with lock:
                done[c.id] = res.parsed
                if len(done) % 100 == 0:
                    self.log(f"  extracted {len(done)}/{len(chunks)} (${self.budget.spent:.2f})")

        if self.llm.mock is None:  # a mocked client never reaches a provider, so there is no client to build
            self.llm._client(self.cfg.extraction_model.split(":", 1)[0])
        with ThreadPoolExecutor(self.cfg.workers) as ex:
            list(ex.map(one, chunks))
        self.log(f"extraction: {len(done)}/{len(chunks)} chunks, ${self.budget.spent:.2f}")
        return done

    def assemble(self, chunks: list[Chunk], ext: dict[str, ChunkExtraction]
                 ) -> tuple[dict[str, Concept], list[Relation], list[PracticeCard]]:
        tax = self.tax
        disc_ids = set(tax["disciplines"])
        conds = set(tax["conditions"])
        kinds = set(tax["concept_kinds"])
        by_chunk = {c.id: c for c in chunks}
        concepts: dict[str, Concept] = {}
        freq: Counter[str] = Counter()
        rels: dict[tuple[str, str, str], Relation] = {}
        cards: list[PracticeCard] = []
        for cid, x in ext.items():
            ch = by_chunk[cid]
            local: dict[str, str] = {}
            for xc in x.concepts:
                name = _norm_name(xc.name)
                if not name or len(name) > 80:
                    continue
                k = slug(name)
                local[name] = k
                freq[k] += 1
                c = concepts.get(k)
                if c is None:
                    concepts[k] = Concept(id=k, name=name, kind=xc.kind if xc.kind in kinds else "concept",
                                          description=xc.description, disciplines=list(ch.disciplines),
                                          chunk_ids=[cid])
                else:
                    c.chunk_ids.append(cid)
                    c.disciplines = sorted(set(c.disciplines) | set(ch.disciplines))
            for xr in x.relations:
                a, b = local.get(_norm_name(xr.src)), local.get(_norm_name(xr.dst))
                if a and b and a != b:
                    key = (a, xr.rel, b)
                    if key in rels:
                        rels[key].chunk_ids.append(cid)
                    else:
                        rels[key] = Relation(src=a, rel=xr.rel, dst=b, chunk_ids=[cid])
            for i, xcard in enumerate(x.cards):
                cards.append(self._card(xcard, f"{cid}~{i}", disc_ids, conds, ch.disciplines,
                                        [local.get(_norm_name(n)) or slug(n) for n in xcard.concepts], [cid]))
        self.log(f"raw graph: {len(concepts)} concepts, {len(rels)} relations, {len(cards)} cards")
        concepts, alias_of = self._merge_concepts(concepts, freq)
        merged_rels: dict[tuple[str, str, str], Relation] = {}
        for r in rels.values():
            a, b = alias_of.get(r.src, r.src), alias_of.get(r.dst, r.dst)
            if a == b or a not in concepts or b not in concepts:
                continue
            key = (a, r.rel, b)
            if key in merged_rels:
                merged_rels[key].chunk_ids += r.chunk_ids
            else:
                merged_rels[key] = Relation(src=a, rel=r.rel, dst=b, chunk_ids=list(r.chunk_ids))
        for card in cards:
            card.concepts = sorted({alias_of.get(c, c) for c in card.concepts if alias_of.get(c, c) in concepts})
        return concepts, list(merged_rels.values()), cards

    def _card(self, x: XCard, cid: str, disc_ids: set[str], conds: set[str], hints: list[str],
              concepts: list[str | None], chunk_ids: list[str]) -> PracticeCard:
        disc = x.discipline if x.discipline in disc_ids else (hints[0] if hints else "model_selection")
        phases = [p for p in x.phases if p in PHASES] or list(self.tax["disciplines"][disc]["phases"])
        return PracticeCard(id="kc_" + hashlib.sha1(f"{cid}|{x.title}".encode()).hexdigest()[:12],
                            title=x.title.strip()[:120], guidance=x.guidance.strip(), rationale=x.rationale.strip(),
                            discipline=disc, phases=phases, conditions=sorted({c for c in x.conditions if c in conds}),
                            severity=x.severity, concepts=[c for c in concepts if c], chunk_ids=chunk_ids,
                            origin=self.cfg.origin)  # type: ignore[arg-type]

    def _merge_concepts(self, concepts: dict[str, Concept], freq: Counter[str]
                        ) -> tuple[dict[str, Concept], dict[str, str]]:
        """Merge near-duplicate concept names (same kind, cosine >= 0.93 on name embeddings)."""
        alias_of: dict[str, str] = {}
        if not self.cfg.embedding_model or len(concepts) < 2:
            return concepts, alias_of
        ids = sorted(concepts, key=lambda k: (-freq[k], k))
        vecs = self._embed([concepts[k].name for k in ids], dims=256)
        canon: list[int] = []
        for i, k in enumerate(ids):
            target = None
            if canon:
                cand = np.array(canon)
                sims = vecs[cand] @ vecs[i]
                j = int(np.argmax(sims))
                if sims[j] >= 0.93 and concepts[ids[cand[j]]].kind == concepts[k].kind:
                    target = ids[cand[j]]
            if target is None:
                canon.append(i)
                continue
            alias_of[k] = target
            t = concepts[target]
            t.aliases = sorted(set(t.aliases) | {concepts[k].name})
            t.chunk_ids += concepts[k].chunk_ids
            t.disciplines = sorted(set(t.disciplines) | set(concepts[k].disciplines))
        out = {k: v for k, v in concepts.items() if k not in alias_of}
        for c in out.values():
            c.chunk_ids = sorted(set(c.chunk_ids))[:30]
        self.log(f"concepts: {len(concepts)} -> {len(out)} after merging {len(alias_of)} aliases")
        return out, alias_of

    def dedup_cards(self, cards: list[PracticeCard], threshold: float = 0.92) -> list[PracticeCard]:
        if not self.cfg.embedding_model or len(cards) < 2:
            return cards
        order = sorted(range(len(cards)), key=lambda i: (cards[i].origin != "extracted", -len(cards[i].concepts),
                                                         cards[i].id))
        vecs = self._embed([f"{cards[i].title}. {cards[i].guidance}" for i in order], dims=256)
        kept: list[int] = []
        out: list[PracticeCard] = []
        for pos, i in enumerate(order):
            c = cards[i]
            if kept:
                sims = vecs[np.array(kept)] @ vecs[pos]
                j = int(np.argmax(sims))
                if sims[j] >= threshold:
                    keep = out[j]
                    keep.chunk_ids = sorted(set(keep.chunk_ids) | set(c.chunk_ids))[:12]
                    keep.concepts = sorted(set(keep.concepts) | set(c.concepts))
                    if c.severity == "warning":
                        keep.severity = "warning"
                    continue
            kept.append(pos)
            out.append(c)
        self.log(f"cards: {len(cards)} -> {len(out)} after dedup")
        return out

    def synthesize(self, cards: list[PracticeCard], chunks: list[Chunk]) -> tuple[dict[str, str], list[PracticeCard]]:
        if not self.cfg.synthesis_model:
            return {}, []
        tax = self.tax
        disc_ids, conds = set(tax["disciplines"]), set(tax["conditions"])
        bm = BM25([tokenize(f"{c.heading} {c.text}") for c in chunks])
        by_disc: dict[str, list[PracticeCard]] = defaultdict(list)
        for c in cards:
            by_disc[c.discipline].append(c)
        overviews: dict[str, str] = {}
        new_cards: list[PracticeCard] = []
        system = _synthesis_prompt() + "\nAllowed condition ids: " + ", ".join(sorted(conds)) + \
            "\nPhases: " + ", ".join(PHASES)

        def one(item: tuple[str, dict]) -> None:
            did, d = item
            scores = bm.scores(tokenize(d["name"] + " " + d["description"]))
            top = [chunks[i] for i in sorted(scores, key=lambda i: -scores[i])[:6]]
            existing = "\n".join(f"- {c.title}: {c.guidance[:140]}" for c in by_disc.get(did, [])[:70])
            evidence = "\n\n".join(f"[{c.id}] {c.heading}\n{c.text[:1200]}" for c in top)
            user = (f"Discipline id: {did}\nName: {d['name']}\nDescription: {d['description']}\n"
                    f"Default phases: {d['phases']}\n\nEXISTING CARDS:\n{existing or '(none)'}\n\nEVIDENCE:\n{evidence}")
            try:
                res = self.llm.call("synth", [{"role": "system", "content": system}, {"role": "user", "content": user}],
                                    response_model=DisciplineSynthesis, max_output_tokens=9000,
                                    purpose="knowledge_synthesis")
            except Exception as e:
                self.log(f"  ! synth {did}: {str(e)[:160]}")
                return
            self.budget.add(res.cost_usd)
            out: DisciplineSynthesis = res.parsed
            overviews[did] = out.overview.strip()
            for i, xc in enumerate(out.cards[:10]):
                xc.discipline = did if xc.discipline not in disc_ids else xc.discipline
                card = self._card(xc, f"synth:{did}~{i}", disc_ids, conds, [did], [slug(_norm_name(n)) for n in xc.concepts],
                                  [c.id for c in top[:2]])
                card.origin = "synthesized"
                new_cards.append(card)

        with ThreadPoolExecutor(min(6, self.cfg.workers)) as ex:
            list(ex.map(one, list(tax["disciplines"].items())))
        self.log(f"synthesis: {len(overviews)} overviews, {len(new_cards)} cards, total ${self.budget.spent:.2f}")
        return overviews, new_cards

    def _embed(self, texts: list[str], dims: int | None = None) -> np.ndarray:
        assert self.cfg.embedding_model
        cache = self.cfg.cache_dir / "emb"
        cache.mkdir(parents=True, exist_ok=True)
        d = dims or self.cfg.embedding_dims
        keys = [hashlib.sha256(f"{self.cfg.embedding_model}|{d}|{t}".encode()).hexdigest()[:32] for t in texts]
        store_path = cache / f"{slug(self.cfg.embedding_model)}-{d}.npz"
        known: dict[str, np.ndarray] = {}
        if store_path.exists():
            z = np.load(store_path)
            known = dict(zip(z["keys"].tolist(), z["vecs"], strict=False))
        missing = [i for i, k in enumerate(keys) if k not in known]
        if missing:
            vecs, cost = self.llm.embed([texts[i] for i in missing], model_ref=self.cfg.embedding_model, dimensions=d)
            self.budget.add(cost)
            for i, v in zip(missing, vecs, strict=True):
                known[keys[i]] = np.asarray(v, dtype=np.float32)
            np.savez(store_path, keys=np.array(list(known)), vecs=np.stack(list(known.values())))
        m = np.stack([known[k] for k in keys]).astype(np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True).clip(min=1e-9)
        return m

    # ------------------------------------------------------------------ run
    def run(self) -> Manifest:
        cfg = self.cfg
        chunks = self.chunks()
        ext = self.extract(chunks)
        concepts, relations, cards = self.assemble(chunks, ext)
        cards = self.dedup_cards(cards)
        overviews, synth = self.synthesize(cards, chunks)
        cards = self.dedup_cards(cards + synth) if synth else cards
        # disciplines: hubs of the graph
        disciplines = [Discipline(id=k, name=v["name"], description=v["description"], phases=v["phases"],
                                  overview=overviews.get(k, "")) for k, v in self.tax["disciplines"].items()]
        # keep only concepts that matter: mentioned by a card, in a relation, or seen at least twice
        used = {c for card in cards for c in card.concepts} | {r.src for r in relations} | {r.dst for r in relations}
        concepts = {k: v for k, v in concepts.items() if k in used or len(v.chunk_ids) >= 2}
        relations = [r for r in relations if r.src in concepts and r.dst in concepts]
        cards.sort(key=lambda c: (c.discipline, c.origin, c.id))
        kept_chunks = chunks
        cfg.out_dir.mkdir(parents=True, exist_ok=True)
        emb_model = cfg.embedding_model
        if emb_model:
            cv = self._embed([f"{c.title}. {c.guidance} {c.rationale}" for c in cards])
            kv = self._embed([f"{c.heading}\n{c.text}" for c in kept_chunks])
            np.save(cfg.out_dir / "cards.f16.npy", cv.astype(np.float16))
            np.save(cfg.out_dir / "chunks.f16.npy", kv.astype(np.float16))
        _write_jsonl(cfg.out_dir / "disciplines.jsonl", disciplines)
        _write_jsonl(cfg.out_dir / "concepts.jsonl", sorted(concepts.values(), key=lambda c: c.id))
        _write_jsonl(cfg.out_dir / "relations.jsonl", sorted(relations, key=lambda r: (r.src, r.rel, r.dst)))
        _write_jsonl(cfg.out_dir / "cards.jsonl", cards)
        _write_jsonl(cfg.out_dir / "chunks.jsonl", kept_chunks)
        used_sources = {c.source_id for c in kept_chunks}
        (cfg.out_dir / "sources.json").write_text(json.dumps(
            [s.model_dump() for s in cfg.sources if s.id in used_sources], indent=1, ensure_ascii=False),
            encoding="utf-8")
        content_hash = hashlib.sha256((cfg.out_dir / "cards.jsonl").read_bytes()
                                      + (cfg.out_dir / "chunks.jsonl").read_bytes()).hexdigest()[:10]
        man = Manifest(version=content_hash, built_at=datetime.now(UTC).isoformat(timespec="seconds"),
                       embedding_model=emb_model, embedding_dims=cfg.embedding_dims if emb_model else None,
                       extraction_model=cfg.extraction_model, synthesis_model=cfg.synthesis_model,
                       counts={"sources": len(used_sources), "chunks": len(kept_chunks), "concepts": len(concepts),
                               "relations": len(relations), "cards": len(cards),
                               "cards_synthesized": sum(c.origin == "synthesized" for c in cards)},
                       cost_usd=round(self.budget.spent, 4))
        (cfg.out_dir / "manifest.json").write_text(man.model_dump_json(indent=1), encoding="utf-8")
        self.log(f"wrote {cfg.out_dir} {man.counts} cost ${man.cost_usd:.2f}")
        return man


def _write_jsonl(path: Path, items: list) -> None:
    path.write_text("".join(x.model_dump_json(exclude_defaults=False) + "\n" for x in items), encoding="utf-8")
