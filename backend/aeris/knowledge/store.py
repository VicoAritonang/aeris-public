"""Knowledge base runtime: load, hybrid retrieval (BM25 + optional dense + graph) and context selection (ADR-0010).

A knowledge directory holds `manifest.json`, `disciplines.jsonl`, `concepts.jsonl`, `relations.jsonl`,
`cards.jsonl`, `chunks.jsonl`, `sources.json` and optional `cards.f16.npy` / `chunks.f16.npy` embeddings (rows in
file order, L2-normalized). The built-in base ships in `aeris/knowledge/data/`; a workspace may add its own in
`<workspace>/knowledge/` (built with `aeris knowledge add`), which is merged on top.
"""

from __future__ import annotations

import json
import math
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from aeris.knowledge.schema import Chunk, Concept, Discipline, Manifest, PracticeCard, Relation, Source

BUILTIN_DIR = Path(__file__).parent / "data"
EmbedFn = Callable[[list[str]], np.ndarray]
Kind = Literal["card", "chunk"]

_STOP = set(["a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "be", "by", "with", "as", "at", "from", "that", "this", "it", "its", "into", "than", "then", "can", "should", "when", "which", "use", "using", "used", "may", "not", "no", "do", "does", "we", "you", "your", "their", "they", "there", "these", "those", "if", "but", "so", "such", "also", "more", "most", "very", "how", "what", "why", "where", "all", "any", "each", "per", "via", "vs"])
_SEVERITY_W = {"warning": 1.5, "advice": 0.6, "info": 0.1}


_SUFFIXES = ("ings", "ing", "ers", "er", "ies", "s")
TASK_CONDITIONS = {"binary", "multiclass", "regression", "clustering"}


def _stem(t: str) -> str:
    """Light suffix stripping so 'encodings', 'encoding' and 'encoder' meet (applied until stable)."""
    for _ in range(2):
        if len(t) <= 4 or not t.isalpha():
            return t
        for suf in _SUFFIXES:
            if t.endswith(suf) and len(t) - len(suf) >= 4:
                if suf == "s" and t.endswith(("ss", "us", "is")):
                    return t
                t = t[:-3] + "y" if suf == "ies" else t[: -len(suf)]
                break
        else:
            return t
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in re.findall(r"[a-z0-9]+(?:[-_][a-z0-9]+)*", text.lower()) if t not in _STOP and len(t) > 1]


def conditions_hold(conditions: list[str], signals: set[str]) -> bool:
    """All non-task conditions must hold; several task types on one card mean 'any of them'."""
    tasks = TASK_CONDITIONS.intersection(conditions)
    rest = set(conditions) - TASK_CONDITIONS
    return rest <= signals and (not tasks or bool(tasks & signals))


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.4, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tf = [Counter(d) for d in docs]
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if len(docs) else 1.0
        df: Counter[str] = Counter()
        for d in self.tf:
            df.update(d.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        self.postings: dict[str, list[int]] = defaultdict(list)
        for i, d in enumerate(self.tf):
            for t in d:
                self.postings[t].append(i)

    def scores(self, query: list[str]) -> dict[int, float]:
        out: dict[int, float] = defaultdict(float)
        for t in set(query):
            idf = self.idf.get(t)
            if idf is None:
                continue
            for i in self.postings[t]:
                f = self.tf[i][t]
                out[i] += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return out


@dataclass
class Hit:
    kind: Kind
    id: str
    score: float
    card: PracticeCard | None = None
    chunk: Chunk | None = None

    def as_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {"kind": self.kind, "id": self.id, "score": round(self.score, 4)}
        if self.card is not None:
            d.update(self.card.model_dump())
        if self.chunk is not None:
            d.update(self.chunk.model_dump())
        return d


@dataclass
class KnowledgeBase:
    disciplines: dict[str, Discipline] = field(default_factory=dict)
    concepts: dict[str, Concept] = field(default_factory=dict)
    relations: list[Relation] = field(default_factory=list)
    cards: list[PracticeCard] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    sources: dict[str, Source] = field(default_factory=dict)
    card_emb: np.ndarray | None = None
    chunk_emb: np.ndarray | None = None
    manifests: list[Manifest] = field(default_factory=list)
    embedding_model: str | None = None
    embedding_dims: int | None = None

    def __post_init__(self) -> None:
        self._index()

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, dirs: Iterable[Path]) -> KnowledgeBase:
        kb = cls()
        card_embs: list[np.ndarray] = []
        chunk_embs: list[np.ndarray] = []
        emb_ok = True
        for d in dirs:
            if not (d / "manifest.json").exists():
                continue
            man = Manifest.model_validate_json((d / "manifest.json").read_text(encoding="utf-8"))
            kb.manifests.append(man)
            kb.disciplines.update({x.id: x for x in _jsonl(d / "disciplines.jsonl", Discipline)})
            for c in _jsonl(d / "concepts.jsonl", Concept):
                prev = kb.concepts.get(c.id)
                if prev is not None:
                    prev.chunk_ids += c.chunk_ids
                    prev.aliases = sorted(set(prev.aliases) | set(c.aliases))
                else:
                    kb.concepts[c.id] = c
            kb.relations += _jsonl(d / "relations.jsonl", Relation)
            cards = _jsonl(d / "cards.jsonl", PracticeCard)
            chunks = _jsonl(d / "chunks.jsonl", Chunk)
            kb.cards += cards
            kb.chunks += chunks
            if (d / "sources.json").exists():
                for s in json.loads((d / "sources.json").read_text(encoding="utf-8")):
                    kb.sources[s["id"]] = Source.model_validate(s)
            same_space = kb.embedding_model in (None, man.embedding_model) and kb.embedding_dims in (None, man.embedding_dims)
            ce, ke = d / "cards.f16.npy", d / "chunks.f16.npy"
            if emb_ok and man.embedding_model and same_space and ce.exists() and ke.exists():
                a, b = np.load(ce), np.load(ke)
                if a.shape[0] == len(cards) and b.shape[0] == len(chunks):
                    card_embs.append(a)
                    chunk_embs.append(b)
                    kb.embedding_model, kb.embedding_dims = man.embedding_model, man.embedding_dims
                    continue
            emb_ok = emb_ok and not (cards or chunks)  # a dir without vectors disables dense retrieval
        if emb_ok and card_embs:
            kb.card_emb = np.concatenate(card_embs).astype(np.float32)
            kb.chunk_emb = np.concatenate(chunk_embs).astype(np.float32)
        else:
            kb.embedding_model = kb.embedding_dims = None
        kb._index()
        return kb

    def _index(self) -> None:
        self._card_bm25 = BM25([tokenize(f"{c.title} {c.title} {c.guidance} {c.rationale} {' '.join(c.concepts)} "
                                         f"{c.discipline.replace('_', ' ')}") for c in self.cards])
        self._chunk_bm25 = BM25([tokenize(f"{c.heading} {c.text}") for c in self.chunks])
        self._card_pos = {c.id: i for i, c in enumerate(self.cards)}
        self._chunk_pos = {c.id: i for i, c in enumerate(self.chunks)}
        self._adj: dict[str, list[tuple[str, str]]] = defaultdict(list)
        for r in self.relations:
            self._adj[r.src].append((r.rel, r.dst))
            self._adj[r.dst].append((f"~{r.rel}", r.src))

    @property
    def version(self) -> str:
        return "+".join(m.version for m in self.manifests) or "empty"

    def stats(self) -> dict[str, Any]:
        return {"version": self.version, "disciplines": len(self.disciplines), "concepts": len(self.concepts),
                "relations": len(self.relations), "cards": len(self.cards), "chunks": len(self.chunks),
                "sources": len(self.sources), "dense": self.card_emb is not None,
                "embedding_model": self.embedding_model,
                "cards_by_discipline": dict(Counter(c.discipline for c in self.cards).most_common()),
                "licenses": dict(Counter(s.license for s in self.sources.values()).most_common())}

    def card(self, cid: str) -> PracticeCard | None:
        i = self._card_pos.get(cid)
        return self.cards[i] if i is not None else None

    def chunk(self, cid: str) -> Chunk | None:
        i = self._chunk_pos.get(cid)
        return self.chunks[i] if i is not None else None

    # ------------------------------------------------------------------ retrieval
    def search(self, query: str, k: int = 6, kinds: tuple[Kind, ...] = ("card", "chunk"), phase: str | None = None,
               discipline: str | None = None, embed_fn: EmbedFn | None = None) -> list[Hit]:
        """Hybrid retrieval: BM25 and (when vectors + embed_fn exist) dense cosine, fused by reciprocal rank."""
        q = tokenize(query)
        qv: np.ndarray | None = None
        if embed_fn is not None and self.card_emb is not None:
            try:
                qv = np.asarray(embed_fn([query])[0], dtype=np.float32)
                qv /= np.linalg.norm(qv) or 1.0
            except Exception:
                qv = None
        hits: list[Hit] = []
        if "card" in kinds:
            keep = [i for i, c in enumerate(self.cards)
                    if (phase is None or not c.phases or phase in c.phases)
                    and (discipline is None or c.discipline == discipline)]
            for i, s in _fuse(self._card_bm25.scores(q), self.card_emb, qv, keep, k * 3):
                hits.append(Hit("card", self.cards[i].id, s, card=self.cards[i]))
        if "chunk" in kinds:
            keep = [i for i, c in enumerate(self.chunks) if discipline is None or discipline in c.disciplines]
            for i, s in _fuse(self._chunk_bm25.scores(q), self.chunk_emb, qv, keep, k * 3):
                hits.append(Hit("chunk", self.chunks[i].id, s, chunk=self.chunks[i]))
        hits.sort(key=lambda h: -h.score)
        return hits[:k]

    def for_context(self, phase: str, signals: set[str], k: int = 4, query: str = "",
                    exclude: set[str] | None = None) -> list[PracticeCard]:
        """Cards whose conditions hold and whose phase matches, ranked by dataset specificity, severity, fit of the
        card's discipline to the phase and relevance to the goal; at most 2 per discipline."""
        exclude = exclude or set()
        bm = self._card_bm25.scores(tokenize(query)) if query else {}
        top_bm = max(bm.values(), default=1.0) or 1.0
        scored = []
        for i, c in enumerate(self.cards):
            if c.id in exclude or (c.phases and phase not in c.phases):
                continue
            if not conditions_hold(c.conditions, signals):
                continue
            supervised = bool(signals & {"binary", "multiclass", "regression"})
            if supervised and c.discipline == "unsupervised" and "clustering" not in signals:
                continue  # clustering practice is noise for a supervised run
            n_task = len(TASK_CONDITIONS.intersection(c.conditions))
            # dataset signals (imbalance, groups, missingness, ...) are what make a card specific; task types are
            # almost always true and carry little information
            score = 1.5 * (len(c.conditions) - n_task) + 0.2 * min(n_task, 1)
            score += _SEVERITY_W.get(c.severity, 0.5) + 0.8 * bm.get(i, 0.0) / top_bm
            d = self.disciplines.get(c.discipline)
            if d is not None and phase in d.phases:
                score += 0.6
            if c.origin in ("synthesized", "user"):
                score += 0.6  # curated practice beats API-level details extracted from reference docs
            scored.append((score, c.id, c))
        scored.sort(key=lambda x: (-x[0], x[1]))
        out: list[PracticeCard] = []
        per: Counter[str] = Counter()
        for _, _, c in scored:
            if per[c.discipline] >= 2:
                continue
            out.append(c)
            per[c.discipline] += 1
            if len(out) >= k:
                break
        return out

    # ------------------------------------------------------------------ graph
    def neighbors(self, concept_id: str, limit: int = 12) -> list[dict[str, str]]:
        out = []
        for rel, other in self._adj.get(concept_id, [])[: limit * 3]:
            c = self.concepts.get(other)
            if c is not None:
                out.append({"rel": rel, "id": other, "name": c.name, "kind": c.kind})
            if len(out) >= limit:
                break
        return out

    def subgraph(self, seeds: list[str], depth: int = 1, max_nodes: int = 60) -> dict[str, Any]:
        """Node-link subgraph around concept ids (for the UI and exports)."""
        seen: dict[str, int] = {}
        frontier = [s for s in seeds if s in self.concepts]
        for s in frontier:
            seen[s] = 0
        for d in range(depth):
            nxt = []
            for n in frontier:
                for _, other in self._adj.get(n, []):
                    if other not in seen and other in self.concepts and len(seen) < max_nodes:
                        seen[other] = d + 1
                        nxt.append(other)
            frontier = nxt
        nodes = [{"id": n, "name": self.concepts[n].name, "kind": self.concepts[n].kind,
                  "description": self.concepts[n].description, "depth": dep,
                  "disciplines": self.concepts[n].disciplines} for n, dep in seen.items()]
        links = [{"source": r.src, "target": r.dst, "rel": r.rel} for r in self.relations
                 if r.src in seen and r.dst in seen]
        return {"nodes": nodes, "links": _dedup_links(links)}

    def concepts_for(self, text: str, limit: int = 5) -> list[str]:
        """Concept ids whose name or alias occurs in the text (longest names first)."""
        low = f" {text.lower()} "
        found = []
        for c in sorted(self.concepts.values(), key=lambda c: -len(c.name)):
            names = [c.name, *c.aliases]
            if any(len(n) > 3 and f" {n.lower()} " in low for n in names):
                found.append(c.id)
                if len(found) >= limit:
                    break
        return found


def _fuse(bm: dict[int, float], emb: np.ndarray | None, qv: np.ndarray | None, keep: list[int],
          depth: int) -> list[tuple[int, float]]:
    keep_set = set(keep)
    bm_rank = sorted((i for i in bm if i in keep_set), key=lambda i: -bm[i])[:depth]
    fused: dict[int, float] = defaultdict(float)
    for r, i in enumerate(bm_rank):
        fused[i] += 1.0 / (60 + r)
    if emb is not None and qv is not None and keep:
        idx = np.array(keep)
        sims = emb[idx] @ qv
        order = idx[np.argsort(-sims)[:depth]]
        for r, i in enumerate(order.tolist()):
            fused[i] += 1.0 / (60 + r)
    return sorted(fused.items(), key=lambda x: -x[1])[:depth]


def _dedup_links(links: list[dict[str, str]]) -> list[dict[str, str]]:
    seen, out = set(), []
    for lk in links:
        key = (lk["source"], lk["target"], lk["rel"])
        if key not in seen:
            seen.add(key)
            out.append(lk)
    return out


def _jsonl(path: Path, model: Any) -> list[Any]:
    if not path.exists():
        return []
    return [model.model_validate_json(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


# ------------------------------------------------------------------ process-wide cache
_LOCK = threading.Lock()
_CACHE: dict[tuple[str, ...], tuple[tuple[float, ...], KnowledgeBase]] = {}


def knowledge_dirs(workspace_root: Path | None = None) -> list[Path]:
    dirs = [BUILTIN_DIR]
    if workspace_root is not None:
        dirs.append(workspace_root / "knowledge")
    return dirs


def get_kb(workspace_root: Path | None = None) -> KnowledgeBase:
    """Cached per set of dirs; reloads when a manifest changes (e.g. after `aeris knowledge add`)."""
    dirs = knowledge_dirs(workspace_root)
    key = tuple(str(d) for d in dirs)
    stamp = tuple((d / "manifest.json").stat().st_mtime if (d / "manifest.json").exists() else 0.0 for d in dirs)
    with _LOCK:
        hit = _CACHE.get(key)
        if hit and hit[0] == stamp:
            return hit[1]
        kb = KnowledgeBase.load(dirs)
        _CACHE[key] = (stamp, kb)
        return kb
