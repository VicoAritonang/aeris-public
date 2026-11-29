"""Knowledge base (ADR-0010): parsing, chunking, build pipeline (mock LLM), retrieval, context, tool, API."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from aeris.knowledge.schema import Chunk, Concept, Discipline, Manifest, PracticeCard, Relation, Source
from aeris.knowledge.store import KnowledgeBase, tokenize
from aeris.knowledge.text import chunk_sections, html_sections, md_sections, rst_sections, wiki_sections

RST = """
Data leakage
============

Leakage happens when information from outside the training set is used, see
:ref:`cross-validation <cross_validation>` and :class:`~sklearn.pipeline.Pipeline`.

.. code-block:: python

    scaler.fit(X)  # wrong

Fit preprocessing **inside** each fold.

Subsection
----------

Use ``Pipeline`` objects::

    make_pipeline(StandardScaler(), LogisticRegression())

.. note:: Always keep the test set untouched.
"""


def test_rst_sections_strip_markup_and_code():
    secs = rst_sections(RST)
    heads = [h for h, _ in secs]
    assert heads[0] == "Data leakage" and heads[1] == "Data leakage > Subsection"
    body = " ".join(t for _, t in secs)
    assert "cross-validation" in body and "sklearn.pipeline.Pipeline" in body and "<cross_validation>" not in body
    assert "scaler.fit" not in body and "make_pipeline" not in body
    assert "inside" in body and "**" not in body and "test set untouched" in body


def test_md_html_wiki_sections():
    md = "# Title {#anchor}\n\nSome *text* with [a link](http://x).\n\n```py\ncode()\n```\n\n## Sub\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"
    secs = md_sections(md)
    assert secs[0][0] == "Title" and "a link" in secs[0][1] and "code()" not in secs[0][1]
    assert secs[1][0] == "Title > Sub" and "1 ; 2" in secs[1][1]
    html = ("<html><nav>menu</nav><h1>Imbalanced data   Stay organized with collections Save</h1><article>"
            "<h2>Downsampling</h2><p>Downsample the majority class.</p><script>x()</script>"
            "<h2>Upweighting</h2><ul><li>Upweight it by the same factor.</li></ul></article></html>")
    hs = html_sections(html)
    assert hs[0] == ("Imbalanced data > Downsampling", "Downsample the majority class.")
    assert "Upweight" in hs[1][1] and all("menu" not in t and "x()" not in t for _, t in hs)
    wiki = "Lead paragraph about bias.\n\n== History ==\nOld story.\n\n== See also ==\nOther page\n"
    ws = wiki_sections(wiki, "Bias")
    assert [h for h, _ in ws] == ["Bias", "Bias > History"]


def test_chunking_packs_paragraphs_and_drops_formulas():
    src = Source(id="s", url="u", format="md", license="MIT", disciplines=["metrics"])
    para = " ".join(["word"] * 120)
    secs = [("A", "\n\n".join([para] * 7)), ("B", "{\\displaystyle x} {\\displaystyle y} " + "= + - " * 50)]
    ch = chunk_sections(src, secs, target_words=300)
    assert len(ch) >= 2 and all(c.heading == "A" for c in ch)
    assert all(len(c.text.split()) <= 300 * 1.6 for c in ch)
    assert ch[0].id == "s#000" and ch[0].license == "MIT" and ch[0].disciplines == ["metrics"]
    wsrc = Source(id="w", url="u", format="wikipedia", license="CC-BY-SA-4.0")
    many = [(f"T > {i}", " ".join(["alpha"] * 60)) for i in range(30)]
    assert len(chunk_sections(wsrc, many, target_words=60)) == 10  # Wikipedia capped to lead + early sections


# ---------------------------------------------------------------- fixture knowledge base
def _write_kb(d: Path, cards: list[PracticeCard], chunks: list[Chunk], emb: bool = False, version: str = "t1") -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / "disciplines.jsonl").write_text("".join(Discipline(id=x, name=x, description=x).model_dump_json() + "\n"
                                                 for x in ("leakage", "imbalanced_learning", "metrics")), encoding="utf-8")
    concepts = [Concept(id="data-leakage", name="data leakage", kind="pitfall"),
                Concept(id="pipeline", name="pipeline", kind="technique"),
                Concept(id="class-weights", name="class weights", kind="technique")]
    (d / "concepts.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in concepts), encoding="utf-8")
    rels = [Relation(src="pipeline", rel="mitigates", dst="data-leakage")]
    (d / "relations.jsonl").write_text("".join(r.model_dump_json() + "\n" for r in rels), encoding="utf-8")
    (d / "cards.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in cards), encoding="utf-8")
    (d / "chunks.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in chunks), encoding="utf-8")
    (d / "sources.json").write_text(json.dumps([{"id": "src", "url": "https://x", "license": "MIT"}]), encoding="utf-8")
    if emb:
        rng = np.random.default_rng(0)
        for name, n in (("cards", len(cards)), ("chunks", len(chunks))):
            m = rng.normal(size=(n, 8)).astype(np.float32)
            np.save(d / f"{name}.f16.npy", (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float16))
    (d / "manifest.json").write_text(Manifest(version=version, built_at="2026-10-30", embedding_model="fake:emb" if emb else None,
                                              embedding_dims=8 if emb else None).model_dump_json(), encoding="utf-8")
    return d


CARDS = [
    PracticeCard(id="kc_leak", title="Fit preprocessing inside CV folds", guidance="Wrap scaling and imputation in a pipeline.",
                 rationale="Fitting on all rows leaks validation statistics.", discipline="leakage",
                 phases=["PREPARE", "BASELINE"], severity="warning", concepts=["pipeline", "data-leakage"], chunk_ids=["src#000"]),
    PracticeCard(id="kc_imb", title="Use class weights for imbalanced targets", guidance="Prefer class weights over oversampling.",
                 rationale="Keeps the data distribution.", discipline="imbalanced_learning", phases=["BASELINE", "SEARCH"],
                 conditions=["imbalanced"], severity="advice", concepts=["class-weights"]),
    PracticeCard(id="kc_pr", title="Report PR-AUC under severe imbalance", guidance="Use average precision.",
                 rationale="ROC AUC is optimistic.", discipline="metrics", phases=["BASELINE"],
                 conditions=["imbalanced", "binary"], severity="warning"),
    PracticeCard(id="kc_info", title="Accuracy is fine for balanced classes", guidance="Accuracy is readable.",
                 rationale="", discipline="metrics", phases=["BASELINE"], severity="info"),
]
CHUNKS = [Chunk(id="src#000", source_id="src", heading="Data leakage", text="Never fit the scaler on the test data.",
                url="https://x", license="MIT", disciplines=["leakage"])]


@pytest.fixture()
def kb_dir(tmp_path, monkeypatch):
    d = _write_kb(tmp_path / "builtin", CARDS, CHUNKS)
    monkeypatch.setattr("aeris.knowledge.store.BUILTIN_DIR", d)
    return d


def test_search_and_context_selection(kb_dir):
    kb = KnowledgeBase.load([kb_dir])
    assert kb.stats()["cards"] == 4 and kb.version == "t1"
    hits = kb.search("scaler leakage pipeline", k=3)
    assert hits[0].id in ("kc_leak", "src#000")
    assert kb.search("class weights", kinds=("card",))[0].id == "kc_imb"
    # conditions must all hold; the more specific card ranks first; phase filter applies
    ctx = kb.for_context("BASELINE", {"imbalanced", "binary"}, k=4)
    assert [c.id for c in ctx][:2] == ["kc_pr", "kc_imb"]
    assert "kc_pr" not in [c.id for c in kb.for_context("BASELINE", {"imbalanced"}, k=4)]
    assert [c.id for c in kb.for_context("PREPARE", set(), k=4)] == ["kc_leak"]
    sub = kb.subgraph(["pipeline"], depth=1)
    assert {n["id"] for n in sub["nodes"]} == {"pipeline", "data-leakage"} and sub["links"][0]["rel"] == "mitigates"
    assert kb.concepts_for("we worry about data leakage here") == ["data-leakage"]
    assert tokenize("The Pipeline's k-fold CV!") == ["pipeline", "k-fold", "cv"]


def test_user_dir_merges_and_dense_fusion(tmp_path):
    a = _write_kb(tmp_path / "a", CARDS[:2], CHUNKS, emb=True, version="a1")
    b = _write_kb(tmp_path / "b", [CARDS[2].model_copy(update={"id": "user:kc"})], [], emb=True, version="b1")
    kb = KnowledgeBase.load([a, b])
    assert kb.version == "a1+b1" and kb.card("user:kc") is not None and kb.card_emb.shape == (3, 8)
    target = kb.card_emb[1]
    hits = kb.search("zzz unrelated", kinds=("card",), embed_fn=lambda texts: np.stack([target]))
    assert hits[0].id == "kc_imb"  # dense-only match
    c = _write_kb(tmp_path / "c", [CARDS[3]], [], emb=False, version="c1")
    assert KnowledgeBase.load([a, c]).card_emb is None  # a base without vectors disables dense retrieval


def test_builder_with_mock_llm(tmp_path):
    from aeris.knowledge.build import BuildConfig, Builder
    from aeris.llm.adapter import LLMClient

    raw = tmp_path / "doc.md"
    raw.write_text("# Leakage\n\n" + "Fit the scaler inside each cross-validation fold, never on all rows. " * 12, encoding="utf-8")
    src = Source(id="doc", url=str(raw), format="text", license="MIT", disciplines=["leakage"])
    answer = {"concepts": [{"name": "Data Leakage", "kind": "pitfall", "description": "d"},
                           {"name": "pipeline", "kind": "technique", "description": "p"}],
              "relations": [{"src": "pipeline", "rel": "mitigates", "dst": "data leakage"},
                            {"src": "ghost", "rel": "causes", "dst": "pipeline"}],
              "cards": [{"title": "Scale inside folds", "guidance": "Fit scalers per fold.", "rationale": "No leak.",
                         "discipline": "not_a_discipline", "phases": ["PREPARE", "NOPE"], "conditions": ["imbalanced", "bogus"],
                         "severity": "warning", "concepts": ["data leakage", "pipeline"]}]}

    def mock(role, msgs, tools, model):
        assert role == "extract" and "PASSAGE" in msgs[-1]["content"]
        return {"choices": [{"message": {"content": json.dumps(answer)}}]}

    llm = LLMClient(routes={"extract": {"model": "mock:x", "fallbacks": []}}, mock=mock)
    out = tmp_path / "kb"
    cfg = BuildConfig(out_dir=out, cache_dir=tmp_path / "cache", sources=[src], synthesis_model=None,
                      embedding_model=None, log=lambda m: None)
    man = Builder(cfg, llm=llm).run()
    assert man.counts["cards"] == 1 and man.counts["relations"] == 1
    kb = KnowledgeBase.load([out])
    card = kb.cards[0]
    assert card.discipline == "leakage"  # invalid discipline mapped to the source hint
    assert card.phases == ["PREPARE"] and card.conditions == ["imbalanced"]
    assert card.concepts == ["data-leakage", "pipeline"] and kb.relations[0].src == "pipeline"
    assert kb.chunks[0].license == "MIT"


def test_exporters(kb_dir, tmp_path):
    from aeris.knowledge.exporters import EXPORTERS

    kb = KnowledgeBase.load([kb_dir])
    for fmt, (name, fn) in EXPORTERS.items():
        p = fn(kb, tmp_path / name)
        assert p.stat().st_size > 50, fmt
    g = json.loads((tmp_path / "knowledge_graph.json").read_text(encoding="utf-8"))
    assert any(n["type"] == "practice" for n in g["nodes"]) and any(lk["rel"] == "mitigates" for lk in g["links"])
    ET.parse(tmp_path / "knowledge_graph.graphml")
    lines = (tmp_path / "knowledge_corpus.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(CARDS) + len(CHUNKS)


def test_strictify_keeps_fields_named_like_schema_keywords():
    from pydantic import BaseModel

    from aeris.llm.structured import strictify
    from aeris.tools.registry import get_tool

    class M(BaseModel):
        title: str
        format: str = "x"
        default: int | None = None

    s = strictify(M)
    assert set(s["properties"]) == {"title", "format", "default"} and set(s["required"]) == {"title", "format", "default"}
    assert "format" in strictify(get_tool("load_dataset").Input)["properties"]


def test_consult_knowledge_tool_and_playbook(executor, kb_dir):
    from aeris.agent.context import ContextBuilder

    executor.execute("load_dataset", {"source": "builtin", "path_or_name": "iris"})
    r = executor.execute("consult_knowledge", {"query": "how to avoid leakage when scaling", "k": 2,
                                               "include_passages": True})
    assert r.ok, r.error
    out = r.output
    assert out["cards"][0]["id"] == "kc_leak" and out["cards"][0]["applies_now"] is True
    assert out["cards"][0]["sources"] == ["https://x"] and out["passages"][0]["license"] == "MIT"
    assert out["knowledge_version"] == "t1"
    st = executor.state
    st.phase = "PREPARE"
    msg = ContextBuilder(executor.project, st, executor.journal).planner_user_message()
    assert "PLAYBOOK" in msg and "[kc_leak]" in msg
    executor.project.config.agent.knowledge = False
    assert "PLAYBOOK" not in ContextBuilder(executor.project, st, executor.journal).planner_user_message()


def test_signals_from_profile_and_state(iris_df):
    import polars as pl

    from aeris.core.state import RunState, SearchNode, TaskSpec
    from aeris.data.profile import profile_dataset
    from aeris.knowledge.signals import profile_signals, state_signals

    s = profile_signals(profile_dataset(iris_df, target="species"), "species")
    assert {"small_data", "time_ordered"} <= s and "imbalanced" not in s and "missing_values" not in s
    df = pl.DataFrame({"x": [float(i) if i % 3 else None for i in range(400)],
                       "cat": [f"c{i % 80}" for i in range(400)], "y": [1 if i < 6 else 0 for i in range(400)]})
    s2 = profile_signals(profile_dataset(df, target="y"), "y")
    assert {"missing_values", "heavy_missing", "imbalanced", "high_cardinality", "categorical_features"} <= s2
    st = RunState(run_id="r", project_id="p", task=TaskSpec(target="y", task_type="binary", primary_metric="roc_auc",
                                                             group_column="g"))
    st.search_tree.append(SearchNode(trial_id="t", parent_trial_id=None, operator="draft", family="lightgbm",
                                     pipeline_id=None, pipeline_version=None, status="ok", cv_mean=0.8, cv_std=0.1,
                                     flags=["overfit"]))
    assert {"binary", "grouped", "overfitting"} <= state_signals(st)


def test_knowledge_api(app, kb_dir):
    from fastapi.testclient import TestClient

    from aeris.api.app import create_app

    c = TestClient(create_app())
    s = c.get("/api/knowledge/stats").json()
    assert s["cards"] == 4 and s["version"] == "t1"
    r = c.get("/api/knowledge/search", params={"q": "class weights imbalance", "kind": "card"}).json()
    assert r["hits"][0]["id"] == "kc_imb"
    assert c.get("/api/knowledge/cards/kc_leak").json()["evidence"][0]["id"] == "src#000"
    assert c.get("/api/knowledge/cards/nope").status_code == 404
    assert len(c.get("/api/knowledge/cards", params={"discipline": "metrics"}).json()) == 2
    g = c.get("/api/knowledge/graph", params={"q": "pipeline"}).json()
    assert g["seeds"] == ["pipeline"] and len(g["nodes"]) == 2
    assert any(d["id"] == "leakage" and d["n_cards"] == 1 for d in c.get("/api/knowledge/disciplines").json())
    assert c.get("/api/system").json()["knowledge"]["cards"] == 4
