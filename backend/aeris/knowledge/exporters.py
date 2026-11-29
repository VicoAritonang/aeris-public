"""Export the knowledge graph for other tools and AI systems: node-link JSON, GraphML, JSONL corpus, Markdown."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from aeris.knowledge.store import KnowledgeBase


def graph_dict(kb: KnowledgeBase, with_cards: bool = True) -> dict[str, Any]:
    nodes: list[dict[str, Any]] = []
    links: list[dict[str, Any]] = []
    for d in kb.disciplines.values():
        nodes.append({"id": f"discipline:{d.id}", "type": "discipline", "label": d.name, "description": d.description,
                      "overview": d.overview, "phases": d.phases})
    for c in kb.concepts.values():
        nodes.append({"id": f"concept:{c.id}", "type": "concept", "label": c.name, "kind": c.kind,
                      "description": c.description, "aliases": c.aliases})
        for d in c.disciplines[:3]:
            if d in kb.disciplines:
                links.append({"source": f"concept:{c.id}", "target": f"discipline:{d}", "rel": "in_discipline"})
    for r in kb.relations:
        links.append({"source": f"concept:{r.src}", "target": f"concept:{r.dst}", "rel": r.rel})
    if with_cards:
        for card in kb.cards:
            nodes.append({"id": f"card:{card.id}", "type": "practice", "label": card.title, "guidance": card.guidance,
                          "rationale": card.rationale, "severity": card.severity, "phases": card.phases,
                          "conditions": card.conditions, "origin": card.origin,
                          "sources": sorted({kb.chunk(x).url for x in card.chunk_ids if kb.chunk(x)})})  # type: ignore[union-attr]
            links.append({"source": f"card:{card.id}", "target": f"discipline:{card.discipline}", "rel": "in_discipline"})
            for c in card.concepts:
                if c in kb.concepts:
                    links.append({"source": f"card:{card.id}", "target": f"concept:{c}", "rel": "about"})
    return {"directed": True, "multigraph": True, "version": kb.version, "nodes": nodes, "links": links}


def write_json(kb: KnowledgeBase, path: Path) -> Path:
    path.write_text(json.dumps(graph_dict(kb), ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def write_graphml(kb: KnowledgeBase, path: Path) -> Path:
    g = graph_dict(kb)
    keys = ["type", "label", "kind", "description", "guidance", "severity", "origin"]
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<graphml xmlns="http://graphml.graphdrawing.org/xmlns">']
    lines += [f'  <key id="{k}" for="node" attr.name="{k}" attr.type="string"/>' for k in keys]
    lines.append('  <key id="rel" for="edge" attr.name="rel" attr.type="string"/>')
    lines.append('  <graph id="aeris-knowledge" edgedefault="directed">')
    for n in g["nodes"]:
        data = "".join(f'<data key="{k}">{escape(str(n[k]))}</data>' for k in keys if n.get(k))
        lines.append(f'    <node id="{escape(n["id"])}">{data}</node>')
    for i, e in enumerate(g["links"]):
        lines.append(f'    <edge id="e{i}" source="{escape(e["source"])}" target="{escape(e["target"])}">'
                     f'<data key="rel">{e["rel"]}</data></edge>')
    lines += ["  </graph>", "</graphml>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_corpus(kb: KnowledgeBase, path: Path) -> Path:
    """One JSON document per line (cards then chunks): ready for any RAG/vector store or fine-tuning pipeline."""
    with path.open("w", encoding="utf-8") as f:
        for c in kb.cards:
            f.write(json.dumps({"id": c.id, "type": "practice", "discipline": c.discipline, "title": c.title,
                                "text": f"{c.title}\n{c.guidance}\nWhy: {c.rationale}", "phases": c.phases,
                                "conditions": c.conditions, "severity": c.severity, "origin": c.origin},
                               ensure_ascii=False) + "\n")
        for ch in kb.chunks:
            f.write(json.dumps({"id": ch.id, "type": "passage", "title": ch.heading, "text": ch.text, "url": ch.url,
                                "license": ch.license, "disciplines": ch.disciplines}, ensure_ascii=False) + "\n")
    return path


def write_markdown(kb: KnowledgeBase, path: Path) -> Path:
    """Human-readable playbook: one section per discipline with its overview and practice cards."""
    lines = [f"# Aeris data-science playbook (knowledge base {kb.version})", "",
             "Generated from openly licensed sources; see `sources.json` for URLs and licenses. Cards marked "
             "*synthesized* were written by the synthesis model from the discipline evidence.", ""]
    for d in kb.disciplines.values():
        cards = [c for c in kb.cards if c.discipline == d.id]
        lines += [f"## {d.name}", "", d.overview or d.description, ""]
        for c in sorted(cards, key=lambda c: ({"warning": 0, "advice": 1, "info": 2}[c.severity], c.title)):
            cond = f" _(when: {', '.join(c.conditions)})_" if c.conditions else ""
            tag = " *synthesized*" if c.origin == "synthesized" else ""
            lines.append(f"- **{c.title}** [{c.severity}]{tag}{cond}: {c.guidance}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


EXPORTERS = {"json": ("knowledge_graph.json", write_json), "graphml": ("knowledge_graph.graphml", write_graphml),
             "jsonl": ("knowledge_corpus.jsonl", write_corpus), "markdown": ("PLAYBOOK.md", write_markdown)}
