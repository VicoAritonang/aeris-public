"""Run notebook (docs/21): the run as an ordered, sectioned document of cells rebuilt from the journal.

The journal is the source of truth, so the notebook a person reads, the report and the audit trail never disagree.
One section per phase the run worked in (CRISP-DM stage alongside); cells inside it, in journal order:

- tool      a typed tool call with its rationale, input, result summary and (lazily) full output
- note      a markdown note (by the agent or a person)
- message   a person's instruction or question to the agent, or the agent's answer
- review    a critic review of a phase transition
- decision  an agent/system decision (fallbacks, gates, budget stops)
- approval  a person's decision on a proposed step or a review gate
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from aeris.core.journal import Journal, JournalEntry
from aeris.core.phases import PHASE_GOALS
from aeris.core.state import RunState
from aeris.core.types import Phase
from aeris.standards import CRISP_DM

TITLES = {
    "UNDERSTAND": "Understand the problem", "EDA": "Explore the data", "PREPARE": "Prepare the data",
    "BASELINE": "Baselines", "SEARCH": "Model search", "REFINE": "Refine", "FINALIZE": "Finalize and evaluate",
    "REPORT": "Report",
}


def _cell(e: JournalEntry, kind: str, **kw: Any) -> dict:
    return {"id": f"j{e.seq}", "seq": e.seq, "ts": e.ts.isoformat(), "phase": e.phase, "type": kind,
            "actor": e.actor, **kw}


def build(project, st: RunState, entries: list[JournalEntry] | None = None) -> dict:
    entries = entries if entries is not None else Journal(project.run_dir(st.run_id), st.run_id,
                                                          project.db_path).entries()
    results = {e.call_id: e for e in entries if e.kind == "tool_result" and e.call_id}
    out_dir = project.run_dir(st.run_id) / "outputs"
    sections: list[dict] = []
    by_phase: dict[str, dict] = {}

    def section(phase: str) -> dict:
        # a phase re-entered later (e.g. SEARCH -> PREPARE -> SEARCH) gets a new section, as in a lab notebook
        cur = sections[-1] if sections else None
        if cur and cur["phase"] == phase:
            return cur
        sec: dict[str, Any] = {"id": f"s{len(sections)}_{phase}", "phase": phase, "title": TITLES.get(phase, phase.title()),
               "crisp_dm": CRISP_DM.get(phase), "goal": PHASE_GOALS.get(Phase(phase)) if phase in Phase.__members__
               else None, "cells": [], "summary": None}
        sections.append(sec)
        by_phase[phase] = sec
        return sec

    for e in entries:
        if e.kind == "tool_result":
            continue
        if e.kind == "phase_change":  # forced transitions ("SEARCH -> FINALIZE: budget"): close the section left
            prev = (e.text or "").split(" -> ", 1)[0].strip()
            if prev in by_phase:
                by_phase[prev]["summary"] = (e.text or "").split(": ", 1)[-1]
            continue
        sec = section(e.phase)
        if e.kind == "tool_call" and e.tool == "advance_phase":
            r = results.get(e.call_id or "")
            if r is not None and r.ok:
                sec["summary"] = str((e.input or {}).get("summary") or "")
                sec["exit_to"] = str((e.input or {}).get("to") or "")
                continue
        if e.kind == "tool_call":
            r = results.get(e.call_id or "")
            has_full = bool(e.call_id) and (out_dir / f"{e.call_id}.json").exists()
            sec["cells"].append(_cell(
                e, "tool", call_id=e.call_id, tool=e.tool, rationale=e.rationale, input=e.input,
                status="running" if r is None else ("ok" if r.ok else "error"),
                summary=r.output_summary if r else None, error=r.error if r else None,
                output=r.output if r else None, has_full_output=has_full,
                duration_s=(r.ts - e.ts).total_seconds() if r else None))
        elif e.kind == "note":
            sec["cells"].append(_cell(e, "note", text=e.text))
        elif e.kind == "message":
            sec["cells"].append(_cell(e, "message", text=e.text))
        elif e.kind == "review":
            sec["cells"].append(_cell(e, "review", text=e.text))
        elif e.kind in ("decision", "error"):
            sec["cells"].append(_cell(e, "decision", text=e.text, error=e.kind == "error"))
        elif e.kind == "approval":
            sec["cells"].append(_cell(e, "approval", tool=e.tool, text=e.text))
    for s in sections:
        s["n_tools"] = sum(1 for c in s["cells"] if c["type"] == "tool")
        s["n_errors"] = sum(1 for c in s["cells"] if c["type"] == "tool" and c["status"] == "error")
    return {"run_id": st.run_id, "phase": str(st.phase), "status": st.status, "mode": st.mode, "goal": st.goal,
            "sections": sections, "last_seq": entries[-1].seq if entries else 0}


def full_output(project, run_id: str, call_id: str) -> dict | None:
    p = project.run_dir(run_id) / "outputs" / f"{call_id}.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


# ---------------------------------------------------------------------------------------------------- ipynb export
def to_ipynb(project, st: RunState, nb: dict) -> dict:
    """Jupyter notebook that documents the run and replays every successful tool call through the engine."""

    def md(text: str) -> dict:
        return {"cell_type": "markdown", "metadata": {}, "source": text}

    def code(src: str) -> dict:
        return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src}

    cells = [md(f"# AERIS run `{st.run_id}`\n\n**Goal:** {st.goal}\n\nMode: {st.mode} · final phase: {st.phase}\n\n"
                "Each code cell replays one typed tool call of the run through the AERIS engine (same seed, "
                "same inputs). Run them in order in an environment with `aeris-ml` installed and this "
                "workspace available."),
             code("from aeris.services.context import AppContext\nfrom aeris.tools.executor import Executor\n\n"
                  f"app = AppContext()\nproject = app.project({project.id!r})\nstate = project.manual_run()\n"
                  "ex = Executor(app, project, state)\n\n\ndef call(tool: str, inp: dict) -> dict | None:\n"
                  "    r = ex.execute(tool, inp, 'user')\n    print(r.summary)\n    return r.output\n")]
    skip = {"advance_phase", "finish", "ask_user", "present", "analyze_plots", "consult_knowledge"}
    for sec in nb["sections"]:
        head = f"## {sec['title']}"
        if sec.get("crisp_dm"):
            head += f"\n*CRISP-DM: {sec['crisp_dm']}*"
        if sec.get("goal"):
            head += f"\n\n{sec['goal']}"
        cells.append(md(head))
        for c in sec["cells"]:
            if c["type"] == "tool":
                why = f"**{c['tool']}** ({c['actor']}): {c.get('rationale') or ''}\n\n> {c.get('summary') or c.get('status')}"
                cells.append(md(why))
                if c["status"] == "ok" and c["tool"] not in skip:
                    cells.append(code(f"call({c['tool']!r}, {json.dumps(c.get('input') or {}, indent=1, default=str)})"))
            elif c.get("text"):
                who = {"user": "Reviewer", "critic": "Critic"}.get(c["actor"], "AERIS")
                cells.append(md(f"*{who} · {c['type']}:* {c['text']}"))
        if sec.get("summary"):
            cells.append(md(f"**Phase summary:** {sec['summary']}"))
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}, "aeris": {"run_id": st.run_id}}}


def save_ipynb(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
