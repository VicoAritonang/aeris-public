"""Notebook workspace, review gates, quality checklist and the model allowlist (docs/21, docs/14 §2d)."""

import threading
import time

import pytest

from aeris.core.types import ErrorCode, Phase
from aeris.services import runs as R


def test_model_allowlist_filters_routes_embeddings_and_auto_preset(monkeypatch):
    from aeris.llm.adapter import LLMClient, LLMUnavailable
    from aeris.llm.providers import resolve_preset

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setenv("AERIS_MODEL_ALLOWLIST", "openai:gpt-4o-mini, openrouter:typesafe/jev*")
    assert LLMClient(preset="openai").chain("planner") == []  # gpt-5.x and groq are outside the list
    mini = LLMClient(preset="mini")
    for role in ("planner", "critic", "vision", "summarizer"):
        assert mini.chain(role) == ["openai:gpt-4o-mini", "openrouter:typesafe/jev-router"]
    # a project role override cannot route around the list
    override = LLMClient(preset="mini", routes={"planner": {"model": "openai:gpt-5.5", "fallbacks": ["openai:gpt-4o-mini"]}})
    assert override.chain("planner") == ["openai:gpt-4o-mini"]
    assert resolve_preset("auto") == "mini"
    with pytest.raises(LLMUnavailable):
        mini.embed(["x"])
    monkeypatch.delenv("AERIS_MODEL_ALLOWLIST")
    assert resolve_preset("auto") == "openai"


def _auto_approve(app, rid: str, stop: threading.Event, decisions: list[str]) -> None:
    while not stop.is_set():
        for a in R.pending_approvals(app, rid):
            decisions.append(a.rationale or a.tool)
            R.decide_approval(app, a.id, "approve", None, "looks right")
        time.sleep(0.1)


def test_assisted_run_stops_at_review_gates_and_builds_notebook(app, project):
    from aeris import notebook as nb
    from aeris import standards

    r = R.create_run(app, project, None, "predict the species", mode="assisted", builtin="iris", start=False)
    stop, decisions = threading.Event(), []
    t = threading.Thread(target=_auto_approve, args=(app, r.st.run_id, stop, decisions), daemon=True)
    t.start()
    try:
        st = r.run()
    finally:
        stop.set()
        t.join(5)
    assert st.phase == Phase.DONE, st.error
    assert st.gates_passed == ["framing", "data", "selection"]
    assert [d.split("]")[0] for d in decisions] == ["[gate:framing", "[gate:data", "[gate:selection"]

    book = nb.build(project, st)
    phases = [s["phase"] for s in book["sections"]]
    assert phases[:4] == ["UNDERSTAND", "EDA", "PREPARE", "BASELINE"] and "FINALIZE" in phases
    assert all(s["summary"] for s in book["sections"][:3]), "each completed phase carries its exit summary"
    cells = [c for s in book["sections"] for c in s["cells"]]
    tools = [c for c in cells if c["type"] == "tool"]
    assert tools and all(c["status"] in ("ok", "error") for c in tools)
    assert not any(c["tool"] == "advance_phase" for c in tools)  # transitions close sections instead
    assert sum(1 for c in cells if c["type"] == "approval") == 3
    prof = next(c for c in tools if c["tool"] == "profile_dataset")
    assert prof["has_full_output"] and nb.full_output(project, st.run_id, prof["call_id"])["profile"]

    checks = {c.id: c for c in standards.for_run(project, st)}
    for cid in ("problem.framed", "oversight.framing", "oversight.data", "oversight.selection", "data.profiled",
                "prep.holdout", "model.beats_baseline", "eval.holdout", "doc.report"):
        assert checks[cid].status == "pass", (cid, checks[cid])
    assert checks["data.leakage"].status == "warn"  # iris: petal features dominate -> "suspicious"
    assert "Quality checklist" in (project.run_dir(st.run_id) / "report.md").read_text(encoding="utf-8")

    ipynb = nb.to_ipynb(project, st, book)
    assert ipynb["nbformat"] == 4
    assert any(c["cell_type"] == "code" and "train_candidate" in c["source"] for c in ipynb["cells"])

    # a person works in the finished run: a note and a tool cell land in the notebook
    R.add_note(app, st.run_id, "Checked the class balance by hand.")
    res = R.run_cell(app, st.run_id, "write_note", {"text": "reviewer insight"}, "added by a person")
    assert res.ok
    book2 = nb.build(project, project.load_state(st.run_id))
    last = [c for s in book2["sections"] for c in s["cells"]][-3:]
    assert any(c["type"] == "note" and c["actor"] == "user" for c in last)
    assert any(c["type"] == "tool" and c["tool"] == "write_note" and c["actor"] == "user" for c in last)


def test_auto_mode_has_no_gates_and_marks_oversight_manual(app, project):
    from aeris import standards

    r = R.create_run(app, project, None, "predict the species", builtin="iris", start=False)
    st = r.st
    assert not r._gated("framing")
    checks = {c.id: c for c in standards.for_run(project, st)}
    assert checks["oversight.framing"].status == "manual"
    assert checks["eval.holdout"].status == "pending"


def test_present_is_capped_per_phase_for_the_agent(executor):
    executor.execute("load_dataset", {"source": "builtin", "path_or_name": "iris"})
    inp = {"panel": "data", "narration": "look at the columns"}
    for _ in range(3):
        assert executor.execute("present", inp, "planner").ok
    r = executor.execute("present", inp, "planner")
    assert r.error.code == ErrorCode.GUARDRAIL_VIOLATION
    assert executor.execute("present", inp, "user").ok  # people are never capped


def test_run_cell_refuses_while_the_agent_is_working(app, project):
    r = R.create_run(app, project, None, "predict the species", builtin="iris", start=False)
    app.agent_tasks[r.st.run_id] = r
    r.thread = threading.Thread(target=lambda: time.sleep(2), daemon=True)
    r.thread.start()
    r.st.status = "running"
    from aeris.core.types import AerisError

    with pytest.raises(AerisError) as ei:
        R.run_cell(app, r.st.run_id, "write_note", {"text": "x"}, None)
    assert ei.value.code == ErrorCode.PHASE_NOT_ALLOWED
    r.st.status = "paused"
    assert R.run_cell(app, r.st.run_id, "write_note", {"text": "x"}, None).ok


def test_out_of_credit_model_is_skipped_not_retried(monkeypatch):
    from aeris.llm.adapter import LLMClient, is_quota_error

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    err = Exception("Error code: 429 - {'error': {'type': 'insufficient_quota', 'code': 'credit_balance_exhausted'}}")
    assert is_quota_error(err) and not is_quota_error(Exception("Error code: 429 - rate limit reached"))
    cli = LLMClient(preset="mini")
    cli.dead["openai:gpt-4o-mini"] = "no credits"
    assert cli.chain("planner") == ["openrouter:typesafe/jev-router"]


def test_rejected_gate_becomes_a_directive_and_is_asked_again(app, project):
    r = R.create_run(app, project, None, "predict the species", mode="assisted", builtin="iris", start=False)
    project.config.agent.gates = ["framing"]
    stop, seen = threading.Event(), []

    def reviewer():
        while not stop.is_set():
            for a in R.pending_approvals(app, r.st.run_id):
                first = not seen
                seen.append(a.id)
                R.decide_approval(app, a.id, "reject" if first else "approve", None,
                                  "use macro F1, classes matter equally" if first else None)
            time.sleep(0.1)

    t = threading.Thread(target=reviewer, daemon=True)
    t.start()
    try:
        st = r.run()
    finally:
        stop.set()
        t.join(5)
    assert st.phase == Phase.DONE, st.error
    assert len(seen) == 2 and st.gates_passed == ["framing"]
    assert any("did not sign off" in d and "macro F1" in d for d in st.user_directives)
