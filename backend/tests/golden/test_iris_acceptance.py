"""Iris acceptance criteria (docs/16 §2) driven offline (heuristic planner) and through the mock-LLM path."""

import json

import httpx
import pytest

from aeris.core.types import Phase
from aeris.services.runs import create_run


def _run(app, project, goal, task=None, llm=None):
    r = create_run(app, project, None, goal, builtin="iris", task=task, start=False, llm=llm)
    return r, r.run()


def test_classification_auto(app, project):
    r, st = _run(app, project, "predict the species")
    assert st.phase == Phase.DONE, st.error
    assert st.task.task_type == "multiclass" and st.task.target == "species"
    sp = project.split_row(st.split_id).spec_json
    assert sp["shuffle"] is True and sp["holdout_strategy"] == "stratified"
    assert any(f.id == "ordering" for f in st.findings)
    fams = {n.family for n in st.ok_nodes()}
    assert "dummy" in fams and len(fams - {"dummy"}) >= 3
    best_cv = max(n.cv_mean for n in st.ok_nodes() if n.family not in ("dummy",))
    assert best_cv >= 0.94
    assert st.holdout_report["scores"]["f1_macro"] >= 0.90
    mv = project.model_version(st.final_model_version_id)
    assert project.trial(mv.trial_id).family in ("logistic_regression", "svm_rbf", "knn", "random_forest", "lda",
                                                 "naive_bayes", "qda", "linear_svm")
    assert "onnx" in mv.paths_json
    html = (project.run_dir(st.run_id) / "report.html").read_text(encoding="utf-8")
    for sec in ("Executive summary", "Data overview", "Decisions log", "Leaderboard", "Holdout results", "Reproducibility"):
        assert sec in html
    # deploy and predict
    out = r.executor.execute("deploy_model", {"target": "local_process"})
    assert out.ok, out.error
    try:
        resp = httpx.post(out.output["url"] + "/predict", json={"instances": [
            {"sepal_length_cm": 5.1, "sepal_width_cm": 3.5, "petal_length_cm": 1.4, "petal_width_cm": 0.2}]}, timeout=30)
        assert resp.json()["predictions"] == ["setosa"]
    finally:
        from aeris.db import models as dbm
        from aeris.db.session import session_scope
        from aeris.deploy.service import stop_pid

        with session_scope(app.db_path) as s:
            stop_pid(s.get(dbm.Deployment, out.output["deployment_id"]).pid)


@pytest.mark.slow
def test_regression_variant(app, project):
    _r, st = _run(app, project, "predict petal width from the other measurements")
    assert st.phase == Phase.DONE
    assert st.task.task_type == "regression" and st.task.target == "petal_width_cm"
    assert project.split_row(st.split_id).spec_json["shuffle"] is True
    r2 = [n.cv_scores if hasattr(n, "cv_scores") else None for n in []]
    best = max(project.trial(n.trial_id).cv_json["r2"]["mean"] for n in st.ok_nodes() if n.family != "dummy")
    assert best >= 0.90
    assert st.holdout_report["scores"]["r2"] >= 0.88
    _ = r2


@pytest.mark.slow
def test_clustering_variant(app, project):
    _r, st = _run(app, project, "find natural groups",
                  task={"task_type": "clustering", "evaluation_only_label": "species", "n_clusters": 3})
    assert st.phase == Phase.DONE
    rec = st.clustering_result["recommended"]
    assert rec["k"] == 3 and rec["external"]["ari"] >= 0.60
    assert "may disagree" in st.clustering_result["reason"]


def test_mock_llm_path(app, project):
    """Full run through the LLM planner code path (tool defs, parsing, critic, summarizer) with a mock provider that
    replays the heuristic policy as tool calls, plus one malformed call and one bad column to exercise repair."""
    from aeris.agent.critic import CriticReview
    from aeris.agent.heuristic import HeuristicPlanner
    from aeris.llm.adapter import LLMClient
    from aeris.llm.mock import json_response, text_response, tool_call_response

    holder = {}
    injected = {"bad": 0}

    def mock(role, messages, tools, response_model):
        st = holder["runner"].st
        if role == "planner" and tools:
            if st.phase == Phase.EDA and injected["bad"] == 0:
                injected["bad"] += 1
                return tool_call_response([("render_plots", {"columns": ["petal_lenght"]})])
            calls = HeuristicPlanner(holder["runner"].project, st).decide()
            return tool_call_response([(c.tool, c.input) for c in calls])
        if response_model is CriticReview:
            return json_response({"verdict": "approve", "issues": [], "summary": "ok"})
        if response_model is not None:
            from aeris.llm.mock import _minimal

            return json_response(_minimal(response_model))
        return text_response("The final model reached the reported holdout score.")

    llm = LLMClient(mock=mock)
    r = create_run(app, project, None, "predict the species", builtin="iris", start=False, llm=llm)
    holder["runner"] = r
    st = r.run()
    assert st.phase == Phase.DONE, st.error
    errs = [e for e in r.executor.journal.entries() if e.kind == "tool_result" and not e.ok]
    assert any(e.error["code"] == "UNKNOWN_COLUMN" for e in errs)
    assert any(e.kind == "review" for e in r.executor.journal.entries())
    assert st.holdout_report["scores"]["f1_macro"] >= 0.90


def test_budget_exhaustion_finalizes(app, project):
    r = create_run(app, project, None, "predict the species", builtin="iris", budgets={"max_trials": 4}, start=False)
    st = r.run()
    assert st.phase == Phase.DONE and st.final_model_version_id
    assert any("budget" in json.dumps(h) for h in st.phase_history)
