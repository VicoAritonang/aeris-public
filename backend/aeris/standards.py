"""Quality checklist of a run against published data-science practice (docs/21).

Every check is computed from the run state and journal, never from LLM text. A check cites the practice it
follows; it does not certify compliance with that framework. Statuses:

- pass     the evidence is in the run
- warn     done, but with a caveat a reviewer should read
- fail     done and the result is a problem, or skipped when it should not be
- pending  its stage has not been reached yet
- manual   the engine cannot judge it; a person has to (e.g. fairness on sensitive attributes)
- na       does not apply to this task

References:
- CRISP-DM 1.0 (Chapman et al., 2000): the six stages the notebook sections follow.
- ML Test Score (Breck et al., 2017, "The ML Test Score: A Rubric for ML Production Readiness").
- Model Cards (Mitchell et al., 2019); Datasheets for Datasets (Gebru et al., 2021).
- Leakage in data mining (Kaufman et al., 2012).
- ISO/IEC 25012 data quality characteristics (completeness, consistency).
- Human oversight as in ISO/IEC 42001 and the EU AI Act (Art. 14).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from aeris.core.state import RunState
from aeris.core.types import PHASE_ORDER, Phase, metric_direction

Status = Literal["pass", "warn", "fail", "pending", "manual", "na"]

# notebook section -> CRISP-DM stage
CRISP_DM = {
    "UNDERSTAND": "Business understanding",
    "EDA": "Data understanding",
    "PREPARE": "Data preparation",
    "BASELINE": "Modeling",
    "SEARCH": "Modeling",
    "REFINE": "Modeling",
    "FINALIZE": "Evaluation",
    "REPORT": "Deployment",
}

# human review gates of assisted mode: id -> (title, the phase whose checks the reviewer signs off)
GATES: dict[str, tuple[str, str]] = {
    "framing": ("Problem framing sign-off", "UNDERSTAND"),
    "data": ("Data readiness sign-off", "EDA"),
    "selection": ("Model selection sign-off", "SEARCH"),
}

SENSITIVE = ("sex", "gender", "race", "ethnic", "religion", "age", "nationality", "disab", "marital")


class Check(BaseModel):
    id: str
    stage: str  # run phase the check belongs to
    title: str
    status: Status
    evidence: str
    refs: list[str]


def _reached(st: RunState, phase: str) -> bool:
    """True once the run has worked in `phase` or beyond."""
    if st.phase == Phase.DONE:
        return True
    order = [str(p) for p in PHASE_ORDER]
    cur = str(st.phase)
    if cur not in order:  # FAILED / CANCELLED: use the furthest phase in the history
        seen = [h.get("from") for h in st.phase_history] + [h.get("to") for h in st.phase_history]
        idx = max((order.index(p) for p in seen if p in order), default=0)
    else:
        idx = order.index(cur)
    return order.index(phase) <= idx


def _left(st: RunState, phase: str) -> bool:
    """True once the run has moved past `phase`."""
    if st.phase == Phase.DONE:
        return True
    return any(h.get("from") == phase for h in st.phase_history)


def evaluate(st: RunState, ok_tools: set[str], *, seed: int | None = None, dataset_sha: str | None = None,
             columns: list[str] | None = None, gates: list[str] | None = None) -> list[Check]:
    """All checks for a run. `ok_tools`: tools that succeeded at least once (from the journal)."""
    task = st.task
    supervised = task is None or task.task_type != "clustering"  # until set_task, assume the common case
    gates = gates or []
    out: list[Check] = []

    def add(id_, stage, title, status, evidence, refs):
        if status != "na" and not _reached(st, stage):
            status, evidence = "pending", "stage not reached yet"
        out.append(Check(id=id_, stage=stage, title=title, status=status, evidence=evidence, refs=refs))

    # ---------------------------------------------------------------- business understanding
    if task:
        add("problem.framed", "UNDERSTAND", "Objective, target and success metric defined", "pass",
            f"{task.task_type} on {task.target or '(unsupervised)'}, primary metric {task.primary_metric}",
            ["CRISP-DM: Business understanding"])
    else:
        add("problem.framed", "UNDERSTAND", "Objective, target and success metric defined",
            "fail" if _left(st, "UNDERSTAND") else "pending", "no task defined", ["CRISP-DM: Business understanding"])
    add("oversight.framing", "UNDERSTAND", "Problem framing reviewed by a person", *_gate_status(st, "framing", gates),
        ["Human oversight (ISO/IEC 42001, EU AI Act Art. 14)"])

    # ---------------------------------------------------------------- data understanding
    add("data.profiled", "EDA", "Data profiled: types, ranges and missingness captured as a schema",
        "pass" if st.profile_artifact_id else ("fail" if _left(st, "EDA") else "pending"),
        f"profile {st.profile_artifact_id}" if st.profile_artifact_id else "no profile",
        ["ML Test Score Data-1", "ISO/IEC 25012 (completeness)"])
    add("data.visual", "EDA", "Exploratory plots rendered and read",
        "pass" if st.plot_ids and st.analyzed_plots else ("warn" if st.plot_ids else
                                                          ("fail" if _left(st, "EDA") else "pending")),
        f"{len(st.plot_ids)} plots, analyzed={st.analyzed_plots}", ["CRISP-DM: Data understanding"])
    crit = [f for f in st.findings if f.severity == "critical"]
    open_crit = [f for f in crit if f.status == "open"]
    add("data.issues", "EDA", "Critical data issues addressed or justified",
        "fail" if open_crit and _left(st, "PREPARE") else ("warn" if open_crit else "pass"),
        f"{len(crit)} critical findings, {len(open_crit)} open" if crit else "no critical findings",
        ["ISO/IEC 25012 (consistency)", "CRISP-DM: Verify data quality"])
    if supervised:
        verdict = st.leakage_verdict
        add("data.leakage", "EDA", "Target leakage audited",
            "pass" if st.leakage_checked and verdict == "clean" else
            ("warn" if st.leakage_checked else ("fail" if _left(st, "EDA") else "pending")),
            f"verdict: {verdict}" if st.leakage_checked else "check_leakage not run", ["Kaufman et al. 2012"])
    else:
        add("data.leakage", "EDA", "Target leakage audited", "na", "unsupervised task", ["Kaufman et al. 2012"])
    add("oversight.data", "EDA", "Data readiness reviewed by a person", *_gate_status(st, "data", gates),
        ["Human oversight (ISO/IEC 42001, EU AI Act Art. 14)"])

    # ---------------------------------------------------------------- data preparation
    add("prep.holdout", "PREPARE", "Sealed holdout separated before any modeling",
        "pass" if st.split_id else ("fail" if _left(st, "PREPARE") else "pending"),
        f"split {st.split_id}" if st.split_id else "no split", ["Train/validation/test separation", "ML Test Score Infra-4"])
    add("prep.fold_safe", "PREPARE", "Preprocessing fitted inside each CV fold (no fold leakage)",
        "pass" if st.current_pipeline_id else ("fail" if _left(st, "PREPARE") else "pending"),
        f"pipeline {st.current_pipeline_id}, compiled per fold by the engine" if st.current_pipeline_id else "no pipeline",
        ["ML Test Score Data-7", "Kaufman et al. 2012"])

    # ---------------------------------------------------------------- modeling
    nodes = st.ok_nodes()
    fams = {n.family for n in nodes}
    if supervised:
        dummy = next((n for n in nodes if n.family == "dummy"), None)
        best = st.node(st.best_trial_id) if st.best_trial_id else None
        if dummy and best and best.cv_mean is not None and dummy.cv_mean is not None:
            d = metric_direction(task.primary_metric)  # type: ignore[union-attr]
            lift = (best.cv_mean - dummy.cv_mean) * d
            add("model.beats_baseline", "BASELINE", "Best model beats the trivial baseline",
                "pass" if lift > 0 else "fail", f"best {best.cv_mean:.4f} vs dummy {dummy.cv_mean:.4f}",
                ["ML Test Score Model-5"])
        else:
            add("model.beats_baseline", "BASELINE", "Best model beats the trivial baseline",
                "fail" if _left(st, "BASELINE") else "pending", "no dummy baseline yet", ["ML Test Score Model-5"])
    else:
        add("model.beats_baseline", "BASELINE", "Best model beats the trivial baseline", "na", "unsupervised task",
            ["ML Test Score Model-5"])
    add("model.diversity", "BASELINE", "At least three model families compared on identical folds",
        "pass" if len(fams - {"dummy"}) >= 3 else ("warn" if fams else "pending"),
        f"families: {sorted(fams - {'dummy'})}" if fams else "no trials", ["CRISP-DM: Select modeling technique"])
    tuned = [n for n in nodes if n.operator == "tune"]
    add("model.tuned", "SEARCH", "Hyperparameters of a promising family tuned",
        "pass" if tuned else ("warn" if _reached(st, "FINALIZE") else "pending"),
        f"{len(tuned)} tuned trials" if tuned else "no tuning trial", ["ML Test Score Model-3"])
    add("oversight.selection", "SEARCH", "Final model choice reviewed by a person",
        *_gate_status(st, "selection", gates), ["Human oversight (ISO/IEC 42001, EU AI Act Art. 14)"])

    # ---------------------------------------------------------------- evaluation
    if supervised:
        hr = st.holdout_report or {}
        add("eval.holdout", "FINALIZE", "Final model scored once on the sealed holdout with 95% CIs",
            "pass" if st.holdout_opened and hr.get("ci95") else ("warn" if st.holdout_opened else "pending"),
            f"n_holdout={hr.get('n_holdout')}" if hr else "holdout not opened", ["ML Test Score Infra-4"])
        gap_ok = hr.get("gap_ok")
        add("eval.gap", "FINALIZE", "CV estimate consistent with holdout (no selection overfitting)",
            "pass" if gap_ok else ("fail" if gap_ok is False else "pending"),
            f"gap {hr.get('cv_vs_holdout_gap')}" if hr else "holdout not opened", ["ML Test Score Monitoring-3"])
        add("eval.explained", "FINALIZE", "Model behaviour explained (global feature importance)",
            "pass" if "explain_model" in ok_tools else "pending", "explain_model ran" if "explain_model" in ok_tools
            else "not explained yet", ["ML Test Score Infra-5", "Model Cards"])
        sens = [c for c in (columns or []) if any(k in c.lower() for k in SENSITIVE)]
        add("eval.fairness", "FINALIZE", "Performance on sensitive groups checked",
            "manual" if sens else "na",
            f"sensitive-looking columns {sens[:6]}: review per-group error rates before use" if sens
            else "no sensitive-looking columns", ["ML Test Score Model-6/Model-7", "Model Cards"])
    else:
        add("eval.clusters", "FINALIZE", "Cluster solution validated with internal indices",
            "pass" if st.clustering_result else "pending", "cluster_search result recorded" if st.clustering_result
            else "no clustering result", ["CRISP-DM: Evaluate results"])

    # ---------------------------------------------------------------- deployment & documentation
    add("repro.lineage", "FINALIZE", "Reproducible: fixed seed, versioned data and split",
        "pass" if seed is not None and dataset_sha and st.split_id else "pending",
        f"seed={seed}, data sha256={dataset_sha[:12] if dataset_sha else None}, split={st.split_id}",
        ["ML Test Score Infra-1", "Datasheets for Datasets"])
    add("deploy.exported", "FINALIZE", "Portable model exported with a parity check and a model card",
        "pass" if st.exported else "pending", "export_model ran" if st.exported else "not exported yet",
        ["Model Cards", "ML Test Score Infra-2"])
    add("deploy.monitoring", "REPORT", "Drift monitoring baseline available for serving",
        "pass" if st.exported else "pending", "PSI/KS baseline stored with the export" if st.exported else "not exported",
        ["ML Test Score Monitoring-2"])
    add("doc.report", "REPORT", "Run report with decisions, risks and evidence",
        "pass" if st.report_artifact_id else "pending", f"report {st.report_artifact_id}" if st.report_artifact_id
        else "no report yet", ["CRISP-DM: Produce final report"])
    return out


def _gate_status(st: RunState, gate: str, gates: list[str]) -> tuple[Status, str]:
    if gate in st.gates_passed:
        return "pass", "signed off by a reviewer"
    if st.mode == "assisted" and gate in gates:
        return "pending", "awaiting reviewer sign-off"
    if st.mode == "copilot":
        return "pass", "every step approved by a person (copilot mode)"
    if st.mode == "manual":
        return "pass", "steps run by a person (manual mode)"
    return "manual", "auto mode: no review gate; review the notebook before relying on the result"


def summary(checks: list[Check]) -> dict:
    counts: dict[str, int] = {}
    for c in checks:
        counts[c.status] = counts.get(c.status, 0) + 1
    applicable = sum(v for k, v in counts.items() if k not in ("na", "pending"))
    return {"counts": counts, "passed": counts.get("pass", 0), "applicable": applicable,
            "score": round(counts.get("pass", 0) / applicable, 3) if applicable else None}


def for_run(project, st: RunState, journal_entries=None) -> list[Check]:
    """Evaluate with the project/journal context resolved."""
    from aeris.core.journal import Journal

    entries = journal_entries if journal_entries is not None else Journal(
        project.run_dir(st.run_id), st.run_id, project.db_path).entries()
    ok_tools = {e.tool for e in entries if e.kind == "tool_result" and e.ok and e.tool}
    sha: str | None = None
    cols: list[str] | None = None
    ds = st.dataset_version_id or st.original_dataset_version_id
    if ds:
        try:
            row = project.dataset_row(ds)
            sha = row.sha256
            cols = [str(c["name"]) if isinstance(c, dict) else str(c) for c in row.columns_json or []
                    if not isinstance(c, dict) or c.get("name")]
        except Exception:
            pass
    return evaluate(st, ok_tools, seed=project.seed, dataset_sha=sha, columns=cols,
                    gates=project.config.agent.gates)
