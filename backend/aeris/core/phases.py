"""Phase exit criteria (docs/06 §2): hard criteria checked in code; soft ones are judged by the critic."""

from __future__ import annotations

from aeris.core.state import RunState
from aeris.core.types import Phase

NEXT = {
    Phase.UNDERSTAND: Phase.EDA, Phase.EDA: Phase.PREPARE, Phase.PREPARE: Phase.BASELINE,
    Phase.BASELINE: Phase.SEARCH, Phase.SEARCH: Phase.FINALIZE, Phase.REFINE: Phase.FINALIZE,
    Phase.FINALIZE: Phase.REPORT, Phase.REPORT: Phase.DONE,
}

ALLOWED_TRANSITIONS = {
    Phase.UNDERSTAND: {Phase.EDA},
    Phase.EDA: {Phase.PREPARE, Phase.UNDERSTAND},
    Phase.PREPARE: {Phase.BASELINE, Phase.EDA},
    Phase.BASELINE: {Phase.SEARCH, Phase.FINALIZE, Phase.PREPARE},
    Phase.SEARCH: {Phase.REFINE, Phase.FINALIZE, Phase.PREPARE},
    Phase.REFINE: {Phase.SEARCH, Phase.FINALIZE},
    Phase.FINALIZE: {Phase.REPORT},
    Phase.REPORT: {Phase.DONE},
}

PHASE_GOALS = {
    Phase.UNDERSTAND: "Load the data, read the user's goal and define the task (set_task).",
    Phase.EDA: "Understand data quality and structure: profile, standard plots, visual analysis, leakage check; "
               "clean obvious issues (ids, sentinels, leaky columns) with clean_dataset.",
    Phase.PREPARE: "Create the sealed split (create_split) and a prep pipeline justified by findings; preview it.",
    Phase.BASELINE: "Score the dummy baseline plus >=3 diverse model families with default params.",
    Phase.SEARCH: "Improve via best-first tree search: improve/draft/debug candidates, tune promising families, "
                  "ensemble diverse good trials; stop on patience/budget.",
    Phase.REFINE: "Fix diagnosed issues (overfit/underfit/calibration) found by diagnose_trial or the critic.",
    Phase.FINALIZE: "finalize_model (selection rule) -> evaluate_holdout (once) -> explain_model -> export_model.",
    Phase.REPORT: "generate_report, then finish.",
}


def _baseline_families(st: RunState) -> set[str]:
    return {n.family for n in st.ok_nodes()}


def missing_criteria(st: RunState, phase: Phase | None = None) -> list[str]:
    """Hard exit criteria still unmet for `phase` (default: current phase)."""
    ph = phase or st.phase
    task = st.task
    miss: list[str] = []
    if ph == Phase.UNDERSTAND:
        if not st.dataset_version_id:
            miss.append("load_dataset")
        if not task:
            miss.append("set_task")
    elif ph == Phase.EDA:
        if not st.profile_artifact_id:
            miss.append("profile_dataset")
        if not st.plot_ids:
            miss.append("render_plots (standard set)")
        if not st.analyzed_plots:
            miss.append("analyze_plots")
        if task and task.task_type != "clustering" and not st.leakage_checked:
            miss.append("check_leakage")
    elif ph == Phase.PREPARE:
        if not st.split_id:
            miss.append("create_split")
        if not st.current_pipeline_id:
            miss.append("create_pipeline")
    elif ph == Phase.BASELINE:
        if task and task.task_type == "clustering":
            if not any(n.family.startswith("cluster:") for n in st.search_tree):
                miss.append("cluster_search")
        else:
            fams = _baseline_families(st)
            if "dummy" not in fams:
                miss.append("train_candidate(dummy)")
            if len(fams - {"dummy"}) < 3:
                miss.append(f"train >=3 non-dummy families (have {sorted(fams - {'dummy'})})")
    elif ph in (Phase.SEARCH, Phase.REFINE):
        pass
    elif ph == Phase.FINALIZE:
        if not st.final_model_version_id:
            miss.append("finalize_model")
        if task and task.task_type != "clustering" and not st.holdout_opened:
            miss.append("evaluate_holdout")
        if not st.exported:
            miss.append("export_model")
    elif ph == Phase.REPORT:
        if not st.report_artifact_id:
            miss.append("generate_report")
    return miss
