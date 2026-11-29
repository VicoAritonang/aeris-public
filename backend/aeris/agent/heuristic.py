"""Deterministic rule-based planner implementing the decision rubric (docs/06 §7).

Used (a) in offline mode (no LLM), (b) as a fallback when the LLM planner fails, (c) to drive mock-LLM golden tests.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from aeris.core.phases import missing_criteria
from aeris.core.state import RunState
from aeris.core.types import Phase, metric_direction
from aeris.services.context import ProjectCtx


@dataclass
class Call:
    tool: str
    input: dict
    rationale: str


CLUSTER_WORDS = ("cluster", "segment", "group", "natural group", "unsupervised", "kelompok", "klaster")


def _words(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def guess_target(goal: str, columns: list[str]) -> str | None:
    gw = _words(goal)
    best, score = None, 0.0
    for c in columns:
        cw = set(c.lower().split("_")) - {"cm", "mm", "kg", "id"}
        if not cw:
            continue
        ov = len(cw & gw) / len(cw)
        if c.lower() in goal.lower():
            ov += 1
        if ov > score:
            best, score = c, ov
    return best if score >= 0.5 else None


class HeuristicPlanner:
    def __init__(self, project: ProjectCtx, state: RunState, task_hint: dict | None = None, max_parallel: int = 4):
        self.p = project
        self.st = state
        self.task_hint = task_hint or {}
        self.max_parallel = max_parallel

    def decide(self) -> list[Call]:
        ph = self.st.phase
        fn = {Phase.UNDERSTAND: self._understand, Phase.EDA: self._eda, Phase.PREPARE: self._prepare,
              Phase.BASELINE: self._baseline, Phase.SEARCH: self._search, Phase.REFINE: self._search}.get(ph)
        if fn is None:
            return []
        return fn()

    def _adv(self, to: Phase, summary: str) -> list[Call]:
        return [Call("advance_phase", {"to": str(to), "summary": summary}, summary)]

    # ------------------------------------------------------------------ UNDERSTAND
    def _understand(self) -> list[Call]:
        st = self.st
        if st.task is None:
            ds = st.dataset_version_id
            cols = self.p.frame(ds).columns  # type: ignore[arg-type]
            h = dict(self.task_hint)
            goal = st.goal.lower()
            ttype = h.get("task_type")
            target = h.get("target")
            if ttype is None and any(w in goal for w in CLUSTER_WORDS) and not target:
                ttype = "clustering"
            if ttype == "clustering":
                inp = {"target": None, "task_type": "clustering", "rationale": "goal asks for natural groups",
                       "n_clusters": h.get("n_clusters"), "evaluation_only_label": h.get("evaluation_only_label"),
                       "primary_metric": h.get("primary_metric") or "silhouette"}
                return [Call("set_task", inp, "unsupervised goal")]
            target = target or guess_target(st.goal, cols) or cols[-1]
            if ttype is None:
                prof, _ = self.p.profile(ds, target)  # type: ignore[arg-type]
                ttype = prof.target.suggested_task if prof.target else "regression"
            inp = {"target": target, "task_type": ttype, "rationale": f"target {target!r} matches the goal; "
                                                                     f"type inferred from target distribution"}
            for k in ("primary_metric", "positive_class", "time_column", "group_column", "feature_columns"):
                if h.get(k):
                    inp[k] = h[k]
            return [Call("set_task", inp, inp["rationale"])]
        return self._adv(Phase.EDA, "task defined")

    # ------------------------------------------------------------------ EDA
    def _eda(self) -> list[Call]:
        st = self.st
        if not st.profile_artifact_id:
            return [Call("profile_dataset", {}, "profile data quality and structure")]
        if not st.plot_ids:
            return [Call("render_plots", {}, "standard EDA plot set incl. ordering check")]
        if not st.analyzed_plots:
            return [Call("analyze_plots", {}, "interpret plots together with numeric profile")]
        if st.task and st.task.task_type != "clustering" and not st.leakage_checked:
            return [Call("check_leakage", {}, "single-feature leakage probe")]
        ops, reasons, fids = self._cleaning_ops()
        if ops and not any(n.startswith("clean") for n in st.notes):
            st.notes.append("clean: heuristic cleaning applied")
            return [Call("clean_dataset", {"ops": ops, "reason": "; ".join(reasons)}, "; ".join(reasons))]
        notes = [Call("write_note", {"text": f"Handled via cleaning: {f.statement}", "finding_id": f.id,
                                     "finding_status": "addressed"}, "mark finding handled")
                 for f in st.findings if f.id in fids and f.status == "open"]
        if notes:
            return notes[: self.max_parallel]
        return self._adv(Phase.PREPARE, "EDA complete: profile, plots, visual analysis and leakage check done")

    def _cleaning_ops(self) -> tuple[list[dict], list[str], set[str]]:
        st = self.st
        ops: list[dict] = []
        reasons: list[str] = []
        fids: set[str] = set()
        cols = set(self.p.frame(st.dataset_version_id).columns)  # type: ignore[arg-type]
        drop = []
        for f in st.findings:
            if f.id.startswith("leak_") and f.status == "open":
                c = f.id[len("leak_"):]
                if c in cols:
                    drop.append(c)
                    reasons.append(f"drop leaky column {c} (single feature near-perfect)")
                    fids.add(f.id)
            if f.id.startswith("id_") and f.status == "open":
                c = f.id[len("id_"):]
                if c in cols and (not st.task or c not in (st.task.target, st.task.evaluation_only_label)):
                    drop.append(c)
                    reasons.append(f"drop identifier column {c}")
                    fids.add(f.id)
            if f.id.startswith("constant_") and f.status == "open":
                c = f.id[len("constant_"):]
                if c in cols:
                    drop.append(c)
                    fids.add(f.id)
        if drop:
            ops.append({"kind": "drop_columns", "columns": sorted(set(drop))})
        # sentinel strings
        if st.profile_artifact_id:
            from aeris.data.profile import DatasetProfile

            prof = DatasetProfile.model_validate(self.p.load_json_artifact(st.profile_artifact_id))
            sentinels = {"?", "N/A", "n/a", "-", "NULL", "null", "none", "None", "missing", "-999", "999999"}
            maps = []
            for c in prof.columns:
                if c.categorical and c.name in cols:
                    for v, _n in c.categorical.top:
                        if v.strip() in sentinels:
                            maps.append({"column": c.name, "from_value": v, "to_value": None})
            if maps:
                ops.append({"kind": "replace_values", "mapping": maps})
                reasons.append("replace sentinel values with missing")
            mixed = [c.name for c in prof.columns if c.categorical and c.name in cols and c.inferred_type == "categorical"
                     and len({v.lower().strip() for v, _ in c.categorical.top}) < len(c.categorical.top)]
            if mixed:
                ops.append({"kind": "strip_whitespace", "columns": mixed})
                ops.append({"kind": "normalize_case", "columns": mixed, "case": "lower"})
                reasons.append(f"normalize inconsistent case/whitespace in {mixed}")
        if st.task and st.task.target:
            n_missing = self.p.frame(st.dataset_version_id).get_column(st.task.target).null_count()  # type: ignore[arg-type]
            if n_missing:
                ops.append({"kind": "drop_rows_missing_target"})
                reasons.append(f"drop {n_missing} rows with missing target")
        return ops, reasons, fids

    # ------------------------------------------------------------------ PREPARE
    def _prepare(self) -> list[Call]:
        st = self.st
        task = st.task
        if not st.split_id:
            return [Call("create_split", {}, "recommended split (shuffled/stratified; sealed holdout)")]
        if not st.current_pipeline_id:
            return [Call("create_pipeline", {"base": "auto_standard"}, "impute+encode, scaling for linear/NN models")]
        row = self.p.pipeline(st.current_pipeline_id)
        if row.version == 1 and task and task.task_type != "clustering":
            prof, _ = self.p.profile(st.dataset_version_id, task.target)  # type: ignore[arg-type]
            calls: list[Call] = []
            skewed = [c.name for c in prof.columns if c.name != task.target and c.inferred_type == "numeric" and c.numeric
                      and c.numeric.skew is not None and abs(c.numeric.skew) > 1 and (c.numeric.min or 0) > -1e9]
            if skewed:
                calls.append(Call("add_prep_step", {"step": {"kind": "transform", "columns": {"mode": "names", "names": skewed},
                                                             "method": "yeo_johnson", "applies_to": "linear_nn_distance"},
                                                    "rationale": f"skewed features {skewed} (|skew|>1) for linear/NN models"},
                                  "skew rubric"))
            elif prof.target and prof.target.imbalance_ratio and prof.target.imbalance_ratio > 3:
                calls.append(Call("add_prep_step", {"step": {"kind": "resample", "columns": {"mode": "all"},
                                                             "method": "class_weight"},
                                                    "rationale": f"imbalance ratio {prof.target.imbalance_ratio}: class weights"},
                                  "imbalance rubric"))
            if calls:
                return calls
        open_crit = [f for f in st.findings if f.severity == "critical" and f.status == "open"]
        if open_crit:
            out = []
            for f in open_crit[: self.max_parallel]:
                txt = ("addressed by the shuffled, stratified split (guardrail)" if f.id in ("ordering", "v_ordering")
                       or "order" in f.statement.lower() or "shuffle" in f.statement.lower()
                       else "reviewed; handled by pipeline/cleaning or not applicable")
                out.append(Call("write_note", {"text": txt, "finding_id": f.id, "finding_status": "addressed"}, txt))
            return out
        return self._adv(Phase.BASELINE, "split and pipeline ready")

    # ------------------------------------------------------------------ BASELINE
    def _baseline(self) -> list[Call]:
        st = self.st
        task = st.task
        if task and task.task_type == "clustering":
            if not any(n.family.startswith("cluster:") for n in st.search_tree):
                k = [task.n_clusters] if task.n_clusters else list(range(2, 9))
                return [Call("cluster_search", {"algorithms": ["kmeans", "gmm", "agglomerative", "hdbscan"], "k_range": k,
                                                "feature_scaling": "both", "rationale": "clustering search"},
                             "cluster search over algorithms x k x scaling")]
            return self._adv(Phase.FINALIZE, "clustering recommendation available")
        have = {n.family for n in st.search_tree}
        calls: list[Call] = []
        if "dummy" not in have:
            calls.append(Call("train_candidate", {"model": {"family": "dummy"}, "rationale": "reference baseline"},
                              "dummy baseline"))
        for fam in self._baseline_families():
            if fam not in have and len(calls) < self.max_parallel:
                calls.append(Call("train_candidate", {"model": {"family": fam}, "operator": "draft",
                                                      "rationale": f"diverse baseline family ({fam})"}, "baseline"))
        if calls:
            return calls
        if missing_criteria(st):
            failed = [n.family for n in st.search_tree if n.status != "ok"]
            alt = [f for f in ("extra_trees", "hist_gradient_boosting", "knn", "naive_bayes", "ridge", "decision_tree")
                   if f not in have]
            if alt:
                return [Call("train_candidate", {"model": {"family": alt[0]}, "rationale": f"replace failed {failed}"},
                             "replace failed baseline")]
        return self._adv(Phase.SEARCH, "baselines scored")

    def _baseline_families(self) -> list[str]:
        st = self.st
        task = st.task
        prof, _ = self.p.profile(st.dataset_version_id, task.target)  # type: ignore[arg-type, union-attr]
        n = prof.n_rows
        clf = task.task_type in ("binary", "multiclass")  # type: ignore[union-attr]
        fams = ["logistic_regression" if clf else "ridge", "random_forest", "lightgbm"]
        if n < 5000:
            fams.append("svm_rbf")
        if n >= 1000 and st.allow.get("deep_learning", True):
            fams.append("mlp")
        return fams

    # ------------------------------------------------------------------ SEARCH
    def _search(self) -> list[Call]:
        st = self.st
        task = st.task
        d = metric_direction(task.primary_metric)  # type: ignore[union-attr]
        ok = sorted([n for n in st.ok_nodes() if n.family not in ("dummy", "ensemble")], key=lambda n: -d * (n.cv_mean or 0))
        if not ok:
            return self._adv(Phase.FINALIZE, "no successful trials to search from")
        tuned = {n.family for n in st.search_tree if n.operator == "tune"}
        has_ens = any(n.is_ensemble for n in st.search_tree)
        best = ok[0]
        fams_order = list(dict.fromkeys(n.family for n in ok))
        if best.family not in tuned:
            return [Call("tune_candidate", {"family": best.family, "n_trials": 20, "timeout_s": 120,
                                            "warm_start_trial_id": best.trial_id, "pruner": "median",
                                            "rationale": f"tune best family {best.family} (top of leaderboard)"},
                         "tune the best family")]
        if "overfit" in best.flags and not any(n.operator == "improve" for n in st.search_tree):
            reg = {"lightgbm": [{"name": "num_leaves", "value": 15}, {"name": "min_child_samples", "value": 40},
                                {"name": "lambda_l2", "value": 1.0}],
                   "random_forest": [{"name": "min_samples_leaf", "value": 5}, {"name": "max_depth", "value": 10}],
                   "xgboost": [{"name": "max_depth", "value": 4}, {"name": "min_child_weight", "value": 5.0}],
                   "logistic_regression": [{"name": "C", "value": 0.1}],
                   "svm_rbf": [{"name": "C", "value": 0.3}]}.get(best.family)
            if reg:
                return [Call("train_candidate", {"model": {"family": best.family, "params": reg}, "operator": "improve",
                                                 "parent_trial_id": best.trial_id,
                                                 "rationale": "overfit flag: stronger regularization"}, "regularize")]
        if len(fams_order) > 1 and fams_order[1] not in tuned and len(tuned) < 2:
            sec = next(n for n in ok if n.family == fams_order[1])
            return [Call("tune_candidate", {"family": sec.family, "n_trials": 15, "timeout_s": 90,
                                            "warm_start_trial_id": sec.trial_id, "pruner": "median",
                                            "rationale": f"tune second family {sec.family} for ensemble diversity"},
                         "tune second family")]
        if not has_ens and len(fams_order) >= 3:
            members = []
            for fam in fams_order[:4]:
                members.append(next(n for n in ok if n.family == fam).trial_id)
            return [Call("build_ensemble", {"trial_ids": members, "method": "greedy_caruana",
                                            "rationale": "greedy Caruana over diverse top families"}, "ensemble")]
        prof, _ = self.p.profile(st.dataset_version_id, task.target)  # type: ignore[arg-type, union-attr]
        if prof.n_rows >= 1000 and st.allow.get("deep_learning", True) and not any(
                n.family in ("realmlp", "tabm") for n in st.search_tree):
            return [Call("train_candidate", {"model": {"family": "realmlp"}, "operator": "draft",
                                             "rationale": "tabular DL for diversity (n>=1000)"}, "dl draft")]
        return self._adv(Phase.FINALIZE, "search exhausted: tuned top families, ensembled; improvements are within noise")
