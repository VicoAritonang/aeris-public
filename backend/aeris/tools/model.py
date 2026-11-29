"""Modeling tools (docs/07 §6): list_models, train_candidate, tune_candidate, build_ensemble, cluster_search."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aeris.core.state import SearchNode
from aeris.core.types import AerisError, ErrorCode, ModelFamily, Param, Phase, TaskType, metric_direction
from aeris.db import models as dbm
from aeris.ids import new_id
from aeris.models.registry import ModelCard, ParamSpace, get_spec, model_card, rank_families, validate_params
from aeris.storage.workspace import write_json
from aeris.tools.base import PH_TRAIN, Tool, ToolContext, run_job
from aeris.tools.worker_jobs import job_cluster, job_train_cv, job_tune


class ModelSpecIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    family: ModelFamily
    params: list[Param] = Field(default_factory=list)


class TrialResultOut(BaseModel):
    trial_id: str
    family: str
    status: Literal["ok", "failed", "timeout", "pruned"]
    cv_scores: dict[str, dict]
    train_scores: dict[str, float]
    primary_metric: str
    cv_mean: float | None
    cv_std: float | None
    fit_time_s: float
    predict_time_ms_per_1k: float
    n_features_used: int
    diagnostics_flags: list[str]
    oof_artifact_id: str | None
    params_used: dict
    auto_inserted: list[str]
    is_new_best: bool
    error: dict | None


# ------------------------------------------------------------------------ helpers
def _pipeline_steps(ctx: ToolContext, pipeline_id: str | None, version: int | None = None):
    pl_id = pipeline_id or ctx.state.current_pipeline_id
    if not pl_id:
        raise AerisError(ErrorCode.UNKNOWN_ID, "no pipeline", hint="call create_pipeline first")
    row = ctx.project.pipeline(pl_id, version)
    from aeris.tools.jev import check_augment_steps

    check_augment_steps(ctx, row.steps_json or [])
    return row, row.steps_json or []


def _check_budget(ctx: ToolContext, n: int = 1) -> None:
    b, u = ctx.state.budgets, ctx.state.used
    if ctx.state.mode != "manual" and u.trials + n > b.max_trials:
        raise AerisError(ErrorCode.BUDGET_EXHAUSTED, f"trial budget exhausted ({u.trials}/{b.max_trials})",
                       hint="advance to FINALIZE", retryable=False)


def _median_std(ctx: ToolContext) -> float | None:
    stds = [n.cv_std for n in ctx.state.ok_nodes() if n.cv_std is not None and not n.is_ensemble]
    return float(np.median(stds)) if len(stds) >= 3 else None


def record_trial(ctx: ToolContext, res: dict, family: str, params: dict, pl_row, operator: str,
                 parent: str | None, rationale: str, trial_id: str | None = None, extra: dict | None = None) -> TrialResultOut:
    from aeris.train.cv_runner import CVResult, TaskData, diagnose_flags

    task = ctx.require_task()
    m = task.primary_metric
    tid = trial_id or new_id("tr")
    cv = res.get("cv_scores") or {}
    mean = (cv.get(m) or {}).get("mean")
    std = (cv.get(m) or {}).get("std")
    flags = list(res.get("flags") or [])
    if res.get("status") == "ok":
        fake = CVResult(status="ok", cv_scores=cv, train_scores=res.get("train_scores") or {}, fit_time_s=0,
                        predict_time_ms_per_1k=res.get("predict_time_ms_per_1k") or 0, n_features_used=0, flags=[],
                        oof_pred=None, oof_proba=None, params_used={})
        td = TaskData(X=pd.DataFrame(), y=np.zeros(1), task=task.task_type, classes=task.classes, folds=[],
                      col_info=None, primary_metric=m)  # type: ignore[arg-type]
        extra_flags = diagnose_flags(fake, td, median_std=_median_std(ctx),
                                     dummy_score=ctx.state.dummy_score if family != "dummy" else None,
                                     latency_budget_ms=ctx.project.config.deploy.latency_budget_ms)
        flags = sorted(set([f for f in flags if f not in ("overfit", "underfit", "unstable_folds", "slow")] + extra_flags))
    tdir = ctx.project.paths.trials / tid
    tdir.mkdir(parents=True, exist_ok=True)
    oof_aid = None
    if res.get("oof_path"):
        src = Path(res["oof_path"])
        dst = tdir / "oof.parquet"
        if src != dst and src.exists():
            dst.write_bytes(src.read_bytes())
        oof_aid = ctx.project.add_artifact("oof", dst, mime="application/vnd.apache.parquet", run_id=ctx.run_id,
                                           meta={"trial_id": tid}).id
    spec = {"family": family, "params": params, "pipeline_id": pl_row.id if pl_row else None,
            "pipeline_version": pl_row.version if pl_row else None, "split_id": ctx.state.split_id,
            "operator": operator, "parent_trial_id": parent, "rationale": rationale, **(extra or {})}
    write_json(tdir / "spec.json", spec)
    write_json(tdir / "metrics.json", res)
    row = dbm.Trial(id=tid, project_id=ctx.project.id, run_id=ctx.run_id, split_id=ctx.state.split_id,
                    pipeline_id=pl_row.id if pl_row else None, pipeline_version=pl_row.version if pl_row else None,
                    family=family, params_json=params, operator=operator, parent_trial_id=parent,
                    status=res.get("status", "failed"), primary_metric=m, cv_mean=mean, cv_std=std, cv_json=cv,
                    train_json=res.get("train_scores") or {}, flags_json=flags,
                    extra_json={k: v for k, v in res.items() if k in ("auto_inserted", "best_iterations", "error",
                                                                      "predict_time_ms_per_1k", "n_features_used")}
                    | (extra or {}),
                    fit_time_s=res.get("fit_time_s"), rationale=rationale)
    ctx.project.save_trial(row)
    st = ctx.state
    st.used.trials += 1
    if family == "dummy" and mean is not None:
        st.dummy_score = mean
    node = SearchNode(trial_id=tid, parent_trial_id=parent, operator=operator, family=family,
                      pipeline_id=row.pipeline_id, pipeline_version=row.pipeline_version, status=row.status,
                      cv_mean=mean, cv_std=std, train_score=(res.get("train_scores") or {}).get(m),
                      fit_time_s=res.get("fit_time_s"), flags=flags, params=params,
                      is_ensemble=family == "ensemble", n_features=res.get("n_features_used"),
                      predict_ms_per_1k=res.get("predict_time_ms_per_1k"))
    st.search_tree.append(node)
    if parent and (pn := st.node(parent)):
        pn.children += 1
    is_best = False
    if row.status == "ok" and mean is not None and family != "dummy":
        d = metric_direction(m)
        best = st.node(st.best_trial_id) if st.best_trial_id else None
        if best is None or best.cv_mean is None or d * (mean - best.cv_mean) > 0:
            is_best = True
            st.best_trial_id = tid
            st.best_score_history.append(mean)
    out = TrialResultOut(trial_id=tid, family=family, status=row.status, cv_scores=cv,
                         train_scores=res.get("train_scores") or {}, primary_metric=m, cv_mean=mean, cv_std=std,
                         fit_time_s=res.get("fit_time_s") or 0.0,
                         predict_time_ms_per_1k=res.get("predict_time_ms_per_1k") or 0.0,
                         n_features_used=res.get("n_features_used") or 0, diagnostics_flags=flags,
                         oof_artifact_id=oof_aid, params_used=res.get("params_used") or params,
                         auto_inserted=res.get("auto_inserted") or [], is_new_best=is_best, error=res.get("error"))
    ctx.emit("trial_scored", {"trial": {"trial_id": tid, "family": family, "status": row.status, "cv_mean": mean,
                                        "cv_std": std, "metric": m, "operator": operator, "parent_trial_id": parent,
                                        "flags": flags, "fit_time_s": row.fit_time_s, "is_new_best": is_best,
                                        "params": params}})
    return out


def _trial_summary(out: TrialResultOut) -> str:
    if out.status != "ok":
        e = out.error or {}
        return f"{out.trial_id} {out.family} {out.status}: {e.get('code')} {e.get('message', '')[:150]} hint={e.get('hint')}"
    tr = out.train_scores.get(out.primary_metric)
    return (f"{out.trial_id} {out.family}: {out.primary_metric}={out.cv_mean:.4f}±{out.cv_std:.4f}"
            + (f" (train {tr:.4f})" if tr is not None else "") + f" fit={out.fit_time_s:.1f}s flags={out.diagnostics_flags}"
            + (" NEW BEST" if out.is_new_best else ""))


# ------------------------------------------------------------------------ list_models
class ListModelsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task_type: TaskType | None = None
    n_rows: int | None = None
    n_features: int | None = None
    has_categoricals: bool | None = None
    has_text: bool | None = None


class ListModelsOutput(BaseModel):
    candidates: list[ModelCard]


class ListModels(Tool):
    name = "list_models"
    group = "model"
    description = ("List suitable model families for the task, ranked by data-size heuristics, with default params, "
                   "default search space, cost estimate and preprocessing needs.")
    Input = ListModelsInput
    Output = ListModelsOutput
    allowed_phases = {Phase.PREPARE, Phase.BASELINE, Phase.SEARCH, Phase.REFINE}

    def run(self, inp: ListModelsInput, ctx: ToolContext) -> ListModelsOutput:
        task = ctx.state.task
        ds = ctx.state.dataset_version_id
        prof = ctx.project.profile(ds, task.target)[0] if ds and task else None
        ttype = inp.task_type or (task.task_type if task else "multiclass")
        n_rows = inp.n_rows or (prof.n_rows if prof else 1000)
        n_feat = inp.n_features or (prof.n_cols - 1 if prof else 10)
        has_cat = inp.has_categoricals if inp.has_categoricals is not None else bool(
            prof and any(c.inferred_type == "categorical" for c in prof.columns))
        has_text = inp.has_text if inp.has_text is not None else bool(
            prof and any(c.inferred_type == "text" for c in prof.columns))
        allow = ctx.project.config.allow
        specs = rank_families(ttype, n_rows, n_feat, has_cat, has_text,
                              allow_dl=ctx.state.allow.get("deep_learning", allow.deep_learning),
                              allow_tabpfn=ctx.state.allow.get("tabpfn", allow.tabpfn) and ctx.project.config.plugins.tabpfn.enabled,
                              include=ctx.project.config.models.include, exclude=ctx.project.config.models.exclude)
        cards = [model_card(s, n_rows) for s in specs]
        return ListModelsOutput(candidates=cards)

    def summarize(self, out: ListModelsOutput) -> str:
        return ", ".join(f"{c.family}(~{c.est_fit_seconds}s)" for c in out.candidates)


# ------------------------------------------------------------------------ train_candidate
class TrainCandidateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pipeline_id: str | None = Field(None, description="defaults to the current pipeline")
    model: ModelSpecIn
    parent_trial_id: str | None = None
    operator: Literal["draft", "improve", "debug", "tune", "ensemble", "manual"] = "draft"
    rationale: str
    timeout_s: int | None = None


class TrainCandidate(Tool):
    name = "train_candidate"
    group = "model"
    description = ("Cross-validate one (pipeline, model family, params) candidate on identical folds. Returns CV "
                   "mean±std for all metrics, train score (overfit gap), timing and diagnostic flags. This is the "
                   "unit of the search tree; set parent_trial_id/operator when improving or debugging a trial.")
    Input = TrainCandidateInput
    Output = TrialResultOut
    allowed_phases = PH_TRAIN
    side_effects = "new_trial"
    execution = "worker"

    def validate(self, inp: TrainCandidateInput, ctx: ToolContext) -> None:
        task = ctx.require_task()
        if task.task_type == "clustering":
            raise AerisError(ErrorCode.TASK_MISMATCH, "use cluster_search for clustering tasks")
        if not ctx.state.split_id:
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no split", hint="call create_split first")
        spec = get_spec(inp.model.family)
        if task.task_type not in spec.tasks:
            raise AerisError(ErrorCode.TASK_MISMATCH, f"{inp.model.family} does not support {task.task_type}",
                           hint=f"supported: {sorted(spec.tasks)}")
        if spec.tier == "dl" and not ctx.state.allow.get("deep_learning", ctx.project.config.allow.deep_learning):
            raise AerisError(ErrorCode.TOOL_DISABLED, "deep learning disabled for this run", retryable=False)
        if inp.model.family == "tabpfn" and not (ctx.project.config.plugins.tabpfn.enabled and ctx.state.allow.get(
                "tabpfn", ctx.project.config.allow.tabpfn)):
            raise AerisError(ErrorCode.TOOL_DISABLED, "TabPFN plugin disabled (license: ADR-0003)", retryable=False)
        if inp.model.family == "ensemble":
            raise AerisError(ErrorCode.SCHEMA_INVALID, "use build_ensemble for ensembles")
        validate_params(spec, inp.model.params, task.task_type)
        if inp.parent_trial_id:
            ctx.project.trial(inp.parent_trial_id)
        _pipeline_steps(ctx, inp.pipeline_id)
        _check_budget(ctx)

    def run(self, inp: TrainCandidateInput, ctx: ToolContext) -> TrialResultOut:
        from aeris.core.types import params_to_dict
        from aeris.models.registry import normalize_param_names

        pl_row, steps = _pipeline_steps(ctx, inp.pipeline_id)
        tid = new_id("tr")
        params = normalize_param_names(get_spec(inp.model.family), params_to_dict(inp.model.params))
        from aeris.tools.taskdata import make_payload

        payload = make_payload(ctx, {
            "steps": steps, "family": inp.model.family, "params": params,
            "timeout_s": inp.timeout_s or 900, "trial_dir": str(ctx.project.paths.trials / tid)})
        res = run_job(ctx, job_train_cv, payload, "train_candidate")
        return record_trial(ctx, res, inp.model.family, params, pl_row, inp.operator, inp.parent_trial_id,
                            inp.rationale, trial_id=tid)

    def summarize(self, out: TrialResultOut) -> str:
        return _trial_summary(out)


# ------------------------------------------------------------------------ tune_candidate
class TuneCandidateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pipeline_id: str | None = None
    family: ModelFamily
    search_space: list[ParamSpace] | None = None
    n_trials: int = 30
    timeout_s: int = 300
    warm_start_trial_id: str | None = None
    pruner: Literal["median", "hyperband", "none"] = "median"
    rationale: str


class TuneOutput(BaseModel):
    study_id: str
    best_trial_id: str | None
    best_params: dict
    best_cv: dict | None
    n_completed: int
    n_pruned: int
    importance: dict[str, float]
    history: list[tuple[int, float | None]]
    improved_over_warm_start: bool | None


class TuneCandidate(Tool):
    name = "tune_candidate"
    group = "model"
    description = ("Optuna TPE hyperparameter search for one family (default search space if none given), with "
                   "pruning on folds. Use only for families whose default is already among the top-3.")
    Input = TuneCandidateInput
    Output = TuneOutput
    allowed_phases = {Phase.SEARCH, Phase.REFINE}
    side_effects = "new_trial"
    execution = "worker"

    def validate(self, inp: TuneCandidateInput, ctx: ToolContext) -> None:
        task = ctx.require_task()
        spec = get_spec(inp.family)
        if task.task_type not in spec.tasks or inp.family in ("ensemble", "dummy"):
            raise AerisError(ErrorCode.TASK_MISMATCH, f"cannot tune {inp.family} for {task.task_type}")
        if not (spec.space or inp.search_space):
            raise AerisError(ErrorCode.SCHEMA_INVALID, f"{inp.family} has no search space", hint="pass search_space")
        if not 1 <= inp.n_trials <= 500:
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "n_trials must be 1..500")
        if spec.tier == "dl" and not ctx.state.allow.get("deep_learning", ctx.project.config.allow.deep_learning):
            raise AerisError(ErrorCode.TOOL_DISABLED, "deep learning disabled", retryable=False)
        from aeris.models.registry import UNIVERSAL_PARAMS

        names = {p.name for p in [*spec.params, *UNIVERSAL_PARAMS]}
        for s in inp.search_space or []:
            if s.name not in names:
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown param {s.name} for {inp.family}", hint=f"params: {sorted(names)}")
        _pipeline_steps(ctx, inp.pipeline_id)
        _check_budget(ctx)

    def run(self, inp: TuneCandidateInput, ctx: ToolContext) -> TuneOutput:
        return _tune_run(inp, ctx)

    def summarize(self, out: TuneOutput) -> str:
        bc = out.best_cv or {}
        return (f"{out.study_id}: {out.n_completed} trials ({out.n_pruned} pruned), best {out.best_trial_id} "
                f"cv={bc.get('mean')}±{bc.get('std')} params={out.best_params}")


def _tune_run(inp: TuneCandidateInput, ctx: ToolContext) -> TuneOutput:
    from aeris.tools.taskdata import make_payload

    task = ctx.require_task()
    pl_row, steps = _pipeline_steps(ctx, inp.pipeline_id)
    spec = get_spec(inp.family)
    budget_left = ctx.state.budgets.max_trials - ctx.state.used.trials if ctx.state.mode != "manual" else inp.n_trials
    n_trials = max(1, min(inp.n_trials, budget_left))
    warm = None
    warm_score = None
    if inp.warm_start_trial_id:
        wt = ctx.project.trial(inp.warm_start_trial_id)
        warm = wt.params_json or {}
        warm_score = wt.cv_mean
    st_id = new_id("st")
    sdir = ctx.project.paths.studies / st_id
    sdir.mkdir(parents=True, exist_ok=True)
    space = [s.model_dump() for s in (inp.search_space or spec.space)]
    payload = make_payload(ctx, {"steps": steps, "family": inp.family, "space": space, "n_trials": n_trials,
                                 "timeout_s": inp.timeout_s, "pruner": inp.pruner, "warm_start_params": warm,
                                 "study_dir": str(sdir), "trial_timeout_s": max(60, inp.timeout_s)})
    res = run_job(ctx, job_tune, payload, "tune_candidate")
    trial_ids = []
    best_tid, best_cv, best_params = None, None, {}
    d = metric_direction(task.primary_metric)
    for t in res["trials"]:
        if t["state"] != "ok":
            ctx.state.used.trials += 1
            continue
        out = record_trial(ctx, t, inp.family, t["params"], pl_row, "tune", inp.warm_start_trial_id, inp.rationale,
                           extra={"study_id": st_id, "optuna_number": t["number"]})
        trial_ids.append(out.trial_id)
        if out.cv_mean is not None and (best_cv is None or d * (out.cv_mean - best_cv["mean"]) > 0):
            best_tid, best_cv, best_params = out.trial_id, out.cv_scores[task.primary_metric], t["params"]
    from aeris.db.session import session_scope

    with session_scope(ctx.project.db_path) as s:
        s.add(dbm.Study(id=st_id, project_id=ctx.project.id, run_id=ctx.run_id, family=inp.family, space_json=space,
                        trial_ids_json=trial_ids, best_trial_id=best_tid))
    write_json(sdir / "summary.json", {"best_trial_id": best_tid, "importance": res["importance"],
                                       "history": res["history"], "n_pruned": res["n_pruned"]})
    improved = None
    if warm_score is not None and best_cv is not None:
        improved = d * (best_cv["mean"] - warm_score) > 0
    return TuneOutput(study_id=st_id, best_trial_id=best_tid, best_params=best_params, best_cv=best_cv,
                      n_completed=len(trial_ids), n_pruned=res["n_pruned"], importance=res["importance"],
                      history=res["history"], improved_over_warm_start=improved)



# ------------------------------------------------------------------------ build_ensemble
class BuildEnsembleInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trial_ids: list[str]
    method: Literal["soft_voting", "greedy_caruana", "stacking_linear", "stacking_lgbm"] = "greedy_caruana"
    rationale: str


class EnsembleOut(TrialResultOut):
    members: list[dict]
    oof_correlations: list[list[float]]


def _load_oof(ctx: ToolContext, tid: str, task_type: str) -> np.ndarray:
    p = ctx.project.paths.trials / tid / "oof.parquet"
    if not p.exists():
        raise AerisError(ErrorCode.UNKNOWN_ID, f"trial {tid} has no OOF predictions (failed or pruned?)")
    df = pd.read_parquet(p)
    if task_type == "regression":
        return df["pred"].to_numpy(dtype=float)
    cols = sorted([c for c in df.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    return df[cols].to_numpy(dtype=float)


class BuildEnsemble(Tool):
    name = "build_ensemble"
    group = "model"
    description = ("Ensemble 2-20 OK trials of the same split using their out-of-fold predictions (greedy Caruana "
                   "selection with replacement by default; soft voting; linear/LightGBM stacking). Prefer diverse "
                   "members (OOF correlation < 0.95).")
    Input = BuildEnsembleInput
    Output = EnsembleOut
    allowed_phases = {Phase.SEARCH, Phase.REFINE}
    side_effects = "new_trial"

    def validate(self, inp: BuildEnsembleInput, ctx: ToolContext) -> None:
        task = ctx.require_task()
        if not 2 <= len(set(inp.trial_ids)) <= 20:
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "need 2..20 distinct trials")
        for t in inp.trial_ids:
            row = ctx.project.trial(t)
            if row.status != "ok" or row.split_id != ctx.state.split_id:
                raise AerisError(ErrorCode.UNKNOWN_ID, f"trial {t} is not an OK trial on the current split")
            if row.family == "ensemble":
                raise AerisError(ErrorCode.SCHEMA_INVALID, "nested ensembles are not supported")
        if task.task_type == "clustering":
            raise AerisError(ErrorCode.TASK_MISMATCH, "no ensembles for clustering")

    def run(self, inp: BuildEnsembleInput, ctx: ToolContext) -> EnsembleOut:
        from aeris.tools.taskdata import build_task_data, make_payload
        from aeris.train.ensemble import build, oof_correlation

        task = ctx.require_task()
        ids = list(dict.fromkeys(inp.trial_ids))
        data = build_task_data(make_payload(ctx))
        oofs = [_load_oof(ctx, t, task.task_type) for t in ids]
        t0 = time.time()
        fit = build(inp.method, oofs, data.y, data.folds, task.task_type, task.primary_metric,
                    len(task.classes) if task.classes else None, data.pos_index, seed=ctx.seed)
        corr = [[round(oof_correlation(a, b), 4) for b in oofs] for a in oofs]
        members = [{"trial_id": t, "weight": round(w, 4), "family": ctx.project.trial(t).family}
                   for t, w in zip(ids, fit.weights, strict=True)]
        tid = new_id("tr")
        tdir = ctx.project.paths.trials / tid
        tdir.mkdir(parents=True, exist_ok=True)
        frame = {"pred": fit.oof_pred}
        if fit.oof_proba is not None:
            for j in range(fit.oof_proba.shape[1]):
                frame[f"p{j}"] = fit.oof_proba[:, j]
        pd.DataFrame(frame).to_parquet(tdir / "oof.parquet")
        fit_time = sum((ctx.project.trial(t).fit_time_s or 0) for t in ids) + (time.time() - t0)
        res = {"status": "ok", "cv_scores": fit.cv_scores, "train_scores": {}, "fit_time_s": round(fit_time, 3),
               "predict_time_ms_per_1k": sum((ctx.project.trial(t).extra_json or {}).get("predict_time_ms_per_1k", 0)
                                             for t in ids), "flags": [], "oof_path": str(tdir / "oof.parquet")}
        params = {"method": inp.method, "members": members, "meta": fit.meta}
        out = record_trial(ctx, res, "ensemble", params, None, "ensemble", ids[0], inp.rationale, trial_id=tid,
                           extra={"members": members, "method": inp.method})
        return EnsembleOut(**out.model_dump(), members=members, oof_correlations=corr)

    def summarize(self, out: EnsembleOut) -> str:
        return _trial_summary(out) + " members=" + ", ".join(f"{m['family']}:{m['weight']}" for m in out.members)


# ------------------------------------------------------------------------ cluster_search
class ClusterSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pipeline_id: str | None = None
    algorithms: list[Literal["kmeans", "minibatch_kmeans", "gmm", "agglomerative", "spectral", "dbscan", "hdbscan",
                             "birch"]] = Field(default_factory=lambda: ["kmeans", "gmm", "agglomerative", "hdbscan"])  # type: ignore[arg-type]
    k_range: list[int] | None = Field(None, description="e.g. [2,3,...,10]; None = n_clusters if fixed else 2..10")
    dim_reduce: Literal["none", "pca", "umap"] = "none"
    feature_scaling: Literal["both", "scaled", "raw"] = "both"
    rationale: str


class ClusterSearchOutput(BaseModel):
    results: list[dict]
    recommended_trial_id: str
    recommendation_reason: str
    plot_ids: list[str]


class ClusterSearch(Tool):
    name = "cluster_search"
    group = "model"
    description = ("Clustering search over algorithms x k (x scaled/raw features): silhouette, Davies-Bouldin, "
                   "Calinski-Harabasz, BIC (GMM), bootstrap stability ARI; recommends by composite score. An "
                   "evaluation_only_label (if set) is reported as ARI/NMI but never used for selection.")
    Input = ClusterSearchInput
    Output = ClusterSearchOutput
    allowed_phases = PH_TRAIN
    side_effects = "new_trial"
    execution = "worker"

    def validate(self, inp: ClusterSearchInput, ctx: ToolContext) -> None:
        task = ctx.require_task()
        if task.task_type != "clustering":
            raise AerisError(ErrorCode.TASK_MISMATCH, "cluster_search requires a clustering task")
        _pipeline_steps(ctx, inp.pipeline_id)
        for k in inp.k_range or []:
            if not 2 <= k <= 50:
                raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "k must be in 2..50")

    def run(self, inp: ClusterSearchInput, ctx: ToolContext) -> ClusterSearchOutput:
        from aeris.data.plots import render

        task = ctx.require_task()
        pl_row, steps = _pipeline_steps(ctx, inp.pipeline_id)
        ds = ctx.require_dataset()
        prof, _ = ctx.project.profile(ds, None)
        k_range = inp.k_range or ([task.n_clusters] if task.n_clusters else list(range(2, 11)))
        payload = {"dataset_path": ctx.project.dataset_row(ds).path, "task": task.model_dump(mode="json"),
                   "profile": prof.model_dump(mode="json"), "seed": ctx.seed, "steps": steps,
                   "algorithms": inp.algorithms, "k_range": k_range, "dim_reduce": inp.dim_reduce,
                   "scalings": {"both": [True, False], "scaled": [True], "raw": [False]}[inp.feature_scaling]}
        res = run_job(ctx, job_cluster, payload, "cluster_search")
        flat = []
        for variant, cands in res["results"].items():
            for c in cands:
                c["variant"] = variant
                flat.append(c)
        if task.n_clusters:
            fixed = [c for c in flat if c["k"] == task.n_clusters]
            flat = fixed or flat  # user fixed k: only candidates with that k compete
        if not flat:
            raise AerisError(ErrorCode.TRAINING_FAILED, "no clustering produced >=2 clusters",
                           hint="try other algorithms or k_range")
        from aeris.train.clustering import _rank

        r_sil = _rank([c["scores"].get("silhouette") for c in flat], True)
        r_db = _rank([c["scores"].get("davies_bouldin") for c in flat], False)
        r_st = _rank([c["stability_ari"] for c in flat], True)
        rows = []
        best_i, best_val = 0, -1.0
        for i, c in enumerate(flat):
            comp = float(0.5 * r_sil[i] + 0.25 * r_db[i] + 0.25 * r_st[i])
            c["composite"] = comp
            if comp > best_val:
                best_i, best_val = i, comp
        for c in flat:
            tid = new_id("tr")
            sc = {k: {"mean": v, "std": 0.0, "per_fold": [v]} for k, v in c["scores"].items() if v is not None}
            sc["stability_ari"] = {"mean": c["stability_ari"], "std": 0.0, "per_fold": [c["stability_ari"]]}
            params = {"algorithm": c["algorithm"], "k": c["k"], "variant": c["variant"], **c["params"]}
            tdir = ctx.project.paths.trials / tid
            tdir.mkdir(parents=True, exist_ok=True)
            pd.DataFrame({"label": c["labels"]}).to_parquet(tdir / "labels.parquet")
            row = dbm.Trial(id=tid, project_id=ctx.project.id, run_id=ctx.run_id, split_id=ctx.state.split_id,
                            pipeline_id=pl_row.id, pipeline_version=pl_row.version, family=f"cluster:{c['algorithm']}",
                            params_json=params, operator="draft", status="ok", primary_metric=task.primary_metric,
                            cv_mean=c["scores"].get(task.primary_metric) if task.primary_metric != "ari" else c["scores"].get("ari"),
                            cv_std=0.0, cv_json=sc, flags_json=[],
                            extra_json={"composite": c["composite"], "bic": c["bic"], "sizes": c["sizes"],
                                        "variant": c["variant"]}, rationale=inp.rationale)
            ctx.project.save_trial(row)
            ctx.state.used.trials += 1
            node = SearchNode(trial_id=tid, parent_trial_id=None, operator="draft", family=f"cluster:{c['algorithm']}",
                              pipeline_id=pl_row.id, pipeline_version=pl_row.version, status="ok",
                              cv_mean=c["composite"], cv_std=0.0, params=params)
            ctx.state.search_tree.append(node)
            rows.append({"trial_id": tid, "algorithm": c["algorithm"], "variant": c["variant"], "k": c["k"],
                         "silhouette": c["scores"].get("silhouette"), "davies_bouldin": c["scores"].get("davies_bouldin"),
                         "calinski_harabasz": c["scores"].get("calinski_harabasz"), "bic": c["bic"],
                         "stability_ari": c["stability_ari"], "noise_pct": c["scores"].get("noise_pct"),
                         "composite": round(c["composite"], 4), "sizes": c["sizes"],
                         "external": {"ari": c["scores"].get("ari"), "nmi": c["scores"].get("nmi")}
                         if c["scores"].get("ari") is not None else None})
        best = rows[best_i]
        gmm = [r for r in rows if r["algorithm"] == "gmm" and r["bic"] is not None]
        sil_best = max(rows, key=lambda r: r["silhouette"] or -1)
        reason = (f"highest composite (0.5·rank silhouette + 0.25·rank(−DB) + 0.25·rank stability): {best['algorithm']} "
                  f"k={best['k']} on {best['variant']} features (silhouette={best['silhouette']:.3f}, "
                  f"stability={best['stability_ari']:.3f}). Silhouette alone prefers k={sil_best['k']}")
        if gmm:
            bg = min(gmm, key=lambda r: r["bic"])
            reason += f"; GMM BIC prefers k={bg['k']} ({bg['variant']})"
        reason += ". Internal indices measure geometric separation and may disagree with a domain 'ground truth'."
        ctx.state.best_trial_id = best["trial_id"]
        ctx.state.clustering_result = {"recommended": best, "reason": reason}
        # plots: k-vs-metric curves and 2D embedding colored by recommended clusters
        plot_ids = []
        try:
            import matplotlib.pyplot as plt

            from aeris.data.plots import save_matplotlib

            fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
            for (algo, var), grp in pd.DataFrame(rows).groupby(["algorithm", "variant"]):
                g = grp.sort_values("k")
                if len(g) > 1:
                    axes[0].plot(g["k"], g["silhouette"], "o-", label=f"{algo}/{var}")
                    axes[1].plot(g["k"], g["stability_ari"], "o-", label=f"{algo}/{var}")
            axes[0].set_title("Silhouette vs k")
            axes[1].set_title("Bootstrap stability (ARI) vs k")
            for a in axes:
                a.set_xlabel("k")
                a.legend(fontsize=6)
            pid = new_id("pt")
            png = ctx.project.paths.plots / f"{pid}.png"
            save_matplotlib(fig, png)
            ctx.project.add_artifact("plot", png, mime="image/png", run_id=ctx.run_id, artifact_id=pid,
                                     meta={"kind": "cluster_metrics_vs_k", "caption": reason})
            plot_ids.append(pid)
            pdf = ctx.project.pandas(ds)
            labels = flat[best_i]["labels"]
            pid2 = new_id("pt")
            r = render("pca_2d", pdf.drop(columns=[c for c in [task.evaluation_only_label] if c]),
                       ctx.project.paths.plots, pid2, extra={"labels": labels})
            if r:
                ctx.project.add_artifact("plot", r.png_path, mime="image/png", run_id=ctx.run_id, artifact_id=pid2,
                                         meta={"kind": "pca_2d_clusters", "caption": "PCA colored by recommended clusters",
                                               "plotly_json_path": r.plotly_json_path})
                plot_ids.append(pid2)
        except Exception:
            pass
        ctx.emit("trial_scored", {"trial": {"trial_id": best["trial_id"], "family": f"cluster:{best['algorithm']}",
                                            "status": "ok", "cv_mean": best["composite"], "metric": "composite",
                                            "is_new_best": True}})
        rows.sort(key=lambda r: -r["composite"])
        return ClusterSearchOutput(results=rows, recommended_trial_id=best["trial_id"], recommendation_reason=reason,
                                   plot_ids=plot_ids)

    def summarize(self, out: ClusterSearchOutput) -> str:
        top = "; ".join(f"{r['algorithm']}/{r['variant']} k={r['k']} sil={r['silhouette']:.3f} stab={r['stability_ari']:.2f}"
                        + (f" ARI={r['external']['ari']:.3f}" if r.get("external") else "") for r in out.results[:5])
        return f"recommended {out.recommended_trial_id}: {out.recommendation_reason[:200]} | top: {top}"


TOOLS = [ListModels(), TrainCandidate(), TuneCandidate(), BuildEnsemble(), ClusterSearch()]
