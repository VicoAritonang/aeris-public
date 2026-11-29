"""Evaluation tools (docs/07 §7): diagnose_trial, compare_trials, explain_model, optimize_threshold, evaluate_holdout."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import AerisError, ErrorCode, Phase, metric_direction
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.ids import new_id
from aeris.tools.base import PH_EVAL, Tool, ToolContext, run_job
from aeris.tools.eda import PlotRef


def _oof(ctx: ToolContext, tid: str) -> tuple[np.ndarray, np.ndarray | None]:
    p = ctx.project.paths.trials / tid / "oof.parquet"
    if not p.exists():
        raise AerisError(ErrorCode.UNKNOWN_ID, f"trial {tid} has no OOF predictions")
    df = pd.read_parquet(p)
    cols = sorted([c for c in df.columns if c.startswith("p") and c[1:].isdigit()], key=lambda c: int(c[1:]))
    return df["pred"].to_numpy(), (df[cols].to_numpy(dtype=float) if cols else None)


def _register_plot(ctx: ToolContext, r, pid: str) -> PlotRef:
    ctx.project.add_artifact("plot", r.png_path, mime="image/png", run_id=ctx.run_id, artifact_id=pid,
                             meta={"kind": r.kind, "caption": r.caption, "plotly_json_path": r.plotly_json_path})
    ctx.state.plot_ids.append(pid)
    return PlotRef(plot_id=pid, **r.model_dump())


# ------------------------------------------------------------------------ diagnose_trial
class DiagnoseTrialInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trial_id: str
    analyses: list[Literal["learning_curve", "confusion_matrix", "roc_pr", "calibration", "residuals", "per_class",
                           "error_slices", "validation_curve"]] | None = Field(None, description="None = all applicable")
    validation_param: str | None = None


class DiagnosisSummary(BaseModel):
    bias_variance: Literal["high_bias", "high_variance", "ok", "unknown"]
    calibration_ece: float | None
    worst_classes: list[dict]
    worst_slices: list[dict]
    learning_curve: dict | None
    suggestions: list[str]


class DiagnoseOutput(BaseModel):
    plots: list[PlotRef]
    summary: DiagnosisSummary


def job_learning_curve(payload: dict, rep) -> dict:
    from pathlib import Path

    from aeris.eval.diagnostics import learning_curve_plot
    from aeris.eval.metrics import predict_outputs, score
    from aeris.prep.steps import PrepStep
    from aeris.tools.taskdata import build_task_data
    from aeris.train.cv_runner import make_model_pipeline

    data = build_task_data(payload)
    steps = [PrepStep.model_validate(s) for s in payload["steps"]]

    def factory():
        return make_model_pipeline(steps, data, payload["family"], payload["params"], len(data.y))[0]

    def scorer(pipe, X, y):
        pred, proba = predict_outputs(pipe, X, data.task, len(data.classes) if data.classes else None)
        return score(data.primary_metric, y, pred, proba, data.task, len(data.classes) if data.classes else None,
                     data.pos_index)

    r, info = learning_curve_plot(factory, data.X, data.y, data.folds, scorer, Path(payload["plot_dir"]),
                                  payload["stem"])
    out = {"plot": r.model_dump(), "info": info}
    if payload.get("validation_param"):
        vals = payload["validation_values"]
        res = []
        for v in vals:
            prm = {**payload["params"], payload["validation_param"]: v}
            scores = []
            for tr, va in data.folds[:3]:
                tr, va = np.asarray(tr), np.asarray(va)
                pipe = make_model_pipeline(steps, data, payload["family"], prm, len(tr))[0]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    pipe.fit(data.X.iloc[tr], data.y[tr])
                scores.append(scorer(pipe, data.X.iloc[va], data.y[va]))
            res.append({"value": v, "score": float(np.nanmean(scores))})
        out["validation_curve"] = res  # type: ignore[assignment]
    return out


class DiagnoseTrial(Tool):
    name = "diagnose_trial"
    group = "eval"
    description = ("Diagnose a trial from its out-of-fold predictions (confusion matrix, ROC/PR, calibration/ECE, "
                   "residuals, per-class metrics, worst error slices) plus learning/validation curves. Returns a "
                   "bias/variance verdict and concrete suggestions.")
    Input = DiagnoseTrialInput
    Output = DiagnoseOutput
    allowed_phases = PH_EVAL
    side_effects = "new_artifact"

    def validate(self, inp: DiagnoseTrialInput, ctx: ToolContext) -> None:
        t = ctx.project.trial(inp.trial_id)
        if t.status != "ok":
            raise AerisError(ErrorCode.UNKNOWN_ID, f"trial {inp.trial_id} is not ok ({t.status})")
        if t.family.startswith("cluster:"):
            raise AerisError(ErrorCode.TASK_MISMATCH, "diagnose_trial is for supervised trials")

    def run(self, inp: DiagnoseTrialInput, ctx: ToolContext) -> DiagnoseOutput:
        from aeris.eval import diagnostics as D
        from aeris.tools.fitting import train_frame, trial_steps
        from aeris.tools.taskdata import make_payload

        task = ctx.require_task()
        trial = ctx.project.trial(inp.trial_id)
        X, y = train_frame(ctx)
        pred, proba = _oof(ctx, inp.trial_id)
        clf = task.task_type in ("binary", "multiclass")
        default = (["confusion_matrix", "roc_pr", "calibration", "per_class", "error_slices", "learning_curve"] if clf
                   else ["residuals", "error_slices", "learning_curve"])
        analyses = inp.analyses or default
        plots: list[PlotRef] = []
        out_dir = ctx.project.paths.plots
        ece = None
        worst_classes: list[dict] = []
        worst_slices: list[dict] = []
        lc = None
        suggestions: list[str] = []
        if clf and "confusion_matrix" in analyses:
            pid = new_id("pt")
            plots.append(_register_plot(ctx, D.confusion_plot(y, pred.astype(int), task.classes, out_dir, pid), pid))
        if clf and "roc_pr" in analyses and proba is not None:
            pid = new_id("pt")
            plots.append(_register_plot(ctx, D.roc_pr_plot(y, proba, task.classes, out_dir, pid,
                                                           pos_index=_pos(task)), pid))
        if clf and "calibration" in analyses and proba is not None:
            pid = new_id("pt")
            plots.append(_register_plot(ctx, D.calibration_plot(y, proba, out_dir, pid), pid))
            ece = D.expected_calibration_error(y, proba)
            if ece > 0.05:
                suggestions.append(f"ECE={ece:.3f} > 0.05: try calibration=isotonic/sigmoid if probabilities matter")
        if clf and "per_class" in analyses:
            rep = D.per_class_report(y, pred.astype(int), task.classes)
            worst_classes = sorted(rep, key=lambda r: r["f1"])[:3]
        if not clf and "residuals" in analyses:
            pid = new_id("pt")
            plots.append(_register_plot(ctx, D.residual_plot(y.astype(float), pred.astype(float), out_dir, pid), pid))
        if "error_slices" in analyses:
            err = (pred.astype(int) != y).astype(float) if clf else np.abs(pred.astype(float) - y.astype(float))
            base = float(err.mean())
            for c in X.columns[:30]:
                s = X[c]
                if pd.api.types.is_numeric_dtype(s) and s.nunique() > 10:
                    try:
                        g = pd.qcut(s, 4, duplicates="drop").astype(str)
                    except ValueError:
                        continue
                else:
                    g = s.astype(str)
                dfe = pd.DataFrame({"g": g.values, "e": err}).groupby("g")["e"].agg(["mean", "count"])
                dfe = dfe[dfe["count"] >= max(5, len(y) // 50)]
                for lvl, r in dfe.iterrows():
                    if r["mean"] > 1.5 * base and r["mean"] > 0:
                        worst_slices.append({"feature": c, "slice": str(lvl), "error": round(float(r["mean"]), 4),
                                             "baseline_error": round(base, 4), "n": int(r["count"])})
            worst_slices = sorted(worst_slices, key=lambda w: -w["error"])[:5]
        if "learning_curve" in analyses or "validation_curve" in analyses:
            spec_space = None
            vals = None
            if inp.validation_param:
                from aeris.models.registry import get_spec

                sp = next((p for p in get_spec(trial.family).params if p.name == inp.validation_param), None)
                if sp is None:
                    raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown param {inp.validation_param}")
                cur = (trial.params_json or {}).get(sp.name, sp.default)
                if isinstance(cur, int | float) and not isinstance(cur, bool):
                    vals = sorted({cur * f for f in (0.25, 0.5, 1, 2, 4)})
                    if sp.type in ("int", "int_or_none"):
                        vals = sorted({max(1, int(round(v))) for v in vals})
                    if sp.low is not None:
                        vals = [v for v in vals if v >= sp.low]
                    if sp.high is not None:
                        vals = [v for v in vals if v <= sp.high]
                spec_space = sp
            pid = new_id("pt")
            payload = make_payload(ctx, {"steps": trial_steps(ctx, trial), "family": trial.family,
                                         "params": trial.params_json or {}, "plot_dir": str(out_dir), "stem": pid,
                                         "validation_param": inp.validation_param if vals else None,
                                         "validation_values": vals})
            if trial.family != "ensemble":
                res = run_job(ctx, job_learning_curve, payload, "learning_curve")
                from aeris.data.plots import RenderedPlot

                plots.append(_register_plot(ctx, RenderedPlot.model_validate(res["plot"]), pid))
                lc = res["info"]
                if res.get("validation_curve"):
                    lc["validation_curve"] = {"param": spec_space.name if spec_space else None,
                                              "points": res["validation_curve"]}
        # verdict
        m = task.primary_metric
        d = metric_direction(m)
        trs = (trial.train_json or {}).get(m)
        cvm = trial.cv_mean
        bv: Literal["high_bias", "high_variance", "ok", "unknown"] = "unknown"
        if trs is not None and cvm is not None:
            gap = d * (trs - cvm)
            flags = trial.flags_json or []
            if "overfit" in flags or gap > 0.05:
                bv = "high_variance"
                suggestions.append("high variance: stronger regularization, smaller model (fewer leaves / depth), "
                                   "more min_child_samples, feature selection, or more data")
            elif ctx.state.dummy_score is not None and d * (cvm - ctx.state.dummy_score) < 0.05:
                bv = "high_bias"
                suggestions.append("high bias: increase capacity (GBDT/DL), add interactions, revisit features")
            else:
                bv = "ok"
        if lc and lc.get("last_slope") is not None and d * lc["last_slope"] > 0.01:
            suggestions.append("validation score still rising with more data: more data would help")
        if worst_slices:
            w = worst_slices[0]
            suggestions.append(f"errors concentrate in {w['feature']}={w['slice']} ({w['error']} vs {w['baseline_error']})")
        return DiagnoseOutput(plots=plots, summary=DiagnosisSummary(bias_variance=bv, calibration_ece=ece,
                                                                    worst_classes=worst_classes,
                                                                    worst_slices=worst_slices, learning_curve=lc,
                                                                    suggestions=suggestions))

    def summarize(self, out: DiagnoseOutput) -> str:
        s = out.summary
        return (f"{s.bias_variance}; ECE={s.calibration_ece}; worst classes="
                f"{[(w['class'], round(w['f1'], 3)) for w in s.worst_classes]}; suggestions: {s.suggestions}")


def _pos(task) -> int:
    from aeris.tools.taskdata import pos_index

    return pos_index(task)


# ------------------------------------------------------------------------ compare_trials
class CompareTrialsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trial_ids: list[str]
    metric: str | None = None


class CompareTrialsOutput(BaseModel):
    metric: str
    ranking: list[dict]
    pairwise_vs_best: list[dict]
    friedman: dict


class CompareTrials(Tool):
    name = "compare_trials"
    group = "eval"
    description = ("Statistically compare trials on identical folds: corrected resampled t-test (Nadeau-Bengio) vs the "
                   "best, and Friedman/Nemenyi for 3+ trials. `meaningfully_better` = p<0.05 and delta >= min_delta.")
    Input = CompareTrialsInput
    Output = CompareTrialsOutput
    allowed_phases = PH_EVAL

    def validate(self, inp: CompareTrialsInput, ctx: ToolContext) -> None:
        if len(set(inp.trial_ids)) < 2:
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "need at least 2 trials")
        splits = {ctx.project.trial(t).split_id for t in inp.trial_ids}
        if len(splits) > 1:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "trials use different splits (folds not comparable)")

    def run(self, inp: CompareTrialsInput, ctx: ToolContext) -> CompareTrialsOutput:
        from aeris.eval.stats import corrected_resampled_ttest, friedman_nemenyi

        task = ctx.require_task()
        m = inp.metric or task.primary_metric
        d = metric_direction(m)
        rows: list[dict[str, Any]] = []
        for t in dict.fromkeys(inp.trial_ids):
            tr = ctx.project.trial(t)
            cv = (tr.cv_json or {}).get(m) or {}
            rows.append({"trial_id": t, "family": tr.family, "mean": cv.get("mean"), "std": cv.get("std"),
                         "per_fold": cv.get("per_fold") or []})
        rows = [r for r in rows if r["mean"] is not None]
        rows.sort(key=lambda r: -d * r["mean"])
        n_train, n_test = 100, 25
        if ctx.state.split_id:
            _, folds = ctx.project.split_train(ctx.state.split_id)
            if folds:
                n_train, n_test = len(folds[0][0]), len(folds[0][1])
        best = rows[0]
        pair = []
        min_delta = ctx.state.budgets.min_delta
        for r in rows[1:]:
            a = [x for x in best["per_fold"]]
            b = [x for x in r["per_fold"]]
            n = min(len(a), len(b))
            tstat, p = corrected_resampled_ttest([v if v is not None else np.nan for v in a[:n]],
                                                 [v if v is not None else np.nan for v in b[:n]], n_train, n_test)
            delta = d * (best["mean"] - r["mean"])
            pair.append({"best": best["trial_id"], "other": r["trial_id"], "delta": round(delta, 6),
                         "t": round(tstat, 4) if np.isfinite(tstat) else None, "p_value": round(p, 6),
                         "meaningfully_better": bool(p < 0.05 and delta >= min_delta)})
        fr = friedman_nemenyi({r["trial_id"]: [v if v is not None else np.nan for v in r["per_fold"]] for r in rows},
                              higher_better=d > 0)
        for r in rows:
            r.pop("per_fold", None)
        return CompareTrialsOutput(metric=m, ranking=rows, pairwise_vs_best=pair, friedman=fr)

    def summarize(self, out: CompareTrialsOutput) -> str:
        top = ", ".join(f"{r['family']}({r['trial_id'][-6:]})={r['mean']:.4f}" for r in out.ranking[:5])
        sig = [p for p in out.pairwise_vs_best if p["meaningfully_better"]]
        tied = [p["other"][-6:] for p in out.pairwise_vs_best if not p["meaningfully_better"]]
        return f"{out.metric}: {top}; best significantly better than {len(sig)}; statistically tied with {tied}"


# ------------------------------------------------------------------------ explain_model
class ExplainModelInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trial_id: str
    method: Literal["permutation", "shap", "both"] = "both"
    max_samples: int = 500


class ExplainOutput(BaseModel):
    global_importance: list[dict]
    shap_importance: list[dict] | None
    plot_ids: list[str]
    notes: list[str]


class ExplainModel(Tool):
    name = "explain_model"
    group = "eval"
    description = ("Global feature importance: permutation importance on CV validation folds (model-agnostic, raw "
                   "features) and SHAP on the transformed features of the refit model.")
    Input = ExplainModelInput
    Output = ExplainOutput
    allowed_phases = PH_EVAL
    side_effects = "new_artifact"
    execution = "worker"

    def validate(self, inp: ExplainModelInput, ctx: ToolContext) -> None:
        t = ctx.project.trial(inp.trial_id)
        if t.status != "ok" or t.family == "ensemble" or t.family.startswith("cluster:"):
            raise AerisError(ErrorCode.TASK_MISMATCH, "explain_model needs an OK single-model supervised trial",
                           hint="explain an ensemble member instead")

    def run(self, inp: ExplainModelInput, ctx: ToolContext) -> ExplainOutput:
        from aeris.data.plots import RenderedPlot
        from aeris.tools.fitting import trial_steps
        from aeris.tools.taskdata import make_payload
        from aeris.tools.worker_jobs import job_explain

        trial = ctx.project.trial(inp.trial_id)
        stem = new_id("pt")
        payload = make_payload(ctx, {"steps": trial_steps(ctx, trial), "family": trial.family,
                                     "params": trial.params_json or {}, "method": inp.method,
                                     "plot_dir": str(ctx.project.paths.plots), "stem": stem,
                                     "max_samples": inp.max_samples})
        res = run_job(ctx, job_explain, payload, "explain_model")
        pids = []
        for i, p in enumerate(res.get("plots") or []):
            pid = f"{stem}{i}" if i else stem
            _register_plot(ctx, RenderedPlot.model_validate(p), pid)
            pids.append(pid)
        perm = [{k: (round(v, 6) if isinstance(v, float) else v) for k, v in r.items()} for r in res.get("permutation") or []]
        shp = res.get("shap")
        ctx.project.save_json_artifact("explanation", {"trial_id": inp.trial_id, "permutation": perm, "shap": shp},
                                       run_id=ctx.run_id)
        return ExplainOutput(global_importance=perm, shap_importance=shp, plot_ids=pids, notes=res.get("notes") or [])

    def summarize(self, out: ExplainOutput) -> str:
        top = ", ".join(f"{r['feature']}={r['importance']:.4f}" for r in out.global_importance[:6])
        return f"permutation importance: {top}"


# ------------------------------------------------------------------------ optimize_threshold
class OptimizeThresholdInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    trial_id: str
    objective: Literal["f1", "youden_j", "cost"] = "f1"
    cost_fp: float | None = None
    cost_fn: float | None = None


class OptimizeThresholdOutput(BaseModel):
    threshold: float
    oof_scores_at_threshold: dict[str, float]
    default_threshold_scores: dict[str, float]
    plot_id: str | None


class OptimizeThreshold(Tool):
    name = "optimize_threshold"
    group = "eval"
    description = "Binary only: choose a decision threshold on OOF probabilities (F1, Youden J, or cost-based)."
    Input = OptimizeThresholdInput
    Output = OptimizeThresholdOutput
    allowed_phases = {Phase.REFINE, Phase.FINALIZE, Phase.SEARCH}

    def validate(self, inp: OptimizeThresholdInput, ctx: ToolContext) -> None:
        if ctx.require_task().task_type != "binary":
            raise AerisError(ErrorCode.TASK_MISMATCH, "threshold optimization is for binary tasks")
        if inp.objective == "cost" and (inp.cost_fp is None or inp.cost_fn is None):
            raise AerisError(ErrorCode.SCHEMA_INVALID, "cost objective needs cost_fp and cost_fn", hint="ask_user for costs")

    def run(self, inp: OptimizeThresholdInput, ctx: ToolContext) -> OptimizeThresholdOutput:
        from sklearn import metrics as M

        from aeris.tools.fitting import train_frame

        task = ctx.require_task()
        pos = _pos(task)
        _, y = train_frame(ctx)
        _, proba = _oof(ctx, inp.trial_id)
        if proba is None:
            raise AerisError(ErrorCode.TASK_MISMATCH, "trial has no probabilities")
        p = proba[:, pos]
        yt = (y == pos).astype(int)
        grid = np.unique(np.quantile(p, np.linspace(0.01, 0.99, 197)))

        def obj(t):
            pr = (p >= t).astype(int)
            if inp.objective == "f1":
                return M.f1_score(yt, pr, zero_division=0)
            if inp.objective == "youden_j":
                tn, fp, fn, tp = M.confusion_matrix(yt, pr, labels=[0, 1]).ravel()
                return tp / max(1, tp + fn) + tn / max(1, tn + fp) - 1
            tn, fp, fn, tp = M.confusion_matrix(yt, pr, labels=[0, 1]).ravel()
            return -(fp * inp.cost_fp + fn * inp.cost_fn)  # type: ignore[operator]

        vals = [obj(t) for t in grid]
        best = float(grid[int(np.argmax(vals))])

        def scores(t):
            pr = (p >= t).astype(int)
            return {"f1": float(M.f1_score(yt, pr, zero_division=0)), "precision": float(M.precision_score(yt, pr, zero_division=0)),
                    "recall": float(M.recall_score(yt, pr, zero_division=0)), "accuracy": float(M.accuracy_score(yt, pr))}

        with session_scope(ctx.project.db_path) as s:
            row = s.get(dbm.Trial, inp.trial_id)
            if row:
                row.extra_json = {**(row.extra_json or {}), "threshold": best}
                s.add(row)
        return OptimizeThresholdOutput(threshold=best, oof_scores_at_threshold=scores(best),
                                       default_threshold_scores=scores(0.5), plot_id=None)

    def summarize(self, out: OptimizeThresholdOutput) -> str:
        return f"threshold={out.threshold:.4f}: {out.oof_scores_at_threshold} (at 0.5: {out.default_threshold_scores})"


# ------------------------------------------------------------------------ evaluate_holdout
class EvaluateHoldoutInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_version_id: str | None = Field(None, description="defaults to the run's finalized model")


class HoldoutReport(BaseModel):
    scores: dict[str, float | None]
    ci95: dict[str, list[float | None]]
    cv_scores: dict[str, float | None]
    cv_vs_holdout_gap: dict[str, float | None]
    gap_tolerance: float | None
    gap_ok: bool | None
    n_holdout: int
    plots: list[PlotRef]
    already_evaluated: bool
    extra: dict = Field(default_factory=dict)


class EvaluateHoldout(Tool):
    name = "evaluate_holdout"
    group = "eval"
    description = ("SINGLE USE per run: open the sealed holdout for the finalized model version and report scores "
                   "with bootstrap 95% CIs plus the CV-vs-holdout gap check. Only allowed in FINALIZE.")
    Input = EvaluateHoldoutInput
    Output = HoldoutReport
    allowed_phases = {Phase.FINALIZE}
    side_effects = "state"

    def validate(self, inp: EvaluateHoldoutInput, ctx: ToolContext) -> None:
        mv = inp.model_version_id or ctx.state.final_model_version_id
        if not mv:
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no finalized model", hint="call finalize_model first")
        row = ctx.project.model_version(mv)
        if ctx.state.holdout_opened and ctx.state.holdout_report and row.id != ctx.state.final_model_version_id:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "holdout was already used for another model in this run",
                           retryable=False)

    def run(self, inp: EvaluateHoldoutInput, ctx: ToolContext) -> HoldoutReport:
        import joblib

        from aeris.eval import diagnostics as D
        from aeris.eval.metrics import all_metrics_for, predict_outputs, score_all
        from aeris.eval.stats import bootstrap_metric_cis
        from aeris.tools.taskdata import encode_target, feature_columns

        if ctx.state.holdout_opened and ctx.state.holdout_report:
            return HoldoutReport.model_validate({**ctx.state.holdout_report, "already_evaluated": True})
        task = ctx.require_task()
        mv = ctx.project.model_version(inp.model_version_id or ctx.state.final_model_version_id)  # type: ignore[arg-type]
        model = joblib.load((mv.paths_json or {})["joblib"])
        trial = ctx.project.trial(mv.trial_id)
        if task.task_type == "clustering":
            raise AerisError(ErrorCode.TASK_MISMATCH, "clustering has no holdout; stability is reported instead")
        split = ctx.project.split_row(ctx.state.split_id)  # type: ignore[arg-type]
        ho_idx = ctx.project._split_holdout(split.id)  # guarded access (only here)
        ctx.state.holdout_opened = True
        pdf = ctx.project.pandas(split.dataset_version_id).iloc[ho_idx].reset_index(drop=True)
        feats = feature_columns(task, list(pdf.columns))
        X = pdf[feats]
        y, _ = encode_target(task, pdf[task.target])  # type: ignore[index]
        n_classes = len(task.classes) if task.classes else None
        pred, proba = predict_outputs(model, X, task.task_type, n_classes)
        thr = (mv.signature_json or {}).get("threshold")
        pos = _pos(task)
        if thr is not None and proba is not None and task.task_type == "binary":
            pred = np.where(proba[:, pos] >= thr, pos, 1 - pos)
        metrics = sorted(set(all_metrics_for(task.task_type)) | {task.primary_metric})
        sc = score_all(metrics, y, pred, proba, task.task_type, n_classes, pos)
        ci_metrics = list(dict.fromkeys(
            [task.primary_metric, *[x for x in task.secondary_metrics if x != task.primary_metric]][:4]))
        strat = y if task.task_type != "regression" else None
        ci = {m: list(v) for m, v in bootstrap_metric_cis(ci_metrics, y, pred, proba, task.task_type, n_classes, pos,
                                                          n_boot=1000, seed=ctx.seed, stratify=strat).items()}
        cv = {m: ((trial.cv_json or {}).get(m) or {}).get("mean") for m in metrics}
        gap = {m: (None if cv.get(m) is None or sc.get(m) is None or not np.isfinite(sc[m]) else round(cv[m] - sc[m], 6))  # type: ignore[operator]
               for m in metrics}
        std = ((trial.cv_json or {}).get(task.primary_metric) or {}).get("std") or 0.0
        tol = max(2 * std, 0.03)
        g = gap.get(task.primary_metric)
        gap_ok = None if g is None else abs(g) <= tol
        plots: list[PlotRef] = []
        out_dir = ctx.project.paths.plots
        try:
            if task.task_type in ("binary", "multiclass"):
                pid = new_id("pt")
                plots.append(_register_plot(ctx, D.confusion_plot(y, pred, task.classes, out_dir, pid), pid))
                if proba is not None:
                    pid = new_id("pt")
                    plots.append(_register_plot(ctx, D.roc_pr_plot(y, proba, task.classes, out_dir, pid, pos), pid))
                    pid = new_id("pt")
                    plots.append(_register_plot(ctx, D.calibration_plot(y, proba, out_dir, pid), pid))
            else:
                pid = new_id("pt")
                plots.append(_register_plot(ctx, D.residual_plot(y.astype(float), pred.astype(float), out_dir, pid), pid))
        except Exception:
            pass
        clean = {k: (None if v is None or not np.isfinite(v) else round(float(v), 6)) for k, v in sc.items()}
        extra = {}
        if task.task_type in ("binary", "multiclass"):
            extra["per_class"] = D.per_class_report(y, pred, task.classes)
        rep = HoldoutReport(scores=clean, ci95={k: [None if not np.isfinite(x) else round(x, 6) for x in v]
                                                for k, v in ci.items()},
                            cv_scores=cv, cv_vs_holdout_gap=gap, gap_tolerance=round(tol, 6), gap_ok=gap_ok,
                            n_holdout=len(y), plots=plots, already_evaluated=False, extra=extra)
        ctx.state.holdout_report = rep.model_dump(mode="json")
        with session_scope(ctx.project.db_path) as s:
            row = s.get(dbm.ModelVersion, mv.id)
            if row:
                row.holdout_json = ctx.state.holdout_report
                s.add(row)
        return rep

    def summarize(self, out: HoldoutReport) -> str:
        prim = next(iter(out.ci95), None)
        return (f"holdout n={out.n_holdout}: " + ", ".join(f"{k}={v}" for k, v in list(out.scores.items())[:5])
                + (f"; CI95[{prim}]={out.ci95.get(prim)}" if prim else "") + f"; gap_ok={out.gap_ok}")


TOOLS = [DiagnoseTrial(), CompareTrials(), ExplainModel(), OptimizeThreshold(), EvaluateHoldout()]
