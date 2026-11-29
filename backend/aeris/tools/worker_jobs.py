"""Top-level (picklable) job functions executed in worker processes (docs/02 §3)."""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np

warnings.filterwarnings("ignore")


def _steps(payload) -> list:
    from aeris.prep.steps import PrepStep

    return [PrepStep.model_validate(s) for s in payload["steps"]]


def _save_oof(res, trial_dir: str) -> str | None:
    if res.oof_pred is None:
        return None
    import pandas as pd

    d = Path(trial_dir)
    d.mkdir(parents=True, exist_ok=True)
    frame = {"pred": res.oof_pred}
    if res.oof_proba is not None:
        for j in range(res.oof_proba.shape[1]):
            frame[f"p{j}"] = res.oof_proba[:, j]
    p = d / "oof.parquet"
    pd.DataFrame(frame).to_parquet(p)
    return str(p)


def _cv_dict(res) -> dict:
    return {"status": res.status, "cv_scores": res.cv_scores, "train_scores": res.train_scores,
            "fit_time_s": res.fit_time_s, "predict_time_ms_per_1k": res.predict_time_ms_per_1k,
            "n_features_used": res.n_features_used, "flags": res.flags, "params_used": _jsonable(res.params_used),
            "auto_inserted": res.auto_inserted, "warnings": res.warnings, "error": res.error,
            "best_iterations": res.best_iterations}


def _jsonable(d: dict) -> dict:
    out = {}
    for k, v in (d or {}).items():
        if isinstance(v, np.generic):
            v = v.item()
        out[k] = v if isinstance(v, int | float | str | bool) or v is None else str(v)
    return out


def job_train_cv(payload: dict, rep) -> dict:
    from aeris.tools.taskdata import build_task_data
    from aeris.train.cv_runner import run_cv

    data = build_task_data(payload)
    res = run_cv(_steps(payload), payload["family"], payload["params"], data, timeout_s=payload.get("timeout_s"),
                 progress=rep.progress, cancel=rep.cancelled, max_features=payload.get("max_features", 5000))
    out = _cv_dict(res)
    out["oof_path"] = _save_oof(res, payload["trial_dir"]) if res.status == "ok" else None
    return out


def job_tune(payload: dict, rep) -> dict:
    from aeris.models.registry import ParamSpace
    from aeris.tools.taskdata import build_task_data
    from aeris.train.hpo import tune

    data = build_task_data(payload)
    space = [ParamSpace.model_validate(s) for s in payload["space"]] if payload.get("space") else None
    trials_out: list[dict] = []

    def on_trial(t):
        d = _cv_dict(t.result)
        d["params"] = _jsonable(t.params)
        d["number"] = t.number
        d["state"] = t.state
        if t.state == "ok":
            d["oof_path"] = _save_oof(t.result, os.path.join(payload["study_dir"], f"t{t.number}"))
        trials_out.append(d)
        rep.event("hpo_trial", number=t.number, state=t.state,
                  score=(t.result.cv_scores.get(data.primary_metric) or {}).get("mean"))

    res = tune(_steps(payload), payload["family"], data, space, payload["n_trials"], payload["timeout_s"],
               pruner=payload.get("pruner", "median"), warm_start_params=payload.get("warm_start_params"),
               storage_path=os.path.join(payload["study_dir"], "optuna.db"), progress=rep.progress,
               cancel=rep.cancelled, trial_timeout_s=payload.get("trial_timeout_s"), on_trial=on_trial)
    return {"trials": trials_out, "best_index": res.best_index, "importance": res.importance,
            "history": res.history, "n_pruned": res.n_pruned}


def job_cluster(payload: dict, rep) -> dict:

    from aeris.core.state import TaskSpec
    from aeris.data.io import read_dataset, to_pandas
    from aeris.data.profile import DatasetProfile
    from aeris.prep.compiler import FamilyTraits, compile_pipeline, strip_samplers
    from aeris.tools.taskdata import column_info, feature_columns
    from aeris.train.clustering import search

    task = TaskSpec.model_validate(payload["task"])
    pdf = to_pandas(read_dataset(payload["dataset_path"]))
    prof = DatasetProfile.model_validate(payload["profile"])
    feats = feature_columns(task, list(pdf.columns))
    info = column_info(prof, pdf, feats)
    results = {}
    true = None
    if task.evaluation_only_label and task.evaluation_only_label in pdf.columns:
        true = pdf[task.evaluation_only_label].astype(str).to_numpy()
    variants = payload["scalings"]
    for vi, scaled in enumerate(variants):
        traits = FamilyTraits("linear_nn_distance" if scaled else "trees", handles_missing=False, needs_scaling=scaled)
        cp = compile_pipeline(_steps(payload), info, traits, "clustering", seed=payload["seed"])
        prep = strip_samplers(cp.pipeline)
        X = np.asarray(prep.fit_transform(pdf[feats]), dtype=float)
        if payload.get("dim_reduce") == "pca" and X.shape[1] > 2:
            from sklearn.decomposition import PCA

            X = PCA(n_components=0.95, random_state=payload["seed"]).fit_transform(X)
        elif payload.get("dim_reduce") == "umap" and X.shape[1] > 2:
            import umap

            X = umap.UMAP(n_components=min(10, X.shape[1]), random_state=payload["seed"]).fit_transform(X)
        rep.progress((vi + 0.5) / len(variants), f"searching {'scaled' if scaled else 'raw'} features")
        cands = search(X, payload["algorithms"], payload["k_range"], seed=payload["seed"], true_labels=true)
        results["scaled" if scaled else "raw"] = [
            {"algorithm": c.algorithm, "params": c.params, "k": c.k, "scores": c.scores, "bic": c.bic,
             "stability_ari": c.stability_ari, "labels": c.labels.tolist(),
             "sizes": np.bincount(c.labels[c.labels >= 0]).tolist() if (c.labels >= 0).any() else []}
            for c in cands]
    return {"results": results, "n_rows": len(pdf), "feature_columns": feats}


def job_explain(payload: dict, rep) -> dict:
    from aeris.eval.explain import permutation_importance_cv, shap_importance
    from aeris.prep.compiler import strip_samplers
    from aeris.tools.taskdata import build_task_data
    from aeris.train.cv_runner import make_model_pipeline

    data = build_task_data(payload)
    steps = _steps(payload)
    out: dict[str, Any] = {"notes": []}
    scoring = _sk_scoring(data.primary_metric, data.task)

    def factory():
        return make_model_pipeline(steps, data, payload["family"], payload["params"], len(data.y))[0]

    if payload["method"] in ("permutation", "both"):
        rep.progress(0.1, "permutation importance")
        imp = permutation_importance_cv(factory, data.X, data.y, data.folds, scoring, seed=data.seed)
        out["permutation"] = imp.to_dict(orient="records")
    if payload["method"] in ("shap", "both"):
        rep.progress(0.6, "SHAP")
        pipe = factory()
        pipe.fit(data.X, data.y)
        inf = strip_samplers(pipe)
        imp2, plots, notes = shap_importance(inf, data.X, data.task, Path(payload["plot_dir"]), payload["stem"],
                                             max_samples=payload.get("max_samples", 500), seed=data.seed)
        out["shap"] = imp2.to_dict(orient="records") if imp2 is not None else None
        out["plots"] = [p.model_dump() for p in plots]
        out["notes"] += notes
    return out


def _sk_scoring(metric: str, task: str) -> str:
    return {"accuracy": "accuracy", "balanced_accuracy": "balanced_accuracy", "f1_macro": "f1_macro",
            "f1_weighted": "f1_weighted", "f1": "f1", "roc_auc": "roc_auc", "roc_auc_ovr": "roc_auc_ovr",
            "log_loss": "neg_log_loss", "pr_auc": "average_precision", "mcc": "matthews_corrcoef",
            "rmse": "neg_root_mean_squared_error", "mae": "neg_mean_absolute_error", "r2": "r2",
            "mape": "neg_mean_absolute_percentage_error", "rmsle": "neg_root_mean_squared_log_error"}.get(
        metric, "accuracy" if task != "regression" else "r2")


def job_fit_final(payload: dict, rep) -> dict:
    """Fit the final pipeline on the full training split, save joblib."""
    import joblib

    from aeris.prep.compiler import strip_samplers
    from aeris.tools.taskdata import build_task_data
    from aeris.train.cv_runner import make_model_pipeline

    data = build_task_data(payload)
    rep.progress(0.2, "fitting final model")
    pipe, cp, used = make_model_pipeline(_steps(payload), data, payload["family"], payload["params"], len(data.y))
    pipe.fit(data.X, data.y)
    inf = strip_samplers(pipe)
    path = Path(payload["model_dir"]) / "model.joblib"
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(inf, path)
    return {"path": str(path), "auto_inserted": cp.auto_inserted}
