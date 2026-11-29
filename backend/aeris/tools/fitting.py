"""Fit final inference models for trials (single, ensemble, clustering) and build model signatures."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from aeris.core.types import AerisError, ErrorCode
from aeris.prep.steps import PrepStep
from aeris.tools.base import ToolContext, run_job
from aeris.tools.taskdata import column_info, encode_target, feature_columns, make_payload
from aeris.tools.worker_jobs import job_fit_final
from aeris.train.clustering import ClusterModel


def trial_steps(ctx: ToolContext, trial) -> list[dict]:
    if not trial.pipeline_id:
        return []
    return ctx.project.pipeline(trial.pipeline_id, trial.pipeline_version).steps_json or []


def fit_single(ctx: ToolContext, trial, model_dir: Path, include_holdout: bool = False) -> Any:
    payload = make_payload(ctx, {"steps": trial_steps(ctx, trial), "family": trial.family,
                                 "params": trial.params_json or {}, "model_dir": str(model_dir)})
    if include_holdout:
        payload["train_idx_path"] = _train_plus_holdout_idx(ctx, model_dir)
    res = run_job(ctx, job_fit_final, payload, "fit_final")
    return joblib.load(res["path"])


def _train_plus_holdout_idx(ctx: ToolContext, model_dir: Path) -> str:
    if not ctx.state.holdout_opened:
        raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "refit on train+holdout only after evaluate_holdout")
    tr, _ = ctx.project.split_train(ctx.state.split_id)  # type: ignore[arg-type]
    ho = ctx.project._split_holdout(ctx.state.split_id)  # type: ignore[arg-type]
    p = model_dir / "train_plus_holdout.npy"
    model_dir.mkdir(parents=True, exist_ok=True)
    np.save(p, np.sort(np.concatenate([tr, ho])))
    return str(p)


def fit_ensemble(ctx: ToolContext, trial, model_dir: Path, include_holdout: bool = False) -> Any:
    from aeris.tools.model import _load_oof
    from aeris.train.ensemble import EnsembleModel, make_meta

    task = ctx.require_task()
    params = trial.params_json or {}
    members_meta = params.get("members", [])
    members = []
    for i, m in enumerate(members_meta):
        mt = ctx.project.trial(m["trial_id"])
        members.append(fit_single(ctx, mt, model_dir / f"member_{i}", include_holdout))
    meta = None
    if params.get("meta"):
        from aeris.tools.taskdata import build_task_data

        data = build_task_data(make_payload(ctx))
        Z = np.hstack([_load_oof(ctx, m["trial_id"], task.task_type).reshape(len(data.y), -1) for m in members_meta])
        meta = make_meta(params["meta"], task.task_type, ctx.seed)
        meta.fit(Z, data.y)
    ens = EnsembleModel(members=members, weights=[m["weight"] for m in members_meta], task=task.task_type, meta=meta,
                        n_classes=len(task.classes) if task.classes else None)
    ens.fit(None, np.arange(len(task.classes)) if task.classes else np.zeros(1))
    return ens


def fit_cluster(ctx: ToolContext, trial) -> ClusterModel:
    from aeris.prep.compiler import FamilyTraits, compile_pipeline, strip_samplers
    from aeris.train.clustering import INDUCTIVE, SurrogateClusterer, make_clusterer

    task = ctx.require_task()
    ds = ctx.require_dataset()
    pdf = ctx.project.pandas(ds)
    prof, _ = ctx.project.profile(ds, None)
    feats = feature_columns(task, list(pdf.columns))
    info = column_info(prof, pdf, feats)
    p = trial.params_json or {}
    scaled = p.get("variant", "scaled") == "scaled"
    traits = FamilyTraits("linear_nn_distance" if scaled else "trees", handles_missing=False, needs_scaling=scaled)
    steps = [PrepStep.model_validate(s) for s in trial_steps(ctx, trial)]
    cp = compile_pipeline(steps, info, traits, "clustering", seed=ctx.seed)
    prep = strip_samplers(cp.pipeline)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xt = np.asarray(prep.fit_transform(pdf[feats]), dtype=float)
        algo = p["algorithm"]
        extra = {k: v for k, v in p.items() if k not in ("algorithm", "k", "variant")}
        m = make_clusterer(algo, p.get("k"), ctx.seed, extra)
        if algo in INDUCTIVE:
            m.fit(Xt)
            return ClusterModel(prep, m, algo, p.get("k"))  # type: ignore[arg-type]
        labels = np.asarray(m.fit_predict(Xt))
        sur = SurrogateClusterer(15).fit(Xt, labels)
        return ClusterModel(prep, sur, algo, p.get("k"), surrogate_agreement=sur.agreement_)  # type: ignore[arg-type]


def fit_trial_model(ctx: ToolContext, trial, model_dir: Path, include_holdout: bool = False) -> Any:
    if trial.family.startswith("cluster:"):
        return fit_cluster(ctx, trial)
    if trial.family == "ensemble":
        return fit_ensemble(ctx, trial, model_dir, include_holdout)
    return fit_single(ctx, trial, model_dir, include_holdout)


def build_signature(ctx: ToolContext, X: pd.DataFrame, trial, threshold: float | None = None) -> dict:
    task = ctx.require_task()
    feats = []
    for c in X.columns:
        s = X[c]
        numeric = bool(pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s))
        f: dict[str, Any] = {"name": c, "dtype": "number" if numeric else "string", "nullable": bool(s.isna().any())}
        if numeric:
            f.update({"min": float(np.nanmin(s.astype(float))) if s.notna().any() else None,
                      "max": float(np.nanmax(s.astype(float))) if s.notna().any() else None,
                      "example": float(s.dropna().iloc[0]) if s.notna().any() else None})
        else:
            vc = s.dropna().astype(str).value_counts()
            f["categories"] = vc.index[:200].tolist()
            f["example"] = str(vc.index[0]) if len(vc) else None
        feats.append(f)
    out = {"task_type": task.task_type, "target": task.target, "features": feats,
           "classes": task.classes, "positive_class": task.positive_class, "threshold": threshold,
           "primary_metric": task.primary_metric, "trial_id": trial.id, "family": trial.family,
           "output": ({"label": "string (class name)", "probabilities": "list[float] aligned with classes"}
                      if task.task_type in ("binary", "multiclass") else
                      {"prediction": "float"} if task.task_type == "regression" else {"cluster": "int"})}
    return out


def train_frame(ctx: ToolContext) -> tuple[pd.DataFrame, np.ndarray]:
    """Training split features + encoded target (no holdout)."""
    task = ctx.require_task()
    split = ctx.project.split_row(ctx.state.split_id) if ctx.state.split_id else None
    ds = split.dataset_version_id if split else ctx.require_dataset()
    pdf = ctx.project.pandas(ds)
    feats = feature_columns(task, list(pdf.columns))
    if split:
        tr, _ = ctx.project.split_train(split.id)
        pdf = pdf.iloc[tr].reset_index(drop=True)
    y = encode_target(task, pdf[task.target])[0] if task.target else np.zeros(len(pdf))
    return pdf[feats], y
