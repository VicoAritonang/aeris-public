"""Cross-validation runner: identical folds, out-of-fold predictions, train scores, diagnostics flags (docs/08 §1, §3).

This is the unit of the agent's search tree (train_candidate).
"""

from __future__ import annotations

import time
import traceback
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import clone

from aeris.core.types import AerisError, ErrorCode, metric_direction
from aeris.eval.metrics import all_metrics_for, predict_outputs, score_all
from aeris.models.build import build_estimator
from aeris.models.registry import get_spec
from aeris.prep.compiler import ColumnInfo, CompiledPipeline, compile_pipeline
from aeris.prep.steps import PrepStep


@dataclass
class TaskData:
    """Training data for a task (train split only; holdout never enters here)."""

    X: pd.DataFrame
    y: np.ndarray            # encoded: int class index for classification, float for regression
    task: str
    classes: list[str] | None
    folds: list[tuple[list[int], list[int]]]
    col_info: ColumnInfo
    primary_metric: str
    pos_index: int = 1
    seed: int = 42


@dataclass
class CVResult:
    status: str
    cv_scores: dict[str, dict]               # metric -> {mean,std,per_fold}
    train_scores: dict[str, float]
    fit_time_s: float
    predict_time_ms_per_1k: float
    n_features_used: int
    flags: list[str]
    oof_pred: np.ndarray | None
    oof_proba: np.ndarray | None
    params_used: dict
    auto_inserted: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: dict | None = None
    best_iterations: list[int] = field(default_factory=list)

    @property
    def primary(self) -> tuple[float | None, float | None]:
        return None, None


class Cancelled(Exception):
    pass


def make_model_pipeline(steps: list[PrepStep], data: TaskData, family: str, params: Any, n_rows: int,
                        max_features: int = 5000) -> tuple[Any, CompiledPipeline, dict]:
    spec = get_spec(family)
    cp = compile_pipeline(steps, data.col_info, spec.traits, data.task, seed=data.seed, max_features=max_features)
    est, used = build_estimator(family, data.task, params, data.seed, len(data.classes) if data.classes else None,
                                n_rows=n_rows, class_weight_balanced=cp.class_weight_balanced,
                                n_features=data.X.shape[1])
    pipe = clone(cp.pipeline)
    pipe.steps.append(("model", est))
    return pipe, cp, used


def _fit_on_device(pipe: Any, X: Any, y: Any, flags: list[str]) -> None:
    """Fit inside the cross-process GPU slot when the model is GPU-configured; fall back to CPU on GPU errors."""
    from aeris.core import device

    if not device.uses_gpu(pipe):
        pipe.fit(X, y)
        return
    with device.gpu_slot() as got:
        if not got:
            device.to_cpu(pipe)
            pipe.fit(X, y)
            _flag(flags, "gpu_busy")
            return
        try:
            pipe.fit(X, y)
            _flag(flags, "gpu")
            return
        except Exception:
            device.to_cpu(pipe)
    pipe.fit(X, y)
    _flag(flags, "gpu_fallback")


def _flag(flags: list[str], f: str) -> None:
    if f not in flags:
        flags.append(f)


def run_cv(steps: list[PrepStep], family: str, params: Any, data: TaskData, timeout_s: float | None = None,
           progress: Callable[[float, str], None] | None = None, cancel: Callable[[], bool] | None = None,
           metrics: list[str] | None = None, fold_callback: Callable[[int, float], bool] | None = None,
           max_features: int = 5000) -> CVResult:
    """Fit/evaluate on each fold. fold_callback(fold_idx, primary_score) -> True to prune (HPO)."""
    metrics = metrics or sorted(set(all_metrics_for(data.task)) | {data.primary_metric})
    n = len(data.y)
    n_classes = len(data.classes) if data.classes else None
    oof_pred = np.full(n, np.nan) if data.task == "regression" else np.full(n, -1, dtype=int)
    oof_proba = np.zeros((n, n_classes)) if n_classes else None
    oof_count = np.zeros(n)
    fold_scores: dict[str, list[float]] = {m: [] for m in metrics}
    train_scores_acc: dict[str, list[float]] = {m: [] for m in metrics}
    flags: list[str] = []
    warn_msgs: list[str] = []
    t_start = time.time()
    fit_time = 0.0
    pred_time = 0.0
    pred_rows = 0
    n_feat = 0
    used_params: dict = {}
    auto: list[str] = []
    best_its: list[int] = []
    conv_warn = False
    try:
        for fi, (tr, va) in enumerate(data.folds):
            if cancel and cancel():
                raise Cancelled()
            if timeout_s and time.time() - t_start > timeout_s:
                raise AerisError(ErrorCode.TIMEOUT, f"trial exceeded {timeout_s}s after {fi} folds",
                               hint="reduce n_estimators/max_epochs, use a cheaper family or subsample")
            pipe, cp, used_params = make_model_pipeline(steps, data, family, params, len(tr), max_features)
            auto = cp.auto_inserted
            Xtr, Xva = data.X.iloc[tr], data.X.iloc[va]
            ytr, yva = data.y[tr], data.y[va]
            t0 = time.time()
            with warnings.catch_warnings(record=True) as wlist:
                warnings.simplefilter("always")
                _fit_on_device(pipe, Xtr, ytr, flags)
                if any("converge" in str(w.message).lower() for w in wlist):
                    conv_warn = True
            fit_time += time.time() - t0
            model = pipe.steps[-1][1]
            if hasattr(model, "best_iteration_") and model.best_iteration_:
                best_its.append(int(model.best_iteration_))
            t1 = time.time()
            pred, proba = predict_outputs(pipe, Xva, data.task, n_classes)
            pred_time += time.time() - t1
            pred_rows += len(va)
            ptr, prtr = predict_outputs(pipe, Xtr, data.task, n_classes)
            s_va = score_all(metrics, yva, pred, proba, data.task, n_classes, data.pos_index)
            s_tr = score_all(metrics, ytr, ptr, prtr, data.task, n_classes, data.pos_index)
            for m in metrics:
                fold_scores[m].append(s_va[m])
                train_scores_acc[m].append(s_tr[m])
            # OOF (repeated CV: average over repeats)
            if data.task == "regression":
                prev = np.nan_to_num(oof_pred[va])
                oof_pred[va] = (prev * oof_count[va] + pred) / (oof_count[va] + 1)
            else:
                if oof_proba is not None and proba is not None:
                    oof_proba[va] = (oof_proba[va] * oof_count[va, None] + proba) / (oof_count[va, None] + 1)
                    oof_pred[va] = np.argmax(oof_proba[va], axis=1)
                else:
                    oof_pred[va] = pred
            oof_count[va] += 1
            try:
                n_feat = int(pipe[:-1].transform(Xva.iloc[:2]).shape[1]) if len(pipe.steps) > 1 else Xva.shape[1]
            except Exception:
                n_feat = n_feat or Xva.shape[1]
            if progress:
                progress((fi + 1) / len(data.folds), f"fold {fi + 1}/{len(data.folds)} {data.primary_metric}={s_va[data.primary_metric]:.4f}")
            if fold_callback and fold_callback(fi, s_va[data.primary_metric]):
                return _result("pruned", fold_scores, train_scores_acc, fit_time, pred_time, pred_rows, n_feat, flags,
                               None, None, used_params, auto, warn_msgs, None, best_its)
    except Cancelled:
        raise
    except AerisError as e:
        return _result("timeout" if e.code == ErrorCode.TIMEOUT else "failed", fold_scores, train_scores_acc, fit_time,
                       pred_time, pred_rows, n_feat, flags, None, None, used_params, auto, warn_msgs,
                       e.to_model().model_dump(mode="json"), best_its)
    except MemoryError:
        err = AerisError(ErrorCode.OUT_OF_MEMORY, "out of memory during training",
                       hint="sample rows, reduce one-hot cardinality or model size")
        return _result("failed", fold_scores, train_scores_acc, fit_time, pred_time, pred_rows, n_feat, flags, None,
                       None, used_params, auto, warn_msgs, err.to_model().model_dump(mode="json"), best_its)
    except Exception as e:
        tb = "".join(traceback.format_exception(type(e), e, e.__traceback__)[-20:])
        err = AerisError(ErrorCode.TRAINING_FAILED, f"{type(e).__name__}: {str(e)[:400]}",
                       hint=_hint_for(e, tb), retryable=True)
        m = err.to_model().model_dump(mode="json")
        m["traceback_tail"] = tb[-2000:]
        return _result("failed", fold_scores, train_scores_acc, fit_time, pred_time, pred_rows, n_feat, flags, None,
                       None, used_params, auto, warn_msgs, m, best_its)
    if conv_warn:
        flags.append("convergence_warning")
    # latency on a 1000-row batch (last fold model), amortizing fixed per-call overhead
    try:
        Xb = data.X.iloc[np.resize(np.asarray(data.folds[-1][1]), 1000)]
        t2 = time.time()
        pipe.predict(Xb)
        pred_time, pred_rows = time.time() - t2, 1000
    except Exception:
        pass
    res = _result("ok", fold_scores, train_scores_acc, fit_time, pred_time, pred_rows, n_feat, flags, oof_pred,
                  oof_proba, used_params, auto, warn_msgs, None, best_its)
    res.flags.extend(diagnose_flags(res, data))
    return res


def _hint_for(e: Exception, tb: str) -> str:
    s = str(e).lower()
    if "nan" in s or "infinity" in s:
        return "input contains NaN/inf: add an impute step or use a family that handles missing values"
    if "could not convert string" in s or "dtype" in s:
        return "non-numeric data reached the model: add an encode step for categorical columns"
    if "n_neighbors" in s or "k_neighbors" in s:
        return "too few samples for the neighbor count: lower k_neighbors/n_neighbors"
    if "memory" in s:
        return "reduce feature count or rows"
    return "inspect traceback_tail; try a simpler pipeline or another family"


def _stats(vals: list[float]) -> dict:
    arr = np.asarray(vals, dtype=float)
    fin = arr[np.isfinite(arr)]
    if fin.size == 0:
        return {"mean": None, "std": None, "per_fold": [None if not np.isfinite(v) else float(v) for v in arr]}
    return {"mean": float(fin.mean()), "std": float(fin.std(ddof=0)),
            "per_fold": [float(v) if np.isfinite(v) else None for v in arr]}


def _result(status, fold_scores, train_acc, fit_time, pred_time, pred_rows, n_feat, flags, oof_pred, oof_proba,
            used, auto, warn_msgs, error, best_its) -> CVResult:
    cv = {m: _stats(v) for m, v in fold_scores.items() if v}
    tr = {m: float(np.nanmean(v)) for m, v in train_acc.items() if v and np.isfinite(np.nanmean(v))}
    return CVResult(status=status, cv_scores=cv, train_scores=tr, fit_time_s=round(fit_time, 3),
                    predict_time_ms_per_1k=round(1000 * 1000 * pred_time / max(1, pred_rows), 3),
                    n_features_used=n_feat, flags=list(flags), oof_pred=oof_pred, oof_proba=oof_proba,
                    params_used=used, auto_inserted=auto, warnings=warn_msgs, error=error, best_iterations=best_its)


def diagnose_flags(res: CVResult, data: TaskData, median_std: float | None = None,
                   dummy_score: float | None = None, latency_budget_ms: float = 50) -> list[str]:
    flags: list[str] = []
    m = data.primary_metric
    cv = res.cv_scores.get(m)
    if not cv or cv["mean"] is None:
        return flags
    mean, std = cv["mean"], cv["std"] or 0.0
    tr = res.train_scores.get(m)
    d = metric_direction(m)
    bounded = m in ("accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "f1", "roc_auc", "roc_auc_ovr",
                    "pr_auc", "mcc", "r2")
    if tr is not None:
        gap = (tr - mean) * d
        if bounded:
            if gap > max(0.05, 3 * std):
                flags.append("overfit")
        elif abs(mean) > 1e-12 and gap / abs(mean) > 0.15:
            flags.append("overfit")
    if dummy_score is not None:
        if bounded and (mean - dummy_score) * d < 0.02:
            flags.append("underfit")
    if median_std is not None and std > 2 * median_std and std > 0.01:
        flags.append("unstable_folds")
    if data.task in ("binary", "multiclass") and "balanced_accuracy" in res.cv_scores:
        per = res.cv_scores.get("f1_macro", {}).get("per_fold") or []
        if per and min(x for x in per if x is not None) < 0.2 and len(data.classes or []) > 2:
            flags.append("class_collapse")
    if res.predict_time_ms_per_1k > latency_budget_ms:
        flags.append("slow")
    return flags
