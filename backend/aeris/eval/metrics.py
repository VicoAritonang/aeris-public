"""Metric computation (docs/08 §2)."""

from __future__ import annotations

import math
import warnings

import numpy as np
from sklearn import metrics as M

from aeris.core import accel
from aeris.core.types import CLASSIFICATION_METRICS, CLUSTERING_METRICS, REGRESSION_METRICS


def default_metrics(task: str, imbalance_ratio: float | None = None, target_kurtosis: float | None = None) -> tuple[str, list[str]]:
    if task == "binary":
        primary = "pr_auc" if (imbalance_ratio or 1) > 3 else "roc_auc"
        return primary, ["accuracy", "balanced_accuracy", "f1", "log_loss", "mcc", "roc_auc", "pr_auc"]
    if task == "multiclass":
        return "f1_macro", ["accuracy", "balanced_accuracy", "f1_weighted", "log_loss", "roc_auc_ovr"]
    if task == "regression":
        primary = "mae" if target_kurtosis is not None and abs(target_kurtosis) > 5 else "rmse"
        return primary, ["rmse", "mae", "r2"]
    return "silhouette", ["davies_bouldin", "calinski_harabasz"]


def all_metrics_for(task: str) -> list[str]:
    if task == "binary":
        return ["accuracy", "balanced_accuracy", "f1", "f1_macro", "roc_auc", "pr_auc", "log_loss", "mcc"]
    if task == "multiclass":
        return ["accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "roc_auc_ovr", "log_loss", "mcc"]
    if task == "regression":
        return ["rmse", "mae", "r2", "mape", "rmsle"]
    return ["silhouette", "davies_bouldin", "calinski_harabasz"]


def _softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def predict_outputs(est, X, task: str, n_classes: int | None) -> tuple[np.ndarray, np.ndarray | None]:
    """Return (pred, proba-or-scores). For classifiers without predict_proba, decision scores are softmaxed."""
    pred = np.asarray(est.predict(X))
    if task not in ("binary", "multiclass"):
        return pred.astype(float).ravel(), None
    proba = None
    if hasattr(est, "predict_proba"):
        try:
            proba = np.asarray(est.predict_proba(X), dtype=float)
        except Exception:
            proba = None
    if proba is None and hasattr(est, "decision_function"):
        d = np.asarray(est.decision_function(X), dtype=float)
        if d.ndim == 1:
            p1 = 1 / (1 + np.exp(-d))
            proba = np.vstack([1 - p1, p1]).T
        else:
            proba = _softmax(d)
        proba = np.c_[proba]
    if proba is not None and n_classes and proba.shape[1] != n_classes:
        # some folds may miss classes: expand using the estimator's classes_
        full = np.zeros((proba.shape[0], n_classes))
        cls = getattr(est, "classes_", np.arange(proba.shape[1]))
        for j, c in enumerate(np.asarray(cls).astype(int)):
            if 0 <= c < n_classes:
                full[:, c] = proba[:, j]
        proba = full
    return pred.astype(int).ravel(), proba


def score(metric: str, y_true: np.ndarray, pred: np.ndarray, proba: np.ndarray | None, task: str,
          n_classes: int | None = None, pos_index: int = 1) -> float:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if metric in CLASSIFICATION_METRICS:
                fast = accel.score_classification(metric, y_true, pred, proba, n_classes, pos_index)
                if fast is not None:
                    return fast
                labels = list(range(n_classes)) if n_classes else None
                if metric == "accuracy":
                    return float(M.accuracy_score(y_true, pred))
                if metric == "balanced_accuracy":
                    return float(M.balanced_accuracy_score(y_true, pred))
                if metric == "f1_macro":
                    return float(M.f1_score(y_true, pred, average="macro", labels=labels, zero_division=0))
                if metric == "f1_weighted":
                    return float(M.f1_score(y_true, pred, average="weighted", labels=labels, zero_division=0))
                if metric == "f1":
                    return float(M.f1_score(y_true, pred, pos_label=pos_index, zero_division=0))
                if metric == "mcc":
                    return float(M.matthews_corrcoef(y_true, pred))
                if proba is None:
                    return float("nan")
                if metric == "roc_auc":
                    return float(M.roc_auc_score((y_true == pos_index).astype(int), proba[:, pos_index]))
                if metric == "pr_auc":
                    return float(M.average_precision_score((y_true == pos_index).astype(int), proba[:, pos_index]))
                if metric == "roc_auc_ovr":
                    present = np.unique(y_true)
                    if len(present) < 2:
                        return float("nan")
                    if len(present) < proba.shape[1]:
                        return float(M.roc_auc_score(y_true, proba[:, present] / proba[:, present].sum(1, keepdims=True),
                                                     multi_class="ovr", labels=present))
                    return float(M.roc_auc_score(y_true, proba, multi_class="ovr", labels=labels))
                if metric == "log_loss":
                    p = np.clip(proba, 1e-15, 1)
                    p = p / p.sum(1, keepdims=True)
                    return float(M.log_loss(y_true, p, labels=labels))
            if metric in REGRESSION_METRICS:
                y = np.asarray(y_true, dtype=float)
                pr = np.asarray(pred, dtype=float)
                fast = accel.score_regression(metric, y, pr)
                if fast is not None:
                    return fast
                if metric == "rmse":
                    return float(math.sqrt(M.mean_squared_error(y, pr)))
                if metric == "mae":
                    return float(M.mean_absolute_error(y, pr))
                if metric == "r2":
                    return float(M.r2_score(y, pr))
                if metric == "mape":
                    if (y == 0).any():
                        return float("nan")
                    return float(M.mean_absolute_percentage_error(y, pr))
                if metric == "rmsle":
                    if (y < 0).any() or (pr < -1).any():
                        return float("nan")
                    return float(math.sqrt(M.mean_squared_log_error(y, np.maximum(pr, 0))))
        except Exception:
            return float("nan")
    return float("nan")


def score_all(metrics: list[str], y_true, pred, proba, task, n_classes=None, pos_index: int = 1) -> dict[str, float]:
    return {m: score(m, np.asarray(y_true), pred, proba, task, n_classes, pos_index) for m in metrics}


def clustering_scores(X: np.ndarray, labels: np.ndarray, true_labels: np.ndarray | None = None,
                      sample: int = 10000, seed: int = 0) -> dict[str, float | None]:
    labels = np.asarray(labels)
    mask = labels >= 0  # exclude noise for internal indices
    out: dict[str, float | None] = {"silhouette": None, "davies_bouldin": None, "calinski_harabasz": None,
                                    "noise_pct": float((~mask).mean() * 100)}
    k = len(np.unique(labels[mask]))
    if k >= 2 and mask.sum() > k:
        Xm, lm = X[mask], labels[mask]
        if len(Xm) > sample:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(Xm), sample, replace=False)
            out["silhouette"] = accel.silhouette_score(Xm[idx], lm[idx])
        else:
            out["silhouette"] = accel.silhouette_score(Xm, lm)
        out["davies_bouldin"] = float(M.davies_bouldin_score(Xm, lm))
        out["calinski_harabasz"] = float(M.calinski_harabasz_score(Xm, lm))
    if true_labels is not None:
        out["ari"] = float(M.adjusted_rand_score(true_labels, labels))
        out["nmi"] = float(M.normalized_mutual_info_score(true_labels, labels))
    return out


def is_clustering_metric(m: str) -> bool:
    return m in CLUSTERING_METRICS


def finite(x: float | None) -> float | None:
    if x is None:
        return None
    return None if (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else float(x)
