"""Ensembling from stored OOF predictions (docs/07 build_ensemble): greedy Caruana, soft voting, stacking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import BaseEstimator

from aeris.core import accel
from aeris.core.types import metric_direction
from aeris.eval.metrics import all_metrics_for, score, score_all


@dataclass
class EnsembleFit:
    weights: list[float]
    cv_scores: dict[str, dict]
    oof_pred: np.ndarray
    oof_proba: np.ndarray | None
    meta: str | None  # None | "linear" | "lgbm"


def _blend(members: list[np.ndarray], weights: np.ndarray) -> np.ndarray:
    w = weights / weights.sum()
    return np.tensordot(w, np.stack(members), axes=1)


def _pred_from(blend: np.ndarray, task: str) -> np.ndarray:
    if task == "regression":
        return blend
    return np.argmax(blend, axis=1)


def _fold_scores(y, pred, proba, folds, task, metrics, n_classes, pos_index) -> dict[str, dict]:
    per: dict[str, list[float]] = {m: [] for m in metrics}
    for _tr, va in folds:
        va = np.asarray(va)
        s = score_all(metrics, y[va], pred[va], proba[va] if proba is not None else None, task, n_classes, pos_index)
        for m in metrics:
            per[m].append(s[m])
    out = {}
    for m, v in per.items():
        arr = np.asarray(v, dtype=float)
        fin = arr[np.isfinite(arr)]
        out[m] = {"mean": float(fin.mean()) if fin.size else None, "std": float(fin.std()) if fin.size else None,
                  "per_fold": [float(x) if np.isfinite(x) else None for x in arr]}
    return out


def oof_correlation(a: np.ndarray, b: np.ndarray) -> float:
    a = a.reshape(len(a), -1)
    b = b.reshape(len(b), -1)
    with np.errstate(invalid="ignore"):
        c = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    return float(np.nan_to_num(c, nan=1.0))


def build(method: str, member_oofs: list[np.ndarray], y: np.ndarray, folds, task: str, primary: str,
          n_classes: int | None, pos_index: int = 1, iterations: int = 25, seed: int = 42) -> EnsembleFit:
    """member_oofs: per member OOF probas (n, k) for classification, OOF predictions (n,) for regression."""
    metrics = sorted(set(all_metrics_for(task)) | {primary})
    d = metric_direction(primary)
    k = len(member_oofs)

    def s_of(blend: np.ndarray) -> float:
        pred = _pred_from(blend, task)
        v = score(primary, y, pred, blend if task != "regression" else None, task, n_classes, pos_index)
        return d * v if np.isfinite(v) else -np.inf

    meta = None
    if method == "soft_voting":
        w = np.ones(k)
    elif method == "greedy_caruana":
        native = accel.caruana_counts(member_oofs, y, task, primary, d, iterations, n_classes, pos_index)
        w = native if native is not None else _caruana(member_oofs, s_of, iterations)
    elif method in ("stacking_linear", "stacking_lgbm"):
        meta = "linear" if method == "stacking_linear" else "lgbm"
        Z = np.hstack([m.reshape(len(y), -1) for m in member_oofs])
        oof_meta = np.zeros_like(member_oofs[0], dtype=float)
        for tr, va in folds:
            tr, va = np.asarray(tr), np.asarray(va)
            mdl = make_meta(meta, task, seed)
            mdl.fit(Z[tr], y[tr])
            oof_meta[va] = mdl.predict_proba(Z[va]) if task != "regression" else mdl.predict(Z[va])
        pred = _pred_from(oof_meta, task)
        proba = oof_meta if task != "regression" else None
        return EnsembleFit(weights=[1.0 / k] * k, cv_scores=_fold_scores(y, pred, proba, folds, task, metrics, n_classes, pos_index),
                           oof_pred=pred, oof_proba=proba, meta=meta)
    else:
        raise ValueError(method)
    blend = _blend(member_oofs, w)
    pred = _pred_from(blend, task)
    proba = blend if task != "regression" else None
    wn = (w / w.sum()).tolist()
    return EnsembleFit(weights=wn, cv_scores=_fold_scores(y, pred, proba, folds, task, metrics, n_classes, pos_index),
                       oof_pred=pred, oof_proba=proba, meta=meta)


def _caruana(member_oofs: list[np.ndarray], s_of, iterations: int) -> np.ndarray:
    """Greedy forward selection with replacement (reference for accel.caruana_counts). The blend is kept
    as a running sum, so a candidate costs one addition instead of re-blending every member."""
    k = len(member_oofs)
    members = [np.asarray(m, dtype=float) for m in member_oofs]
    counts = np.zeros(k)
    first = int(np.argmax([s_of(m) for m in members]))
    counts[first] += 1
    total, acc = 1.0, members[first].copy()
    for _ in range(iterations - 1):
        best_j, best_v = None, -np.inf
        for j in range(k):
            v = s_of((acc + members[j]) / (total + 1))
            if v > best_v:
                best_j, best_v = j, v
        if best_j is None:  # every candidate scored -inf: add all (previous `counts[None] += 1` behavior)
            counts += 1
            acc = acc + sum(members)
            total += k
        else:
            counts[best_j] += 1
            acc = acc + members[best_j]
            total += 1
    return counts


def make_meta(meta: str, task: str, seed: int):
    if meta == "linear":
        from sklearn.linear_model import LogisticRegression, Ridge

        return Ridge(alpha=1.0) if task == "regression" else LogisticRegression(max_iter=2000, C=1.0)
    import lightgbm as lgb

    if task == "regression":
        return lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, num_leaves=8, verbose=-1, random_state=seed)
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=8, verbose=-1, random_state=seed)


class EnsembleModel(BaseEstimator):
    """Fitted ensemble of full pipelines (each takes raw feature DataFrame)."""

    def __init__(self, members=None, weights=None, task: str = "multiclass", meta=None, n_classes: int | None = None):
        self.members = members
        self.weights = weights
        self.task = task
        self.meta = meta
        self.n_classes = n_classes

    def fit(self, X, y):  # members are already fitted
        if self.task != "regression":
            self.classes_ = np.arange(self.n_classes or len(np.unique(y)))
        return self

    def _member_outputs(self, X):
        outs = []
        for m in self.members:
            if self.task == "regression":
                outs.append(np.asarray(m.predict(X), dtype=float))
            else:
                from aeris.eval.metrics import predict_outputs

                _, p = predict_outputs(m, X, self.task, self.n_classes)
                assert p is not None
                outs.append(p)
        return outs

    def predict_proba(self, X):
        outs = self._member_outputs(X)
        if self.meta is not None:
            return self.meta.predict_proba(np.hstack([o.reshape(len(o), -1) for o in outs]))
        return _blend(outs, np.asarray(self.weights, dtype=float))

    def predict(self, X):
        if self.task == "regression":
            outs = self._member_outputs(X)
            if self.meta is not None:
                return self.meta.predict(np.hstack([o.reshape(len(o), -1) for o in outs]))
            return _blend(outs, np.asarray(self.weights, dtype=float))
        return np.argmax(self.predict_proba(X), axis=1)
