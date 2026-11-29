"""Leakage detection (docs/04 §6)."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from sklearn.model_selection import KFold, StratifiedKFold, cross_val_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from aeris.core.pdutils import is_cat_like
from aeris.data.profile import DatasetProfile


class FeatureScore(BaseModel):
    feature: str
    score: float
    metric: str
    flag: Literal["ok", "suspicious", "leaky"]


class LeakageReport(BaseModel):
    single_feature_scores: list[FeatureScore] = Field(default_factory=list)
    reference_score: float | None = None
    id_like_columns: list[str] = Field(default_factory=list)
    duplicate_across_target: int = 0
    temporal_issues: list[str] = Field(default_factory=list)
    leaky_columns: list[str] = Field(default_factory=list)
    suspicious_columns: list[str] = Field(default_factory=list)
    verdict: Literal["clean", "suspicious", "leaky"] = "clean"
    details: list[str] = Field(default_factory=list)


def _encode(col: pd.Series) -> np.ndarray:
    if is_cat_like(col):
        return col.astype("category").cat.codes.to_numpy().reshape(-1, 1).astype(float)
    arr = col.astype(float).to_numpy()
    med = np.nanmedian(arr) if np.isfinite(arr).any() else 0.0
    return np.where(np.isfinite(arr), arr, med).reshape(-1, 1)


def check_leakage(df: pd.DataFrame, target: str, task_type: str, profile: DatasetProfile | None,
                  time_column: str | None = None, group_column: str | None = None, seed: int = 42,
                  max_rows: int = 20000) -> LeakageReport:
    rep = LeakageReport()
    sub = df.dropna(subset=[target])
    if len(sub) > max_rows:
        sub = sub.sample(max_rows, random_state=seed)
    y = sub[target]
    is_clf = task_type in ("binary", "multiclass")
    if is_clf:
        y_enc = y.astype(str).to_numpy()
        _, counts = np.unique(y_enc, return_counts=True)
        n_splits = int(max(2, min(3, int(counts.min()))))
        cv = StratifiedKFold(n_splits, shuffle=True, random_state=seed)
        metric = "balanced_accuracy"
        est = DecisionTreeClassifier(max_depth=3, random_state=seed)
    else:
        y_enc = y.astype(float).to_numpy()
        cv = KFold(3, shuffle=True, random_state=seed)
        metric = "r2"
        est = DecisionTreeRegressor(max_depth=3, random_state=seed)

    feats = [c for c in sub.columns if c not in (target, time_column, group_column)]
    # reference: quick all-feature LightGBM
    try:
        import lightgbm as lgb

        Xall = np.hstack([_encode(sub[c]) for c in feats]) if feats else None
        if Xall is not None:
            ref = (lgb.LGBMClassifier(n_estimators=100, verbose=-1, random_state=seed, min_child_samples=5)
                   if is_clf else lgb.LGBMRegressor(n_estimators=100, verbose=-1, random_state=seed, min_child_samples=5))
            rep.reference_score = round(float(cross_val_score(ref, Xall, y_enc, cv=cv, scoring=metric).mean()), 4)
    except Exception as e:
        rep.details.append(f"reference model failed: {e}")

    leak_thr = 0.99 if is_clf else 0.98
    for c in feats:
        try:
            score = float(cross_val_score(est, _encode(sub[c]), y_enc, cv=cv, scoring=metric).mean())
        except Exception:
            continue
        flag: Literal["ok", "suspicious", "leaky"] = "ok"
        if score >= leak_thr:
            flag = "leaky"
            rep.leaky_columns.append(c)
        elif rep.reference_score is not None and rep.reference_score > 0 and score >= 0.95 * rep.reference_score:
            flag = "suspicious"
            rep.suspicious_columns.append(c)
        rep.single_feature_scores.append(FeatureScore(feature=c, score=round(score, 4), metric=metric, flag=flag))
    rep.single_feature_scores.sort(key=lambda f: -f.score)

    if profile:
        rep.id_like_columns = list(profile.suspected_ids)
        rep.duplicate_across_target = profile.conflicting_duplicates
        for h in profile.suspected_leakage:
            rep.details.append(f"name heuristic: {h.column}: {h.reason}")
    if time_column:
        rep.temporal_issues.append("verify that every feature is available at prediction time (time column set)")
    if rep.leaky_columns:
        rep.verdict = "leaky"
        rep.details.append(f"single feature(s) {rep.leaky_columns} predict the target almost perfectly: probable leakage")
    elif rep.suspicious_columns:
        rep.verdict = "suspicious"
        rep.details.append(f"dominant feature(s) {rep.suspicious_columns}: legitimately predictive or leakage; critic should check")
    return rep
