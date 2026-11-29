"""Holdout + CV split creation (docs/04 §7, docs/07 create_split) with guardrails."""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RepeatedKFold,
    RepeatedStratifiedKFold,
    StratifiedGroupKFold,
    StratifiedKFold,
    TimeSeriesSplit,
    train_test_split,
)

from aeris.core.types import AerisError, ErrorCode

HoldoutStrategy = Literal["stratified", "random", "group", "time", "none"]
CVStrategy = Literal["stratified_kfold", "kfold", "repeated_stratified_kfold", "group_kfold",
                     "stratified_group_kfold", "time_series"]


class SplitSpec(BaseModel):
    holdout_strategy: HoldoutStrategy
    holdout_fraction: float
    cv_strategy: CVStrategy
    cv_folds: int
    cv_repeats: int | None = None
    shuffle: bool
    seed: int
    target: str | None = None
    group_column: str | None = None
    time_column: str | None = None
    task_type: str | None = None


class SplitResult(BaseModel):
    train_idx: list[int]
    holdout_idx: list[int]
    folds: list[tuple[list[int], list[int]]]  # indices are positions within train_idx
    warnings: list[str]


def default_split_spec(n_rows: int, task_type: str, seed: int, ordered: bool,
                       group_column: str | None = None, time_column: str | None = None,
                       target: str | None = None) -> SplitSpec:
    holdout = 0.2 if n_rows < 100_000 else 0.1
    if time_column:
        return SplitSpec(holdout_strategy="time", holdout_fraction=holdout, cv_strategy="time_series", cv_folds=5,
                         shuffle=False, seed=seed, target=target, time_column=time_column, task_type=task_type)
    if group_column:
        cv = "stratified_group_kfold" if task_type in ("binary", "multiclass") else "group_kfold"
        return SplitSpec(holdout_strategy="group", holdout_fraction=holdout, cv_strategy=cv, cv_folds=5, shuffle=True,
                         seed=seed, target=target, group_column=group_column, task_type=task_type)
    if task_type in ("binary", "multiclass"):
        if n_rows < 500:
            return SplitSpec(holdout_strategy="stratified", holdout_fraction=holdout,
                             cv_strategy="repeated_stratified_kfold", cv_folds=5, cv_repeats=3, shuffle=True,
                             seed=seed, target=target, task_type=task_type)
        return SplitSpec(holdout_strategy="stratified", holdout_fraction=holdout, cv_strategy="stratified_kfold",
                         cv_folds=5 if n_rows <= 100_000 else 3, shuffle=True, seed=seed, target=target,
                         task_type=task_type)
    if task_type == "clustering":
        return SplitSpec(holdout_strategy="none", holdout_fraction=0.0, cv_strategy="kfold", cv_folds=5, shuffle=True,
                         seed=seed, target=target, task_type=task_type)
    return SplitSpec(holdout_strategy="random", holdout_fraction=holdout, cv_strategy="kfold",
                     cv_folds=5 if n_rows <= 100_000 else 3, shuffle=True, seed=seed, target=target,
                     task_type=task_type)


def validate_spec(spec: SplitSpec, ordered: bool) -> list[str]:
    warnings: list[str] = []
    if spec.holdout_strategy != "none" and not (0.05 <= spec.holdout_fraction <= 0.4):
        raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "holdout_fraction must be in [0.05, 0.4]")
    if not (2 <= spec.cv_folds <= 20):
        raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "cv_folds must be in [2, 20]")
    if spec.cv_folds * (spec.cv_repeats or 1) > 30:
        raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "cv_folds x cv_repeats must be <= 30 (cost)",
                       hint="e.g. 5 folds x 3 repeats for small data")
    if ordered and not spec.shuffle and spec.cv_strategy != "time_series":
        raise AerisError(ErrorCode.GUARDRAIL_VIOLATION,
                       "rows are ordered (see profile.ordering) but shuffle=false with a non-time split",
                       hint="set shuffle=true, or use holdout_strategy='time' + cv_strategy='time_series' with a time column")
    if spec.cv_strategy in ("group_kfold", "stratified_group_kfold") and not spec.group_column:
        raise AerisError(ErrorCode.SCHEMA_INVALID, "group CV requires group_column (set it via set_task)")
    if spec.cv_strategy == "time_series" and not spec.time_column:
        warnings.append("time_series CV without a time column uses row order as time")
    if spec.task_type == "regression" and spec.cv_strategy in ("stratified_kfold", "repeated_stratified_kfold"):
        warnings.append("stratified CV on a regression target uses 10 quantile bins")
    if spec.holdout_strategy == "group" and not spec.group_column:
        raise AerisError(ErrorCode.SCHEMA_INVALID, "group holdout requires group_column")
    return warnings


def _strat_labels(y: pd.Series, task_type: str | None) -> np.ndarray:
    if task_type == "regression":
        try:
            return pd.qcut(y.astype(float), q=10, labels=False, duplicates="drop").to_numpy()
        except ValueError:
            return np.zeros(len(y), dtype=int)
    return y.astype(str).to_numpy()


def make_split(df: pd.DataFrame, spec: SplitSpec, ordered: bool = False) -> SplitResult:
    warnings = validate_spec(spec, ordered)
    n = len(df)
    idx = np.arange(n)
    y = df[spec.target] if spec.target and spec.target in df.columns else None
    groups = df[spec.group_column].to_numpy() if spec.group_column else None
    seed = spec.seed

    # holdout
    if spec.holdout_strategy == "none":
        train_idx, hold_idx = idx, np.array([], dtype=int)
    elif spec.holdout_strategy == "time":
        order = np.argsort(df[spec.time_column].to_numpy(), kind="stable") if spec.time_column else idx
        cut = int(round(n * (1 - spec.holdout_fraction)))
        train_idx, hold_idx = np.sort(order[:cut]), np.sort(order[cut:])
    elif spec.holdout_strategy == "group":
        gss = GroupShuffleSplit(n_splits=1, test_size=spec.holdout_fraction, random_state=seed)
        train_idx, hold_idx = next(gss.split(idx, groups=groups))
    else:
        strat = None
        if spec.holdout_strategy == "stratified" and y is not None:
            strat = _strat_labels(y, spec.task_type)
            _, counts = np.unique(strat, return_counts=True)
            if counts.min() < 2:
                warnings.append("some classes have <2 rows; holdout not stratified")
                strat = None
        train_idx, hold_idx = train_test_split(idx, test_size=spec.holdout_fraction, random_state=seed,
                                               shuffle=True, stratify=strat)
        train_idx, hold_idx = np.sort(train_idx), np.sort(hold_idx)

    # folds over train positions
    tr_df = df.iloc[train_idx]
    pos = np.arange(len(train_idx))
    ytr = tr_df[spec.target] if y is not None else None
    gtr = tr_df[spec.group_column].to_numpy() if spec.group_column else None
    rs = seed if spec.shuffle else None
    cv = spec.cv_strategy
    if cv == "stratified_kfold":
        splitter = StratifiedKFold(spec.cv_folds, shuffle=spec.shuffle, random_state=rs)
        it = splitter.split(pos, _strat_labels(ytr, spec.task_type) if ytr is not None else np.zeros(len(pos)))
    elif cv == "repeated_stratified_kfold":
        splitter = RepeatedStratifiedKFold(n_splits=spec.cv_folds, n_repeats=spec.cv_repeats or 3, random_state=seed)
        it = splitter.split(pos, _strat_labels(ytr, spec.task_type) if ytr is not None else np.zeros(len(pos)))
    elif cv == "kfold":
        if spec.cv_repeats and spec.cv_repeats > 1:
            it = RepeatedKFold(n_splits=spec.cv_folds, n_repeats=spec.cv_repeats, random_state=seed).split(pos)
        else:
            it = KFold(spec.cv_folds, shuffle=spec.shuffle, random_state=rs).split(pos)
    elif cv == "group_kfold":
        it = GroupKFold(spec.cv_folds).split(pos, groups=gtr)
    elif cv == "stratified_group_kfold":
        it = StratifiedGroupKFold(spec.cv_folds, shuffle=spec.shuffle, random_state=rs).split(
            pos, _strat_labels(ytr, spec.task_type), groups=gtr)
    elif cv == "time_series":
        if spec.time_column:
            order = np.argsort(tr_df[spec.time_column].to_numpy(), kind="stable")
            it = ((order[a], order[b]) for a, b in TimeSeriesSplit(spec.cv_folds).split(pos))
        else:
            it = TimeSeriesSplit(spec.cv_folds).split(pos)
    else:
        raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown cv_strategy {cv}")
    folds = [(np.asarray(a).tolist(), np.asarray(b).tolist()) for a, b in it]
    return SplitResult(train_idx=np.asarray(train_idx).tolist(), holdout_idx=np.asarray(hold_idx).tolist(),
                       folds=folds, warnings=warnings)
