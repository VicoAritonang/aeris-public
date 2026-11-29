"""Build picklable training payloads and TaskData (train split only; holdout never included)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from aeris.core.state import TaskSpec
from aeris.core.types import AerisError, ErrorCode
from aeris.prep.compiler import ColumnInfo
from aeris.train.cv_runner import TaskData


def feature_columns(task: TaskSpec, all_cols: list[str]) -> list[str]:
    excluded = {task.target, task.evaluation_only_label, task.group_column, task.time_column} - {None}
    if task.feature_columns:
        bad = [c for c in task.feature_columns if c in excluded]
        if bad:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"feature_columns must not contain target/label columns: {bad}")
        return [c for c in task.feature_columns if c in all_cols]
    return [c for c in all_cols if c not in excluded]


def column_info(profile, pdf: pd.DataFrame, feats: list[str]) -> ColumnInfo:
    types, card, miss, numdt = {}, {}, {}, {}
    for c in feats:
        cp = profile.column(c) if profile is not None else None
        types[c] = cp.inferred_type if cp else ("numeric" if pd.api.types.is_numeric_dtype(pdf[c]) else "categorical")
        card[c] = cp.unique if cp else int(pdf[c].nunique())
        miss[c] = cp.missing if cp else int(pdf[c].isna().sum())
        numdt[c] = bool(pd.api.types.is_numeric_dtype(pdf[c]) and not pd.api.types.is_bool_dtype(pdf[c]))
    return ColumnInfo(types=types, cardinality=card, missing=miss, numeric_dtype=numdt)


def encode_target(task: TaskSpec, y: pd.Series) -> tuple[np.ndarray, list[str] | None]:
    if task.task_type in ("binary", "multiclass"):
        classes = task.classes or sorted(y.dropna().astype(str).unique().tolist())
        ys = y.astype(str).to_numpy()
        idx = np.searchsorted(np.asarray(classes), ys)
        idx = np.clip(idx, 0, len(classes) - 1)
        if not np.all(np.asarray(classes)[idx] == ys):
            raise AerisError(ErrorCode.TASK_MISMATCH, "target contains labels unseen at set_task", hint="re-run set_task")
        return idx.astype(int), classes
    if task.task_type == "regression":
        return pd.to_numeric(y, errors="coerce").astype(float).to_numpy(), None
    return np.zeros(len(y)), None


def pos_index(task: TaskSpec) -> int:
    if task.task_type == "binary" and task.classes:
        if task.positive_class and task.positive_class in task.classes:
            return task.classes.index(task.positive_class)
        return len(task.classes) - 1
    return 1


def make_payload(ctx, extra: dict | None = None) -> dict[str, Any]:
    """ctx: ToolContext. Everything a worker needs to rebuild TaskData."""
    st = ctx.state
    task = ctx.require_task()
    if not st.split_id:
        raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no split defined", hint="call create_split first")
    split = ctx.project.split_row(st.split_id)
    ds_row = ctx.project.dataset_row(split.dataset_version_id)
    prof, _ = ctx.project.profile(split.dataset_version_id, task.target)
    sp_dir = ctx.project.paths.splits / st.split_id
    return {
        "dataset_path": ds_row.path,
        "train_idx_path": str(sp_dir / "train.npy"),
        "folds_path": str(sp_dir / "folds.json"),
        "task": task.model_dump(mode="json"),
        "profile": prof.model_dump(mode="json"),
        "seed": ctx.seed,
        "max_features": ctx.app.settings.max_features,
        **(extra or {}),
    }


def build_task_data(payload: dict) -> TaskData:
    import json

    from aeris.data.io import read_dataset, to_pandas
    from aeris.data.profile import DatasetProfile

    task = TaskSpec.model_validate(payload["task"])
    pdf = to_pandas(read_dataset(payload["dataset_path"]))
    tr_idx = np.load(payload["train_idx_path"])
    with open(payload["folds_path"], encoding="utf-8") as f:
        folds = json.load(f)
    tr = pdf.iloc[tr_idx].reset_index(drop=True)
    prof = DatasetProfile.model_validate(payload["profile"])
    feats = feature_columns(task, list(pdf.columns))
    y, classes = encode_target(task, tr[task.target]) if task.target else (np.zeros(len(tr)), None)
    return TaskData(X=tr[feats], y=y, task=task.task_type, classes=classes, folds=[(a, b) for a, b in folds],
                    col_info=column_info(prof, tr, feats), primary_metric=task.primary_metric,
                    pos_index=pos_index(task), seed=payload["seed"])
