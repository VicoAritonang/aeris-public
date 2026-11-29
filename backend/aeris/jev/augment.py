"""Minority-class augmentation: an LLM generates records, Jev verifies them (docs/20 §3.4).

Generate-then-verify: the `generator` LLM role writes candidate records for an under-represented class from a few
real *seed* rows; schema checks reject impossible values; Jev keeps only rows it believes belong to the class and
are plausible. The verifier itself is calibrated first on real training rows, so the report says whether Jev's
judgement is worth anything on this data.

Fold safety (the reason this is a sampler, not a dataset edit): every synthetic row stores the train positions of
its seeds. In a CV fold it is added to the training part only if **all** its seeds are in that fold's training
part, so no validation row can leak into training through the generator. Seeds come from the split's train rows
only (the holdout is never read). At inference the sampler is stripped like every other sampler.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel

from aeris.jev.client import JevClient, Question
from aeris.jev.zero_shot import ANSWER_KEY, task_question

SEEDS_COL, Y_COL, LABEL_COL = "__seeds", "__y", "__label"
MAX_ALLOWED_VALUES = 60


class ColumnConstraint(BaseModel):
    name: str
    kind: Literal["numeric", "integer", "category", "text", "other"]
    min: float | None = None
    max: float | None = None
    allowed: list[str] | None = None
    nullable: bool = False


class GenRows(BaseModel):
    rows: list[list[str | float | None]]


def constraints(train: pd.DataFrame, feats: list[str], types: dict[str, str]) -> list[ColumnConstraint]:
    out = []
    for c in feats:
        s = train[c]
        t = types.get(c, "other")
        nullable = bool(s.isna().any())
        if pd.api.types.is_bool_dtype(s):
            out.append(ColumnConstraint(name=c, kind="category", allowed=["True", "False"], nullable=nullable))
        elif pd.api.types.is_numeric_dtype(s) and t not in ("categorical", "boolean"):
            kind: Literal["numeric", "integer"] = "integer" if (s.dropna() % 1 == 0).all() else "numeric"
            out.append(ColumnConstraint(name=c, kind=kind, min=_f(s.min()), max=_f(s.max()), nullable=nullable))
        elif t == "text":
            out.append(ColumnConstraint(name=c, kind="text", nullable=nullable))
        else:
            vals = sorted({str(v) for v in s.dropna().unique()})
            if len(vals) <= MAX_ALLOWED_VALUES:
                out.append(ColumnConstraint(name=c, kind="category", allowed=vals, nullable=nullable))
            else:
                out.append(ColumnConstraint(name=c, kind="other", nullable=nullable))
    return out


def _f(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def coerce_row(values: list[Any], cons: list[ColumnConstraint]) -> dict[str, Any] | None:
    """Validate one generated row against the observed schema; None = reject."""
    if len(values) != len(cons):
        return None
    out: dict[str, Any] = {}
    for v, c in zip(values, cons, strict=True):
        if v is None or (isinstance(v, str) and v.strip().lower() in ("", "null", "none", "nan")):
            if not c.nullable:
                return None
            out[c.name] = None
            continue
        if c.kind in ("numeric", "integer"):
            try:
                f = float(v)
            except (TypeError, ValueError):
                return None
            if math.isnan(f) or (c.min is not None and f < c.min) or (c.max is not None and f > c.max):
                return None  # observed range only: no extrapolation
            out[c.name] = round(f) if c.kind == "integer" else f
        elif c.kind == "category":
            s = str(v).strip()
            match = next((a for a in c.allowed or [] if a.lower() == s.lower()), None)
            if match is None:
                return None
            out[c.name] = match
        else:
            out[c.name] = str(v)[:4000]
    return out


def usable_mask(seeds: list[list[int]], present: set[int]) -> np.ndarray:
    """Fold-safety rule: a synthetic row may train a fold only if all its seeds are training rows of that fold."""
    return np.array([all(s in present for s in ss) for ss in seeds], dtype=bool)


def _prompt(cons: list[ColumnConstraint], seeds: list[dict], target: str, target_class: str, n: int,
            context: str | None) -> list[dict]:
    spec = []
    for c in cons:
        d: dict[str, Any] = {"name": c.name, "kind": c.kind}
        if c.min is not None:
            d["range"] = [c.min, c.max]
        if c.allowed is not None:
            d["allowed"] = c.allowed
        if c.nullable:
            d["nullable"] = True
        spec.append(d)
    sys = ("You create realistic synthetic records for a tabular dataset, to augment an under-represented class. "
           f"Return JSON {{\"rows\": [...]}} with exactly {n} rows. Each row is a list of values in the column order "
           "given. Respect each column's kind, range and allowed values. Vary the records; do not copy an example. "
           "Every record must plausibly have the requested class.")
    user = {"context": context or "", "target": target, "class_to_generate": target_class,
            "columns": spec, "examples_of_this_class": [[s.get(c.name) for c in cons] for s in seeds]}
    return [{"role": "system", "content": sys}, {"role": "user", "content": json.dumps(user, default=str)}]


class AugmentReport(BaseModel):
    target_class: str
    n_requested: int
    n_generated: int
    n_schema_valid: int
    n_accepted: int
    acceptance_rate: float
    generator_calls: int
    verifier_auc: float | None
    verifier_recall: float | None
    usable_per_fold: list[int]
    warnings: list[str]


def calibrate_verifier(jev: JevClient, train: pd.DataFrame, feats: list[str], y: list[str], target: str,
                       classes: list[str], target_class: str, goal: str | None, context: str | None,
                       rng: np.random.Generator, n_each: int = 30) -> tuple[float | None, float | None]:
    """AUC/recall of Jev's P(target_class) on real training rows (is the verifier informative here?)."""
    from sklearn.metrics import roc_auc_score

    from aeris.jev.zero_shot import predict

    yv = np.array(y)
    pos = np.flatnonzero(yv == target_class)
    neg = np.flatnonzero(yv != target_class)
    if len(pos) < 3 or len(neg) < 3:
        return None, None
    pick = np.concatenate([rng.choice(pos, min(n_each, len(pos)), replace=False),
                           rng.choice(neg, min(n_each, len(neg)), replace=False)])
    import polars as pl

    sub = pl.from_pandas(train.iloc[pick][feats].reset_index(drop=True))
    P, _ = predict(jev, sub, feats, target, classes, goal, None, context)
    j = classes.index(target_class)
    ok = ~np.isnan(P).any(axis=1)
    lab = (yv[pick] == target_class)[ok]
    if ok.sum() < 6 or len(set(lab)) < 2:
        return None, None
    p = P[ok, j]
    return round(float(roc_auc_score(lab, p)), 4), round(float((p[lab] >= 0.5).mean()), 4)


def run_augment(llm: Any, jev: JevClient, train: pd.DataFrame, feats: list[str], types: dict[str, str],
                y: list[str], target: str, classes: list[str], target_class: str, folds: list,
                n_rows: int, seeds_per_call: int, rows_per_call: int, min_class_prob: float,
                min_plausibility: float, goal: str | None, context: str | None, seed: int, run_id: str | None,
                progress: Callable[[float, str], None] | None = None) -> tuple[pd.DataFrame, AugmentReport]:
    """`train` rows are indexed by train position (0..n_train-1); `folds` are (train_pos, val_pos) lists."""
    rng = np.random.default_rng(seed)
    cons = constraints(train, feats, types)
    yv = np.array(y)
    cls_pos = set(np.flatnonzero(yv == target_class).tolist())
    warnings: list[str] = []
    auc, recall = calibrate_verifier(jev, train, feats, y, target, classes, target_class, goal, context, rng)
    if auc is not None and auc < 0.6:
        warnings.append(f"Jev separates {target_class!r} from other classes poorly on real rows (AUC {auc}); "
                        "verification is weak here, so trust only the CV comparison")
    seed_records = {i: {c: _jsonable(train.iloc[i][c]) for c in feats} for i in cls_pos}
    pools = [sorted(cls_pos & set(tr)) for tr, _ in folds] or [sorted(cls_pos)]
    kept: list[dict] = []
    seen = {json.dumps(r, sort_keys=True, default=str) for r in seed_records.values()}
    n_gen = n_valid = calls = 0
    max_calls = max(2, math.ceil(n_rows / max(1, rows_per_call)) * 3)
    label_q, keys = task_question(target, classes, goal, None)
    qs = {**label_q, "plausible": Question(type="noul", instructions=(
        "Is this a realistic, internally consistent record for this dataset (values that could occur together)?"))}
    while len(kept) < n_rows and calls < max_calls:
        pool = pools[calls % len(pools)]
        if len(pool) == 0:
            calls += 1
            continue
        seeds = sorted(int(s) for s in rng.choice(pool, min(seeds_per_call, len(pool)), replace=False))
        n_ask = min(rows_per_call, n_rows - len(kept))
        calls += 1
        try:
            res = llm.call("generator", _prompt(cons, [seed_records[s] for s in seeds], target, target_class, n_ask,
                                                context), response_model=GenRows, temperature=0.9,
                           max_output_tokens=6000, run_id=run_id, purpose="jev_augment")
        except Exception as e:
            from aeris.llm.adapter import BudgetExhausted

            if isinstance(e, BudgetExhausted):
                warnings.append("LLM budget reached during generation; kept what was verified so far")
                break
            warnings.append(f"generator call failed: {type(e).__name__}")
            continue
        cands = []
        for vals in res.parsed.rows:
            n_gen += 1
            row = coerce_row(vals, cons)
            if row is None:
                continue
            key = json.dumps(row, sort_keys=True, default=str)
            if key in seen:
                continue
            seen.add(key)
            n_valid += 1
            cands.append(row)
        if not cands:
            continue
        states = [{"record": r} if not context else {"context": context, "record": r} for r in cands]
        for r, d in zip(cands, jev.decide_many(states, qs), strict=True):
            a, pl_ = d.answers.get(ANSWER_KEY), d.answers.get("plausible")
            if a is None or pl_ is None:
                continue
            if a.probabilities.get(keys[target_class], 0.0) >= min_class_prob and float(pl_.value) >= min_plausibility:  # type: ignore[arg-type]
                kept.append({**r, SEEDS_COL: seeds})
        if progress:
            progress(min(1.0, len(kept) / max(1, n_rows)), f"{len(kept)}/{n_rows} synthetic rows accepted")
    df = pd.DataFrame(kept[:n_rows], columns=[*feats, SEEDS_COL])
    df[LABEL_COL] = target_class
    df[Y_COL] = classes.index(target_class)
    per_fold = [int(usable_mask(df[SEEDS_COL].tolist(), set(tr)).sum()) for tr, _ in folds]
    if len(df) and folds and min(per_fold) == 0:
        warnings.append("some CV folds get no synthetic rows (seed rule); CV underestimates the effect there")
    if n_valid and len(df) / n_valid < 0.2:
        warnings.append(f"Jev rejected most generated rows ({len(df)}/{n_valid} kept)")
    rep = AugmentReport(target_class=target_class, n_requested=n_rows, n_generated=n_gen, n_schema_valid=n_valid,
                        n_accepted=len(df), acceptance_rate=round(len(df) / n_valid, 4) if n_valid else 0.0,
                        generator_calls=calls, verifier_auc=auc, verifier_recall=recall, usable_per_fold=per_fold,
                        warnings=warnings)
    return df, rep


def _jsonable(v: Any) -> Any:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return None
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, pd.Timestamp):
        return v.isoformat()
    return v


# ------------------------------------------------------------------------ sampler (prep step resample.jev_augment)
_ROWS: dict[str, pd.DataFrame] = {}
_ROWS_LOCK = threading.Lock()


def load_rows(path: str) -> pd.DataFrame:
    with _ROWS_LOCK:
        if path not in _ROWS:
            _ROWS[path] = pd.read_parquet(Path(path))
        return _ROWS[path]


def augment_resample(X: Any, y: Any, rows_path: str) -> tuple[Any, Any]:
    """imblearn FunctionSampler body. X is the raw feature frame of the rows being fitted, indexed by train
    position; synthetic rows join only when all their seeds are among those rows (CV fold safety)."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("resample.jev_augment must run on the raw feature frame (first pipeline step)")
    rows = load_rows(rows_path)
    if rows.empty:
        return X, y
    mask = usable_mask([list(s) for s in rows[SEEDS_COL]], set(X.index.tolist()))
    aug = rows.loc[mask]
    if aug.empty:
        return X, y
    add = pd.DataFrame({c: aug[c].to_numpy() if c in aug.columns else np.nan for c in X.columns})
    for c in X.columns:
        try:
            add[c] = add[c].astype(X[c].dtype)
        except (TypeError, ValueError):
            pass
    start = int(X.index.max()) + 1 if len(X) else 0
    add.index = pd.RangeIndex(start + 10_000_000, start + 10_000_000 + len(add))  # never collides with positions
    y_add = aug[Y_COL].to_numpy().astype(np.asarray(y).dtype)
    if isinstance(y, pd.Series):
        y_new: Any = pd.concat([y, pd.Series(y_add, index=add.index)])
    else:
        y_new = np.concatenate([np.asarray(y), y_add])
    return pd.concat([X, add]), y_new
