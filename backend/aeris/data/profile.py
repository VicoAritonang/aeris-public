"""Dataset profiler (docs/04 §2). Produces an LLM-friendly JSON profile."""

from __future__ import annotations

import math
import re
from typing import Literal

import numpy as np
import polars as pl
from pydantic import BaseModel, Field
from scipy import stats as sstats

from aeris.core import accel
from aeris.core.pdutils import is_cat_like

InferredType = Literal["numeric", "integer", "categorical", "boolean", "datetime", "text", "id", "constant"]

UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
LEAKY_NAME_RE = re.compile(r"(_after$|^outcome|^result|_final$|_flag_final$|^label_|^target_|_target$)", re.I)


class NumericStats(BaseModel):
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    p01: float | None = None
    p25: float | None = None
    p50: float | None = None
    p75: float | None = None
    p99: float | None = None
    max: float | None = None
    skew: float | None = None
    kurtosis: float | None = None
    zeros_pct: float = 0.0
    outliers_iqr: int = 0
    outliers_z: int = 0


class CategoricalStats(BaseModel):
    top: list[tuple[str, int]] = Field(default_factory=list)
    rare_levels_count: int = 0
    entropy: float = 0.0


class TextStats(BaseModel):
    avg_len: float = 0.0
    avg_tokens: float = 0.0


class DatetimeStats(BaseModel):
    min: str | None = None
    max: str | None = None


class ColumnProfile(BaseModel):
    name: str
    inferred_type: InferredType
    dtype: str
    missing: int
    missing_pct: float
    unique: int
    unique_pct: float
    numeric: NumericStats | None = None
    categorical: CategoricalStats | None = None
    text: TextStats | None = None
    datetime: DatetimeStats | None = None


class TargetProfile(BaseModel):
    name: str
    kind: Literal["categorical", "numeric"]
    class_counts: dict[str, int] | None = None
    imbalance_ratio: float | None = None
    n_classes: int | None = None
    numeric: NumericStats | None = None
    suggested_task: Literal["binary", "multiclass", "regression"]


class CorrPair(BaseModel):
    a: str
    b: str
    value: float
    method: str


class MIScore(BaseModel):
    feature: str
    score: float


class CorrelationSummary(BaseModel):
    top_pairs: list[CorrPair] = Field(default_factory=list)
    mutual_info: list[MIScore] = Field(default_factory=list)


class OrderingCheck(BaseModel):
    ordered: bool
    target_runs_pvalue: float | None = None
    target_runs: int | None = None
    expected_runs: float | None = None
    monotonic_columns: list[str] = Field(default_factory=list)
    high_autocorr_columns: list[str] = Field(default_factory=list)
    detail: str = ""


class LeakageHint(BaseModel):
    column: str
    reason: str


class DatasetProfile(BaseModel):
    n_rows: int
    n_cols: int
    memory_mb: float
    duplicate_rows: int
    duplicate_rows_excluding_target: int
    conflicting_duplicates: int
    columns: list[ColumnProfile]
    target: TargetProfile | None
    correlations: CorrelationSummary
    ordering: OrderingCheck
    suspected_ids: list[str]
    suspected_leakage: list[LeakageHint]
    warnings: list[str]

    def column(self, name: str) -> ColumnProfile | None:
        return next((c for c in self.columns if c.name == name), None)

    def feature_types(self) -> dict[str, str]:
        return {c.name: c.inferred_type for c in self.columns}


def _f(x: object) -> float | None:
    try:
        v = float(x)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) or math.isinf(v) else round(v, 6)


def _as_f64(s: pl.Series) -> np.ndarray:
    """Float64 values with nulls as NaN (accel kernels skip non-finite values)."""
    return s.cast(pl.Float64).to_numpy()


def _stats_model(r: dict[str, float] | None) -> NumericStats:
    if r is None:
        return NumericStats()
    n, std = r["n"], r["std"]
    return NumericStats(
        mean=_f(r["mean"]), std=_f(std), min=_f(r["min"]), p01=_f(r["p01"]), p25=_f(r["p25"]), p50=_f(r["p50"]),
        p75=_f(r["p75"]), p99=_f(r["p99"]), max=_f(r["max"]),
        skew=_f(r["skew"]) if n > 2 and std > 0 else 0.0,
        kurtosis=_f(r["kurtosis"]) if n > 3 and std > 0 else 0.0,
        zeros_pct=round(r["zeros"] / n * 100, 3),
        outliers_iqr=int(r["outliers_iqr"]), outliers_z=int(r["outliers_z"]),
    )


def _numeric_stats(s: pl.Series) -> NumericStats:
    return _stats_model(accel.numeric_summaries([_as_f64(s)])[0])


def _cat_stats(s: pl.Series, n: int) -> CategoricalStats:
    vc = s.drop_nulls().cast(pl.String).value_counts(sort=True)
    vals = vc.get_column(vc.columns[0]).to_list()
    cnts = vc.get_column(vc.columns[1]).to_list()
    total = max(1, sum(cnts))
    probs = np.array(cnts, dtype=float) / total
    ent = float(-(probs * np.log2(probs + 1e-12)).sum()) if len(probs) else 0.0
    rare = int(sum(1 for c in cnts if c / max(1, n) < 0.01))
    return CategoricalStats(top=[(str(v), int(c)) for v, c in zip(vals[:10], cnts[:10], strict=False)],
                            rare_levels_count=rare, entropy=round(ent, 4))


DATE_HINT_RE = re.compile(r"\d{1,4}[-/.]\d{1,2}[-/.]\d{1,4}")


def _looks_datetime(sample: list[str]) -> bool:
    head = sample[:200]
    if sum(1 for v in head if DATE_HINT_RE.search(v)) < 0.9 * len(head):
        return False
    import pandas as pd

    parsed = pd.to_datetime(pd.Series(head), errors="coerce", format="mixed")
    return bool(parsed.notna().mean() > 0.9)


def infer_type(s: pl.Series, n: int) -> InferredType:
    nn = s.drop_nulls()
    uniq = nn.n_unique() if nn.len() else 0
    if uniq <= 1:
        return "constant"
    dt = s.dtype
    if dt == pl.Boolean:
        return "boolean"
    if dt.is_temporal():
        return "datetime"
    if dt.is_numeric():
        if dt.is_integer():
            arr = nn.to_numpy()
            if uniq == nn.len() and nn.len() > 20 and (np.all(np.diff(arr) == 1) or np.all(np.diff(arr) > 0)):
                return "id"
            if uniq == 2:
                return "boolean"
            if uniq <= 20 and uniq / max(1, n) <= 0.05:
                return "categorical"
            return "integer"
        return "numeric"
    # strings
    ss = nn.cast(pl.String)
    sample = ss.head(2000).to_list()
    if sample and sum(1 for v in sample if UUID_RE.match(v)) / len(sample) > 0.9:
        return "id"
    if sample and _looks_datetime(sample):
        return "datetime"
    avg_len = float(ss.str.len_chars().mean() or 0)  # type: ignore[arg-type]
    if uniq / max(1, nn.len()) > 0.5 and avg_len > 30:
        return "text"
    if uniq == nn.len() and nn.len() > 50:
        return "id"
    if uniq == 2:
        return "boolean"
    return "categorical"


def _runs_test(codes: np.ndarray) -> tuple[int, float, float]:
    """Generalized Wald-Wolfowitz runs test for k categories. Returns runs, expected, p-value (two-sided)."""
    n = codes.size
    runs = int(1 + np.count_nonzero(codes[1:] != codes[:-1]))
    _, counts = np.unique(codes, return_counts=True)
    p = counts / n
    mu = n * (1 - (p**2).sum()) + 1
    # variance under random permutation (approximation from multi-category runs test)
    s2 = (p**2).sum()
    s3 = (p**3).sum()
    var = n * (s2 - 2 * s3 + s2**2) if n > 1 else 0.0
    var = max(var, 1e-9)
    z = (runs - mu) / math.sqrt(var)
    pval = float(2 * sstats.norm.sf(abs(z)))
    return runs, float(mu), pval


def ordering_check(df: pl.DataFrame, target: str | None, types: dict[str, str]) -> OrderingCheck:
    n = df.height
    if n < 10:
        return OrderingCheck(ordered=False, detail="too few rows")
    runs = expected = pval = None
    ordered = False
    details = []
    if target and target in df.columns:
        t = df.get_column(target)
        if types.get(target) in ("categorical", "boolean") or not t.dtype.is_numeric() or t.n_unique() <= 20:
            codes = t.cast(pl.String).fill_null("__null__").to_numpy()
            _, codes = np.unique(codes, return_inverse=True)
            runs, expected, pval = _runs_test(codes)
            if pval < 1e-3 and runs < expected:
                ordered = True
                details.append(f"target forms {runs} runs vs {expected:.1f} expected if shuffled (p={pval:.2e}): rows are grouped/sorted by target")
        else:
            arr = t.cast(pl.Float64).fill_null(strategy="forward").to_numpy()
            if np.isfinite(arr).all() and arr.std() > 0:
                ac = float(np.corrcoef(arr[:-1], arr[1:])[0, 1])
                if abs(ac) > 0.5:
                    ordered = True
                    details.append(f"target lag-1 autocorrelation {ac:.2f}: rows are ordered by target")
    monotonic, high_ac = [], []
    cand = [c for c in df.columns if c != target and types.get(c) in ("numeric", "integer")]
    for c, (eligible, mono, ac) in zip(cand, accel.ordering_signals([_as_f64(df.get_column(c)) for c in cand]),
                                       strict=True):
        if not eligible:
            continue
        if mono:
            monotonic.append(c)
        elif abs(ac) > 0.5:
            high_ac.append(c)
    if high_ac:
        details.append(f"high lag-1 autocorrelation in {high_ac[:5]}")
        ordered = True
    return OrderingCheck(ordered=ordered, target_runs_pvalue=pval, target_runs=runs, expected_runs=expected,
                         monotonic_columns=monotonic, high_autocorr_columns=high_ac, detail="; ".join(details))


def _target_profile(s: pl.Series, ctype: str) -> TargetProfile:
    nn = s.drop_nulls()
    uniq = nn.n_unique()
    is_cat = ctype in ("categorical", "boolean", "constant") or not s.dtype.is_numeric() or (
        s.dtype.is_integer() and uniq <= 20)
    if is_cat:
        vc = nn.cast(pl.String).value_counts(sort=True)
        counts = {str(k): int(v) for k, v in zip(vc.get_column(vc.columns[0]).to_list(),
                                                 vc.get_column(vc.columns[1]).to_list(), strict=False)}
        vals = list(counts.values())
        ratio = round(max(vals) / max(1, min(vals)), 3) if vals else None
        return TargetProfile(name=s.name, kind="categorical", class_counts=counts, imbalance_ratio=ratio,
                             n_classes=len(counts), suggested_task="binary" if len(counts) == 2 else "multiclass")
    return TargetProfile(name=s.name, kind="numeric", numeric=_numeric_stats(s), suggested_task="regression")


def _mutual_info(pdf, target: str, feature_types: dict[str, str], task: str, seed: int) -> list[MIScore]:
    feats = [c for c, t in feature_types.items() if c != target and t in ("numeric", "integer", "categorical", "boolean")]
    if not feats:
        return []
    sub = pdf[[*feats, target]].dropna(subset=[target])
    if len(sub) > 50_000:
        sub = sub.sample(50_000, random_state=seed)
    X = sub[feats].copy()
    discrete = []
    for c in feats:
        if feature_types[c] in ("categorical", "boolean") or is_cat_like(X[c]):
            X[c] = X[c].astype("category").cat.codes
            discrete.append(True)
        else:
            X[c] = X[c].astype(float).fillna(X[c].astype(float).median())
            discrete.append(False)
    y = sub[target]
    try:
        if task == "regression":
            mi = accel.mutual_info(X.values, y.astype(float).values, discrete, False, seed)
        else:
            mi = accel.mutual_info(X.values, y.astype(str).values, discrete, True, seed)
    except Exception:
        return []
    out = [MIScore(feature=f, score=round(float(v), 4)) for f, v in zip(feats, mi, strict=True)]
    return sorted(out, key=lambda m: -m.score)


def profile_dataset(df: pl.DataFrame, target: str | None = None, sample_rows: int | None = None,
                    seed: int = 42) -> DatasetProfile:
    from aeris.data.io import to_pandas

    warnings: list[str] = []
    full = df
    if sample_rows and df.height > sample_rows:
        df = df.sample(sample_rows, seed=seed)
        warnings.append(f"profile computed on a {sample_rows}-row sample (ordering check uses all rows)")
    n = df.height
    cols: list[ColumnProfile] = []
    types: dict[str, str] = {}
    numeric_cols: list[tuple[ColumnProfile, pl.Series]] = []
    for c in df.columns:
        s = df.get_column(c)
        t = infer_type(s, n)
        types[c] = t
        miss = s.null_count()
        if s.dtype.is_float():
            miss += int(s.is_nan().sum() or 0)
        uniq = s.drop_nulls().n_unique()
        cp = ColumnProfile(name=c, inferred_type=t, dtype=str(s.dtype), missing=miss,
                           missing_pct=round(100 * miss / max(1, n), 3), unique=uniq,
                           unique_pct=round(100 * uniq / max(1, n), 3))
        if s.dtype.is_numeric() and t not in ("id",):
            numeric_cols.append((cp, s))  # summarized below in one (parallel) batch
        if t in ("categorical", "boolean") or (not s.dtype.is_numeric() and t != "text"):
            cp.categorical = _cat_stats(s, n)
        if t == "text":
            ss = s.drop_nulls().cast(pl.String)
            cp.text = TextStats(avg_len=round(float(ss.str.len_chars().mean() or 0), 2),  # type: ignore[arg-type]
                                avg_tokens=round(float(ss.str.split(" ").list.len().mean() or 0), 2))  # type: ignore[arg-type]
        if t == "datetime":
            cp.datetime = DatetimeStats(min=str(s.drop_nulls().min()), max=str(s.drop_nulls().max()))
        cols.append(cp)
        if cp.missing_pct > 40:
            warnings.append(f"column {c!r} has {cp.missing_pct:.1f}% missing values")
        if t == "constant":
            warnings.append(f"column {c!r} is constant")

    for (cp, _), r in zip(numeric_cols, accel.numeric_summaries([_as_f64(s) for _, s in numeric_cols]), strict=True):
        cp.numeric = _stats_model(r)

    dup = df.height - df.unique().height
    if target and target in df.columns:
        feats = [c for c in df.columns if c != target]
        dup_x = df.height - df.unique(subset=feats).height if feats else 0
        g = df.group_by(feats).agg(pl.col(target).n_unique().alias("_nu")) if feats else None
        conflicting = int(g.filter(pl.col("_nu") > 1).height) if g is not None else 0
    else:
        dup_x, conflicting = dup, 0
    if dup:
        warnings.append(f"{dup} exact duplicate rows")
    if conflicting:
        warnings.append(f"{conflicting} feature combinations appear with different target values (label noise)")

    tprof = _target_profile(df.get_column(target), types[target]) if target and target in df.columns else None
    if tprof and target and df.get_column(target).null_count():
        warnings.append(f"target has {df.get_column(target).null_count()} missing values (rows will be dropped)")
    if tprof and tprof.imbalance_ratio and tprof.imbalance_ratio > 3:
        warnings.append(f"class imbalance ratio {tprof.imbalance_ratio}")

    pairs: list[CorrPair] = []
    num_cols = [c for c, t in types.items() if t in ("numeric", "integer") and c != target]
    if len(num_cols) >= 2:
        num_arrays = [_as_f64(df.get_column(c)) for c in num_cols]
        for method in ("pearson", "spearman"):
            cm = accel.corr_matrix(num_arrays, method)
            iu = np.triu_indices(len(num_cols), 1)
            vals = cm[iu]
            order = np.argsort(-np.abs(np.nan_to_num(vals)))[:20]
            for k in order:
                i, j = iu[0][k], iu[1][k]
                if np.isfinite(cm[i, j]):
                    pairs.append(CorrPair(a=num_cols[i], b=num_cols[j], value=round(float(cm[i, j]), 4), method=method))
    mi = []
    if tprof:
        # only the columns mutual information can use go through the pandas conversion
        mi_cols = [c for c, t in types.items() if c == target or t in ("numeric", "integer", "categorical", "boolean")]
        mi = _mutual_info(to_pandas(df.select(mi_cols)), target, types, tprof.suggested_task, seed)  # type: ignore[arg-type]

    suspected_ids = [c for c, t in types.items() if t == "id"]
    leak: list[LeakageHint] = []
    for c in df.columns:
        if c == target:
            continue
        if LEAKY_NAME_RE.search(c) or (target and len(target) > 3 and target.lower() in c.lower()):
            leak.append(LeakageHint(column=c, reason="column name suggests post-outcome or target-derived information"))
    ordering = ordering_check(full, target, types)
    if ordering.ordered:
        warnings.append("rows appear ordered (" + ordering.detail + "); CV must shuffle unless this is a time series")

    mem = float(df.estimated_size("mb"))
    return DatasetProfile(n_rows=n, n_cols=df.width, memory_mb=round(mem, 3), duplicate_rows=dup,
                          duplicate_rows_excluding_target=dup_x, conflicting_duplicates=conflicting, columns=cols,
                          target=tprof, correlations=CorrelationSummary(top_pairs=pairs[:20], mutual_info=mi),
                          ordering=ordering, suspected_ids=suspected_ids, suspected_leakage=leak, warnings=warnings)


def compact_profile(p: DatasetProfile, max_cols: int = 40) -> dict:
    """Token-efficient view for LLM context (docs/06 §5)."""
    rows = []
    for c in p.columns[:max_cols]:
        r: dict = {"name": c.name, "type": c.inferred_type, "missing_pct": c.missing_pct, "unique": c.unique}
        if c.numeric and c.numeric.mean is not None:
            r.update({"mean": c.numeric.mean, "std": c.numeric.std, "min": c.numeric.min, "max": c.numeric.max,
                      "skew": c.numeric.skew, "outliers_iqr": c.numeric.outliers_iqr})
        if c.categorical and c.inferred_type in ("categorical", "boolean"):
            r["top"] = c.categorical.top[:5]
        rows.append(r)
    return {
        "n_rows": p.n_rows, "n_cols": p.n_cols, "duplicate_rows": p.duplicate_rows,
        "conflicting_duplicates": p.conflicting_duplicates, "columns": rows,
        "target": p.target.model_dump(exclude_none=True) if p.target else None,
        "top_correlations": [x.model_dump() for x in p.correlations.top_pairs if x.method == "pearson"][:8],
        "mutual_info": [m.model_dump() for m in p.correlations.mutual_info[:10]],
        "ordering": p.ordering.model_dump(), "suspected_ids": p.suspected_ids,
        "suspected_leakage": [x.model_dump() for x in p.suspected_leakage], "warnings": p.warnings,
    }
