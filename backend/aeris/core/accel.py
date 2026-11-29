"""Optional Rust kernels (`aeris_native`, ADR-0009) behind NumPy/sklearn fallbacks.

Engine code calls these helpers and never imports `aeris_native` directly. The extension is an optional
extra (`uv sync --extra native`, needs a Rust toolchain); without it every helper runs the reference
implementation below. `AERIS_NATIVE=0` forces the fallbacks (parity tests, debugging). The native and
fallback paths return the same values up to float rounding (tests/unit/test_native.py).
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from types import ModuleType

import numpy as np

STAT_KEYS = ("n", "mean", "std", "min", "p01", "p25", "p50", "p75", "p99", "max", "skew", "kurtosis",
             "zeros", "outliers_iqr", "outliers_z")


def _load() -> ModuleType | None:
    if os.environ.get("AERIS_NATIVE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    try:
        import aeris_native
    except ImportError:
        return None
    return aeris_native


_native = _load()


def available() -> bool:
    return _native is not None


def info() -> dict[str, object]:
    if _native is None:
        return {"available": False}
    return {"available": True, "version": _native.__version__, "threads": _native.num_threads()}


def _f64(a: object) -> np.ndarray:
    return np.ascontiguousarray(a, dtype=np.float64).ravel()


def _int64(a: object) -> np.ndarray | None:
    arr = np.asarray(a)
    if arr.ndim != 1 or not np.issubdtype(arr.dtype, np.integer):
        return None
    return np.ascontiguousarray(arr, dtype=np.int64)


# ----------------------------------------------------------------------------- column statistics

def _numeric_summary_np(x: np.ndarray) -> dict[str, float] | None:
    from scipy import stats as sstats

    arr = x[np.isfinite(x)]
    if arr.size == 0:
        return None
    q = np.quantile(arr, [0.01, 0.25, 0.5, 0.75, 0.99])
    iqr = q[3] - q[1]
    lo, hi = q[1] - 1.5 * iqr, q[3] + 1.5 * iqr
    mean = float(arr.mean())
    std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
    return {
        "n": float(arr.size), "mean": mean, "std": std, "min": float(arr.min()),
        "p01": float(q[0]), "p25": float(q[1]), "p50": float(q[2]), "p75": float(q[3]), "p99": float(q[4]),
        "max": float(arr.max()),
        "skew": float(sstats.skew(arr)) if arr.size > 2 and std > 0 else float("nan"),
        "kurtosis": float(sstats.kurtosis(arr)) if arr.size > 3 and std > 0 else float("nan"),
        "zeros": float((arr == 0).sum()), "outliers_iqr": float(((arr < lo) | (arr > hi)).sum()),
        "outliers_z": float((np.abs((arr - mean) / std) > 3).sum()) if std > 0 else 0.0,
    }


def numeric_summaries(columns: Sequence[np.ndarray]) -> list[dict[str, float] | None]:
    """Summary of the finite values of each column (None if a column has none). Keys: STAT_KEYS;
    std uses ddof=1, quantiles are linear, skew/kurtosis are scipy's biased skew and Fisher kurtosis."""
    cols = [_f64(c) for c in columns]
    if _native is not None:
        return [None if r is None else dict(zip(STAT_KEYS, r, strict=True)) for r in _native.numeric_stats_many(cols)]
    return [_numeric_summary_np(c) for c in cols]


def _ordering_np(x: np.ndarray) -> tuple[bool, bool, float]:
    if x.size < 2 or not np.isfinite(x).all() or (x == x[0]).all():
        return False, False, float("nan")
    d = np.diff(x)
    if (d >= 0).all() or (d <= 0).all():
        return True, True, float("nan")
    return True, False, float(np.corrcoef(x[:-1], x[1:])[0, 1])


def ordering_signals(columns: Sequence[np.ndarray]) -> list[tuple[bool, bool, float]]:
    """Per column (eligible, monotonic, lag-1 autocorrelation). Eligible = all finite and not constant;
    the autocorrelation is NaN for monotonic or ineligible columns."""
    cols = [_f64(c) for c in columns]
    if _native is not None:
        return list(_native.ordering_signals_many(cols))
    return [_ordering_np(c) for c in cols]


def corr_matrix(columns: Sequence[np.ndarray], method: str = "pearson") -> np.ndarray:
    """Pairwise-complete correlation matrix with pandas `DataFrame.corr` semantics."""
    cols = [_f64(c) for c in columns]
    if not cols:
        return np.zeros((0, 0))
    if _native is not None:
        return np.asarray(_native.corr_matrix(cols, method))
    import pandas as pd

    return pd.DataFrame({i: c for i, c in enumerate(cols)}).corr(method=method).to_numpy()  # type: ignore[arg-type]


def mutual_info(X: np.ndarray, y: np.ndarray, discrete: list[bool], discrete_target: bool, seed: int,
                n_neighbors: int = 3) -> np.ndarray:
    """sklearn `mutual_info_classif` (discrete_target) / `mutual_info_regression` with `random_state=seed`.

    The native path repeats sklearn's preprocessing (scale continuous columns, add the seeded 1e-10 noise)
    and only moves the k-NN estimators (Ross / Kraskov) to Rust, so the estimates match sklearn's."""
    from sklearn.feature_selection import mutual_info_classif, mutual_info_regression

    fn = mutual_info_classif if discrete_target else mutual_info_regression
    if _native is None:
        return np.asarray(fn(X, y, discrete_features=discrete, n_neighbors=n_neighbors, random_state=seed))
    from sklearn.metrics import mutual_info_score
    from sklearn.preprocessing import scale
    from sklearn.utils import check_random_state, check_X_y
    from sklearn.utils.multiclass import check_classification_targets

    if discrete_target:
        check_classification_targets(y)
    X0, y0 = X, y
    X, y = check_X_y(X, y, y_numeric=not discrete_target)
    n, p = X.shape
    dmask = np.asarray(discrete, dtype=bool)
    cmask = ~dmask
    rng = check_random_state(seed)
    if cmask.any():
        X = X.astype(np.float64, copy=True)
        X[:, cmask] = scale(X[:, cmask], with_mean=False, copy=False)
        means = np.maximum(1, np.mean(np.abs(X[:, cmask]), axis=0))
        X[:, cmask] += 1e-10 * means * rng.standard_normal(size=(n, int(cmask.sum())))
    if not discrete_target:
        y = scale(y, with_mean=False)
        y = y + 1e-10 * np.maximum(1, np.mean(np.abs(y))) * rng.standard_normal(size=n)

    def codes(v: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(np.unique(v, return_inverse=True)[1].ravel(), dtype=np.int64)

    mi = np.zeros(p)
    cd_idx = [j for j in range(p) if dmask[j] != discrete_target]  # exactly one side discrete
    cc_idx = [j for j in range(p) if not dmask[j] and not discrete_target]
    if cd_idx:
        if discrete_target:  # continuous feature, discrete target
            yc = codes(y)
            res = _native.mutual_info_cd_many([_f64(X[:, j]) for j in cd_idx], [yc] * len(cd_idx), n_neighbors)
        else:  # discrete feature, continuous target
            yf = _f64(y)
            res = _native.mutual_info_cd_many([yf] * len(cd_idx), [codes(X[:, j]) for j in cd_idx], n_neighbors)
        mi[cd_idx] = res
    if cc_idx:
        yf = _f64(y)
        mi[cc_idx] = _native.mutual_info_cc_many([_f64(X[:, j]) for j in cc_idx], [yf] * len(cc_idx), n_neighbors)
    for j in range(p):
        if dmask[j] and discrete_target:
            mi[j] = mutual_info_score(X[:, j], y)
    if not np.isfinite(mi).all():  # a case sklearn rejects: let it raise its own error
        return np.asarray(fn(X0, y0, discrete_features=discrete, n_neighbors=n_neighbors, random_state=seed))
    return mi


# ----------------------------------------------------------------------------- metrics

def score_classification(metric: str, y_true: object, pred: object, proba: object | None,
                         n_classes: int | None, pos_index: int) -> float | None:
    """Native fast path of `aeris.eval.metrics.score`; None = use the sklearn path."""
    if _native is None:
        return None
    y, p = _int64(y_true), _int64(pred)
    if y is None or p is None:
        return None
    pb = None
    if proba is not None:
        pb = np.ascontiguousarray(proba, dtype=np.float64)
        if pb.ndim != 2:
            return None
    res = _native.score_classification(metric, y, p, pb, n_classes or None, int(pos_index))
    return None if res is None else float(res)


def score_regression(metric: str, y_true: np.ndarray, pred: np.ndarray) -> float | None:
    if _native is None:
        return None
    res = _native.score_regression(metric, _f64(y_true), _f64(pred))
    return None if res is None else float(res)


def caruana_counts(member_oofs: Sequence[np.ndarray], y: np.ndarray, task: str, metric: str, direction: float,
                   iterations: int, n_classes: int | None, pos_index: int) -> np.ndarray | None:
    """Selection counts of greedy Caruana ensembling (see aeris.train.ensemble.build); None = not covered."""
    if _native is None or not member_oofs:
        return None
    n = len(y)
    members = np.ascontiguousarray(np.stack([np.asarray(m, dtype=np.float64).reshape(n, -1) for m in member_oofs]))
    if task == "regression":
        res = _native.caruana_select(members, metric, float(direction), int(iterations), y_reg=_f64(y))
    else:
        yc = _int64(y)
        if yc is None:
            return None
        res = _native.caruana_select(members, metric, float(direction), int(iterations), y_cls=yc,
                                     n_classes=n_classes or None, pos_index=int(pos_index))
    return None if res is None else np.asarray(res, dtype=float)


def bootstrap_scores(metrics: Sequence[str], task: str, y_true: object, pred: object, proba: object | None,
                     idx: np.ndarray, n_classes: int | None, pos_index: int) -> list[list[float | None]] | None:
    """`aeris.eval.metrics.score` of each metric on each bootstrap resample (rows of `idx`), out[metric][resample].

    A cell is None where the native kernel does not cover the case; the caller scores it with the Python
    path. Returns None when the extension is missing or the inputs need the sklearn path entirely."""
    if _native is None:
        return None
    ix = np.ascontiguousarray(idx, dtype=np.int64)
    if ix.ndim != 2:
        return None
    if task == "regression":
        return list(_native.bootstrap_scores(list(metrics), ix, y_reg=_f64(y_true), pred_reg=_f64(pred)))
    y, p = _int64(y_true), _int64(pred)
    if y is None or p is None:
        return None
    pb = None
    if proba is not None:
        pb = np.ascontiguousarray(proba, dtype=np.float64)
        if pb.ndim != 2:
            return None
    return list(_native.bootstrap_scores(list(metrics), ix, y_cls=y, pred_cls=p, proba=pb,
                                         n_classes=n_classes or None, pos_index=int(pos_index)))


# ----------------------------------------------------------------------------- clustering

def silhouette_score(X: np.ndarray, labels: np.ndarray) -> float:
    """sklearn `silhouette_score(X, labels)` with the euclidean metric (raises sklearn's errors)."""
    if _native is not None and isinstance(X, np.ndarray) and X.ndim == 2:
        lab = np.asarray(labels).ravel()
        if lab.size == X.shape[0]:
            codes = np.ascontiguousarray(np.unique(lab, return_inverse=True)[1].ravel(), dtype=np.int64)
            res = _native.silhouette(np.ascontiguousarray(X, dtype=np.float64), codes)
            if res is not None:
                return float(res)
    from sklearn.metrics import silhouette_score as sk_silhouette

    return float(sk_silhouette(X, labels))
