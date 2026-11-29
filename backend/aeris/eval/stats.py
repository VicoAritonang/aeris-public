"""Statistical comparison of trials on identical folds (docs/08 §4)."""

from __future__ import annotations

import math
from collections.abc import Iterator

import numpy as np
from scipy import stats as sstats

from aeris.core import accel


def corrected_resampled_ttest(a: list[float], b: list[float], n_train: int, n_test: int) -> tuple[float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-test. Returns (t, two-sided p)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    d = d[np.isfinite(d)]
    k = len(d)
    if k < 2:
        return 0.0, 1.0
    mean = d.mean()
    var = d.var(ddof=1)
    if var <= 1e-15:
        return (math.inf if mean != 0 else 0.0), (0.0 if mean != 0 else 1.0)
    corr = 1.0 / k + n_test / max(1, n_train)
    t = mean / math.sqrt(corr * var)
    p = 2 * sstats.t.sf(abs(t), df=k - 1)
    return float(t), float(p)


def friedman_nemenyi(scores: dict[str, list[float]], higher_better: bool = True) -> dict:
    names = list(scores)
    mat = np.array([scores[n] for n in names], dtype=float).T  # folds x models
    mat = mat[np.all(np.isfinite(mat), axis=1)]
    k = len(names)
    n = mat.shape[0]
    if k < 3 or n < 2:
        return {"applicable": False}
    ranks = np.apply_along_axis(lambda r: sstats.rankdata(-r if higher_better else r), 1, mat)
    avg = ranks.mean(0)
    stat, p = sstats.friedmanchisquare(*[mat[:, i] for i in range(k)])
    # Nemenyi critical difference (alpha=0.05), q values for k up to 10
    q05 = {2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850, 7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164}
    cd = q05.get(min(k, 10), 3.164) * math.sqrt(k * (k + 1) / (6 * n))
    return {"applicable": True, "friedman_stat": float(stat), "p_value": float(p), "critical_difference": float(cd),
            "avg_ranks": {nm: float(r) for nm, r in zip(names, avg, strict=True)}}


def _resample_indices(n: int, n_boot: int, seed: int, stratify: np.ndarray | None) -> Iterator[np.ndarray]:
    """Bootstrap row draws. The RNG stream is part of the contract: a seed always gives the same resamples."""
    rng = np.random.default_rng(seed)
    groups = [np.where(stratify == c)[0] for c in np.unique(stratify)] if stratify is not None else None
    for _ in range(n_boot):
        if groups is not None:
            yield np.concatenate([rng.choice(g, len(g), replace=True) for g in groups])
        else:
            yield rng.integers(0, n, n)


def _percentile_ci(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return (float("nan"), float("nan"))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def bootstrap_ci(fn, y_true: np.ndarray, *arrays: np.ndarray, n_boot: int = 1000, seed: int = 0,
                 stratify: np.ndarray | None = None) -> tuple[float, float]:
    vals = []
    for idx in _resample_indices(len(y_true), n_boot, seed, stratify):
        try:
            v = fn(y_true[idx], *[a[idx] if a is not None else None for a in arrays])
        except Exception:
            continue
        if v is not None and np.isfinite(v):
            vals.append(v)
    return _percentile_ci(vals)


def bootstrap_metric_cis(metrics: list[str], y_true: np.ndarray, pred: np.ndarray, proba: np.ndarray | None,
                         task: str, n_classes: int | None = None, pos_index: int = 1, n_boot: int = 1000,
                         seed: int = 0, stratify: np.ndarray | None = None) -> dict[str, tuple[float, float]]:
    """`bootstrap_ci` of several `aeris.eval.metrics.score` metrics at once (same resamples per seed).

    Resamples go to the native kernel in chunks (`accel.bootstrap_scores`); cells it does not cover, or
    every cell without the extension, are scored in Python, so the result equals per-metric `bootstrap_ci`."""
    from aeris.eval.metrics import score

    y_true, pred = np.asarray(y_true), np.asarray(pred)
    vals: dict[str, list[float]] = {m: [] for m in metrics}
    chunk = max(1, min(128, 2_000_000 // max(1, len(y_true))))  # index block stays around 16 MB
    batch: list[np.ndarray] = []

    def flush() -> None:
        res = accel.bootstrap_scores(metrics, task, y_true, pred, proba, np.stack(batch), n_classes, pos_index)
        for i, idx in enumerate(batch):
            for j, m in enumerate(metrics):
                v = res[j][i] if res is not None else None
                if v is None:
                    v = score(m, y_true[idx], pred[idx], proba[idx] if proba is not None else None, task, n_classes,
                              pos_index)
                if np.isfinite(v):
                    vals[m].append(v)
        batch.clear()

    for idx in _resample_indices(len(y_true), n_boot, seed, stratify):
        batch.append(idx)
        if len(batch) == chunk:
            flush()
    if batch:
        flush()
    return {m: _percentile_ci(v) for m, v in vals.items()}
