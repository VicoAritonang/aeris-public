"""Compare the Rust kernels (aeris_native) with the NumPy/sklearn fallbacks (ADR-0009).

    cd backend && uv run python native/bench.py [--rows 200000] [--cols 40]
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Callable

import numpy as np
import polars as pl

from aeris.core import accel
from aeris.data.profile import profile_dataset
from aeris.eval.metrics import all_metrics_for, clustering_scores, score_all
from aeris.eval.stats import bootstrap_metric_cis
from aeris.train import ensemble


def timed(fn: Callable[[], object]) -> float:
    t0 = time.perf_counter()
    fn()
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=200_000)
    ap.add_argument("--cols", type=int, default=40)
    args = ap.parse_args()
    if not accel.available():
        raise SystemExit("aeris_native is not installed: uv sync --extra dl --extra native")

    rng = np.random.default_rng(0)
    n, p = args.rows, args.cols
    X = rng.normal(size=(n, p))
    X[rng.random((n, p)) < 0.02] = np.nan
    cols = [np.ascontiguousarray(X[:, i]) for i in range(p)]
    df = pl.DataFrame({f"f{i}": X[:, i] for i in range(p)}).with_columns(pl.Series("y", rng.integers(0, 3, n)))
    k, c, m = 15, 3, 20_000
    y = rng.integers(0, c, m)
    members = [rng.dirichlet(np.ones(c), m) for _ in range(k)]
    folds = [(None, np.arange(i, m, 5)) for i in range(5)]
    metrics = all_metrics_for("multiclass")
    ci_metrics = ["f1_macro", "accuracy", "balanced_accuracy", "roc_auc_ovr"]
    Xc = rng.normal(size=(10_000, 10))
    labels = rng.integers(0, 4, 10_000)

    cases: list[tuple[str, Callable[[], object]]] = [
        (f"numeric summaries ({p} cols)", lambda: accel.numeric_summaries(cols)),
        ("pearson matrix", lambda: accel.corr_matrix(cols, "pearson")),
        ("spearman matrix", lambda: accel.corr_matrix(cols, "spearman")),
        ("score_all x50", lambda: [score_all(metrics, y, members[0].argmax(1), members[0], "multiclass", c)
                                   for _ in range(50)]),
        ("caruana f1_macro", lambda: ensemble.build("greedy_caruana", members, y, folds, "multiclass", "f1_macro", c)),
        ("profile_dataset", lambda: profile_dataset(df, "y")),
        ("bootstrap CIs (4 metrics)", lambda: bootstrap_metric_cis(ci_metrics, y, members[0].argmax(1), members[0],
                                                                    "multiclass", c, stratify=y)),
        ("silhouette (10k x 10)", lambda: clustering_scores(Xc, labels)),
    ]
    print(f"{'kernel':32} {'rust':>9} {'fallback':>9} {'speedup':>8}   ({n} rows, {accel.info()['threads']} threads)")
    native = accel._native
    for name, fn in cases:
        t_rust = timed(fn)
        accel._native = None
        try:
            t_ref = timed(fn)
        finally:
            accel._native = native
        print(f"{name:32} {t_rust:8.3f}s {t_ref:8.3f}s {t_ref / t_rust:7.1f}x")


if __name__ == "__main__":
    main()
