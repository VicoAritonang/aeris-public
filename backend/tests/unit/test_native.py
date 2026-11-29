"""Parity of the optional Rust kernels (aeris_native, ADR-0009) with the NumPy/sklearn reference paths."""

from __future__ import annotations

import math
import os

import numpy as np
import polars as pl
import pytest

from aeris.core import accel
from aeris.data.profile import profile_dataset
from aeris.eval import metrics as M
from aeris.train import ensemble

needs_native = pytest.mark.skipif(not accel.available(), reason="aeris_native not built (uv sync --extra native)")


@pytest.fixture
def fallback(monkeypatch):
    """Run the reference implementation regardless of the extension."""
    def run(fn, *a, **k):
        with monkeypatch.context() as m:
            m.setattr(accel, "_native", None)
            return fn(*a, **k)
    return run


def _close(a: float | None, b: float | None, tol: float = 1e-9) -> bool:
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return math.isclose(a, b, rel_tol=tol, abs_tol=tol)


def _columns(rng: np.random.Generator, n: int = 3000) -> list[np.ndarray]:
    a = rng.normal(size=n)
    a[rng.random(n) < 0.1] = np.nan
    b = rng.integers(0, 5, n).astype(float)  # heavy ties
    c = a * 2 + rng.normal(scale=0.1, size=n)
    c[rng.random(n) < 0.2] = np.nan  # different missing pattern than a
    d = np.full(n, 3.0)  # constant
    e = rng.exponential(size=n)
    e[:5] = np.inf
    return [a, b, c, d, e, np.arange(n, dtype=float)]


def test_fallback_runs_without_extension(fallback):
    rng = np.random.default_rng(0)
    cols = _columns(rng)
    assert len(fallback(accel.numeric_summaries, cols)) == len(cols)
    assert fallback(accel.corr_matrix, cols, "spearman").shape == (len(cols), len(cols))
    assert fallback(accel.score_classification, "accuracy", np.zeros(3, int), np.zeros(3, int), None, 2, 1) is None


@needs_native
def test_numeric_summaries_parity(fallback):
    rng = np.random.default_rng(1)
    cols = [*_columns(rng), np.array([np.nan, np.nan]), np.array([7.0]), np.array([1.0, 1.0, 2.0])]
    nat = accel.numeric_summaries(cols)
    ref = fallback(accel.numeric_summaries, cols)
    for r_nat, r_ref in zip(nat, ref, strict=True):
        if r_ref is None:
            assert r_nat is None
            continue
        assert r_nat is not None
        n, std = r_ref["n"], r_ref["std"]
        for key in accel.STAT_KEYS:
            if (key == "skew" and not (n > 2 and std > 0)) or (key == "kurtosis" and not (n > 3 and std > 0)):
                continue  # undefined: the profiler reports 0.0 on both paths
            assert _close(r_nat[key], r_ref[key], 1e-7), (key, r_nat[key], r_ref[key])


@needs_native
def test_ordering_signals_parity(fallback):
    rng = np.random.default_rng(2)
    walk = np.cumsum(rng.normal(size=500))
    cols = [walk, np.sort(rng.normal(size=500)), rng.normal(size=500), np.full(500, 1.0),
            np.r_[np.nan, rng.normal(size=499)], np.arange(500, 0, -1, dtype=float)]
    for (e1, m1, a1), (e2, m2, a2) in zip(accel.ordering_signals(cols), fallback(accel.ordering_signals, cols),
                                          strict=True):
        assert (e1, m1) == (e2, m2)
        assert _close(a1, a2)


@needs_native
@pytest.mark.parametrize("method", ["pearson", "spearman"])
def test_corr_matrix_matches_pandas(fallback, method):
    rng = np.random.default_rng(3)
    cols = _columns(rng)
    nat = accel.corr_matrix(cols, method)
    ref = fallback(accel.corr_matrix, cols, method)
    assert nat.shape == ref.shape
    np.testing.assert_allclose(nat, ref, rtol=1e-9, atol=1e-12, equal_nan=True)


def _cls_cases(rng: np.random.Generator):
    n = 400
    for c in (2, 3, 5):
        y = rng.integers(0, c, n)
        proba = rng.dirichlet(np.ones(c), n)
        proba[:20] = np.round(proba[:20], 1)  # ties in scores
        proba /= proba.sum(1, keepdims=True)
        yield y, proba.argmax(1), proba, c
        # a fold missing one class in y_true (and in predictions)
        y2 = np.where(y == c - 1, 0, y)
        yield y2, np.where(proba.argmax(1) == c - 1, 0, proba.argmax(1)), proba, c
    # single class present, constant predictions, NaN probabilities
    yield np.zeros(50, dtype=int), np.zeros(50, dtype=int), np.tile([0.7, 0.3], (50, 1)), 2
    bad = rng.dirichlet(np.ones(3), 60)
    bad[3, 1] = np.nan
    yield rng.integers(0, 3, 60), rng.integers(0, 3, 60), bad, 3


@needs_native
def test_classification_scores_match_sklearn(fallback):
    rng = np.random.default_rng(4)
    for y, pred, proba, c in _cls_cases(rng):
        task = "binary" if c == 2 else "multiclass"
        for m in ("accuracy", "balanced_accuracy", "f1", "f1_macro", "f1_weighted", "mcc", "roc_auc", "pr_auc",
                  "roc_auc_ovr", "log_loss"):
            nat = M.score(m, y, pred, proba, task, c, 1)
            ref = fallback(M.score, m, y, pred, proba, task, c, 1)
            assert _close(nat, ref), (m, c, nat, ref)


@needs_native
def test_regression_scores_match_sklearn(fallback):
    rng = np.random.default_rng(5)
    y = rng.gamma(2.0, size=300)
    cases = [(y, y + rng.normal(scale=0.3, size=300)), (y, y), (np.full(10, 2.0), np.full(10, 2.5)),
             (np.r_[0.0, y[:9]], y[:10]), (y[:10], np.r_[np.nan, y[1:10]]), (y[:1], y[:1] + 1)]
    for yt, yp in cases:
        for m in ("rmse", "mae", "r2", "mape", "rmsle"):
            nat = M.score(m, yt, yp, None, "regression")
            ref = fallback(M.score, m, yt, yp, None, "regression")
            assert _close(nat, ref), (m, nat, ref)


@needs_native
@pytest.mark.parametrize(("task", "primary", "c"), [
    ("multiclass", "f1_macro", 3), ("multiclass", "log_loss", 3), ("multiclass", "roc_auc_ovr", 4),
    ("binary", "roc_auc", 2), ("binary", "pr_auc", 2), ("regression", "rmse", 0), ("regression", "r2", 0),
])
def test_caruana_parity(fallback, task, primary, c):
    rng = np.random.default_rng(6)
    n, k = 600, 8
    if task == "regression":
        y = rng.normal(size=n)
        members = [y + rng.normal(scale=0.3 + 0.1 * j, size=n) for j in range(k)]
    else:
        y = rng.integers(0, c, n)
        members = []
        for j in range(k):
            logits = rng.normal(size=(n, c))
            logits[np.arange(n), y] += 0.3 + 0.15 * j
            e = np.exp(logits)
            members.append(e / e.sum(1, keepdims=True))
    folds = [(None, np.arange(i, n, 5)) for i in range(5)]
    nat = ensemble.build("greedy_caruana", members, y, folds, task, primary, c or None)
    ref = fallback(ensemble.build, "greedy_caruana", members, y, folds, task, primary, c or None)
    np.testing.assert_allclose(nat.weights, ref.weights)
    assert nat.cv_scores[primary]["mean"] == pytest.approx(ref.cv_scores[primary]["mean"], rel=1e-9)


@needs_native
def test_profile_dataset_same_with_and_without_native(fallback):
    rng = np.random.default_rng(7)
    n = 2000
    x = rng.normal(size=n)
    df = pl.DataFrame({
        "a": pl.Series(np.where(rng.random(n) < 0.05, np.nan, x)).fill_nan(None),
        "b": x * 3 + rng.normal(size=n),
        "c": rng.integers(0, 1000, n),
        "d": rng.choice(["u", "v", "w"], n),
        "y": rng.integers(0, 2, n),
    })
    nat = profile_dataset(df, "y").model_dump()
    ref = fallback(profile_dataset, df, "y").model_dump()

    def walk(a, b, path="profile"):
        if isinstance(a, dict):
            assert a.keys() == b.keys(), path
            for key in a:
                walk(a[key], b[key], f"{path}.{key}")
        elif isinstance(a, list | tuple):
            assert len(a) == len(b), path
            for i, (u, v) in enumerate(zip(a, b, strict=True)):
                walk(u, v, f"{path}[{i}]")
        elif isinstance(a, float) and isinstance(b, float):
            assert _close(a, b, 1e-5), (path, a, b)  # values are rounded to 4-6 decimals
        else:
            assert a == b, (path, a, b)

    walk(nat, ref)


@needs_native
@pytest.mark.parametrize("discrete_target", [True, False])
def test_mutual_info_matches_sklearn(fallback, discrete_target):
    rng = np.random.default_rng(8)
    n = 1500
    cont = rng.normal(size=n)
    ints = rng.integers(0, 6, n).astype(float)  # treated as continuous: heavy ties before the noise
    codes = rng.integers(0, 4, n).astype(float)
    y_cls = (cont + rng.normal(scale=0.5, size=n) > 0).astype(int).astype(str)
    y_cls[:3] = "rare"  # a tiny class
    y = y_cls if discrete_target else cont * 2 + codes + rng.normal(size=n)
    X = np.c_[cont, ints, codes, rng.exponential(size=n)]
    discrete = [False, False, True, False]
    nat = accel.mutual_info(X, y, discrete, discrete_target, 42)
    ref = fallback(accel.mutual_info, X, y, discrete, discrete_target, 42)
    np.testing.assert_allclose(nat, ref, rtol=1e-7, atol=1e-9)


def _holdout_case(task: str, rng: np.random.Generator, n: int = 300):
    if task == "regression":
        y = rng.gamma(2.0, size=n)
        return y, y + rng.normal(scale=0.3, size=n), None, None, ["rmse", "mae", "r2", "mape"]
    c = 2 if task == "binary" else 4
    y = rng.integers(0, c, n)
    logits = rng.normal(size=(n, c))
    logits[np.arange(n), y] += 1.0
    proba = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    # roc_auc_ovr on binary and rmse on a classifier are not covered natively: those cells take the Python path
    metrics = (["roc_auc", "pr_auc", "f1", "log_loss", "roc_auc_ovr", "rmse"] if task == "binary"
               else ["f1_macro", "roc_auc_ovr", "accuracy", "log_loss"])
    return y, proba.argmax(1), proba, c, metrics


@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_bootstrap_metric_cis_equals_per_metric_bootstrap_ci(fallback, task):
    from aeris.eval.stats import bootstrap_ci, bootstrap_metric_cis

    y, pred, proba, c, metrics = _holdout_case(task, np.random.default_rng(8))
    strat = None if task == "regression" else y
    got = fallback(bootstrap_metric_cis, metrics, y, pred, proba, task, c, 1, n_boot=150, seed=3, stratify=strat)
    for m in metrics:
        ref = fallback(bootstrap_ci, lambda yt, pr, pb, m=m: M.score(m, yt, pr, pb, task, c, 1), y, pred,
                       proba, n_boot=150, seed=3, stratify=strat)
        np.testing.assert_array_equal(got[m], ref, err_msg=m)


@needs_native
@pytest.mark.parametrize("task", ["binary", "multiclass", "regression"])
def test_bootstrap_metric_cis_parity(fallback, task):
    from aeris.eval.stats import bootstrap_metric_cis

    y, pred, proba, c, metrics = _holdout_case(task, np.random.default_rng(9))
    strat = None if task == "regression" else y
    nat = bootstrap_metric_cis(metrics, y, pred, proba, task, c, 1, n_boot=300, seed=4, stratify=strat)
    ref = fallback(bootstrap_metric_cis, metrics, y, pred, proba, task, c, 1, n_boot=300, seed=4, stratify=strat)
    assert list(nat) == metrics
    for m in metrics:
        np.testing.assert_allclose(nat[m], ref[m], rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=m)


@needs_native
def test_bootstrap_scores_validates_indices():
    y = np.zeros(10, dtype=np.int64)
    with pytest.raises(ValueError):
        accel.bootstrap_scores(["accuracy"], "binary", y, y, None, np.full((2, 10), 10), 2, 1)


def _cluster_cases(rng: np.random.Generator):
    centers = rng.normal(scale=4, size=(3, 5))
    lab = rng.integers(0, 3, 500)
    X = centers[lab] + rng.normal(size=(500, 5))
    yield X, lab
    yield X, rng.integers(0, 6, 500) * 7 - 3  # random, non-contiguous labels
    single = lab.copy()
    single[0] = 9  # a cluster of size one (sklearn scores that sample 0)
    yield X, single
    dup = np.repeat(X[:40], 3, axis=0)  # duplicated points (zero distances)
    yield dup, np.repeat(lab[:40], 3)
    yield X[:, :1], (X[:, 0] > 0).astype(int)
    yield X, np.where(lab == 0, "a", "b")


@needs_native
def test_silhouette_matches_sklearn():
    from sklearn.metrics import silhouette_score

    for X, lab in _cluster_cases(np.random.default_rng(10)):
        assert accel.silhouette_score(X, lab) == pytest.approx(float(silhouette_score(X, lab)), rel=1e-9, abs=1e-12)
    with pytest.raises(ValueError):  # one label: sklearn's error on both paths
        accel.silhouette_score(np.ones((5, 2)), np.zeros(5))


def test_silhouette_fallback_and_clustering_scores(fallback):
    rng = np.random.default_rng(11)
    X, lab = next(_cluster_cases(rng))
    ref = fallback(M.clustering_scores, X, lab)
    assert ref["silhouette"] is not None and 0 < ref["silhouette"] < 1
    nat = M.clustering_scores(X, lab)
    assert nat["silhouette"] == pytest.approx(ref["silhouette"], rel=1e-9)


def test_worker_init_caps_rayon_threads(monkeypatch):
    from aeris.jobs.runner import _worker_init

    monkeypatch.delenv("RAYON_NUM_THREADS", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    _worker_init(3)
    assert os.environ["RAYON_NUM_THREADS"] == "3"
    monkeypatch.setenv("RAYON_NUM_THREADS", "7")  # an explicit user setting wins
    _worker_init(2)
    assert os.environ["RAYON_NUM_THREADS"] == "7"
