"""Drift baseline + PSI/KS/chi2 monitoring (docs/10 §4). Shared by the serving app (copied into bundles)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def build_baseline(X: pd.DataFrame, predictions: np.ndarray | None = None, n_bins: int = 10) -> dict[str, Any]:
    feats = {}
    for c in X.columns:
        s = X[c]
        if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
            v = s.dropna().astype(float).to_numpy()
            if v.size == 0:
                continue
            edges = np.unique(np.quantile(v, np.linspace(0, 1, n_bins + 1)))
            if edges.size < 2:
                edges = np.array([v.min() - 0.5, v.max() + 0.5])
            counts, _ = np.histogram(v, bins=edges)
            feats[c] = {"type": "numeric", "edges": edges.tolist(), "freq": (counts / max(1, counts.sum())).tolist(),
                        "missing_rate": float(s.isna().mean()), "sample": np.random.default_rng(0).choice(v, min(500, v.size), replace=False).tolist()}
        else:
            vc = s.astype(str).value_counts(normalize=True)
            feats[c] = {"type": "categorical", "freq": {str(k): float(x) for k, x in vc.head(100).items()},
                        "missing_rate": float(s.isna().mean())}
    out: dict[str, Any] = {"features": feats, "n_rows": len(X)}
    if predictions is not None:
        p = np.asarray(predictions)
        vals, cnt = np.unique(p.astype(str), return_counts=True)
        out["prediction"] = {str(k): float(v / cnt.sum()) for k, v in zip(vals, cnt, strict=True)} if len(vals) <= 50 \
            else {"mean": float(np.mean(p.astype(float))), "std": float(np.std(p.astype(float)))}
    return out


def psi(expected: np.ndarray, actual: np.ndarray, eps: float = 1e-4) -> float:
    e = np.clip(np.asarray(expected, dtype=float), eps, None)
    a = np.clip(np.asarray(actual, dtype=float), eps, None)
    e, a = e / e.sum(), a / a.sum()
    return float(np.sum((a - e) * np.log(a / e)))


def drift_report(baseline: dict, X: pd.DataFrame, predictions: np.ndarray | None = None) -> dict[str, Any]:
    from scipy import stats

    rows = []
    for c, b in baseline["features"].items():
        if c not in X.columns:
            continue
        s = X[c]
        if b["type"] == "numeric":
            v = pd.to_numeric(s, errors="coerce").dropna().to_numpy()
            if v.size == 0:
                continue
            edges = np.asarray(b["edges"])
            cnt, _ = np.histogram(np.clip(v, edges[0], edges[-1]), bins=edges)
            p = psi(np.asarray(b["freq"]), cnt / max(1, cnt.sum()))
            ks = stats.ks_2samp(np.asarray(b["sample"]), v)
            rows.append({"feature": c, "type": "numeric", "psi": round(p, 4), "ks_stat": round(float(ks.statistic), 4),
                         "ks_p": float(ks.pvalue), "missing_rate": float(s.isna().mean()),
                         "missing_rate_baseline": b["missing_rate"]})
        else:
            vc = s.astype(str).value_counts(normalize=True)
            cats = sorted(set(b["freq"]) | set(vc.index))
            e = np.array([b["freq"].get(k, 0.0) for k in cats])
            a = np.array([float(vc.get(k, 0.0)) for k in cats])
            p = psi(e, a)
            n = max(1, len(s))
            chi = stats.chisquare(np.maximum(a * n, 1e-9), np.maximum(e / max(e.sum(), 1e-9) * n, 1e-9)) if len(cats) > 1 else None
            rows.append({"feature": c, "type": "categorical", "psi": round(p, 4),
                         "chi2_p": float(chi.pvalue) if chi is not None and math.isfinite(chi.pvalue) else None,
                         "missing_rate": float(s.isna().mean()), "missing_rate_baseline": b["missing_rate"]})
    for r in rows:
        r["status"] = "alert" if r["psi"] > 0.25 else "warn" if r["psi"] > 0.1 else "ok"
    out = {"n_rows": len(X), "features": sorted(rows, key=lambda r: -r["psi"]),
           "alerts": [r["feature"] for r in rows if r["status"] == "alert"],
           "warnings": [r["feature"] for r in rows if r["status"] == "warn"]}
    if predictions is not None and "prediction" in baseline and "mean" not in baseline["prediction"]:
        p = np.asarray(predictions).astype(str)
        vals, cnt = np.unique(p, return_counts=True)
        cur = {k: v / cnt.sum() for k, v in zip(vals, cnt, strict=True)}
        cats = sorted(set(baseline["prediction"]) | set(cur))
        out["prediction_psi"] = round(psi(np.array([baseline["prediction"].get(k, 0) for k in cats]),
                                          np.array([cur.get(k, 0) for k in cats])), 4)
    return out
