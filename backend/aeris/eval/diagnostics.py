"""Trial diagnostics and evaluation plots (docs/07 diagnose_trial, docs/08 §3, §5, §6)."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import plotly.graph_objects as go
from sklearn import metrics as M

from aeris.data.plots import RenderedPlot, save_matplotlib


def _write_plotly(fig: go.Figure, path: Path) -> str:
    fig.update_layout(template="plotly_white", margin={"l": 40, "r": 20, "t": 50, "b": 40})
    path.write_text(fig.to_json(), encoding="utf-8")
    return str(path)


def _confidence_bins(y: np.ndarray, proba: np.ndarray, n_bins: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One pass over the rows: per (lo, hi] confidence bin the row count, mean confidence and accuracy."""
    conf = proba.max(1)
    correct = (proba.argmax(1) == y).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    idx = np.searchsorted(bins, conf, side="left") - 1  # conf in (bins[k], bins[k+1]] -> k
    ok = (idx >= 0) & (idx < n_bins)
    cnt = np.bincount(idx[ok], minlength=n_bins).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_conf = np.bincount(idx[ok], weights=conf[ok], minlength=n_bins) / cnt
        mean_acc = np.bincount(idx[ok], weights=correct[ok], minlength=n_bins) / cnt
    return cnt, mean_conf, mean_acc


def expected_calibration_error(y: np.ndarray, proba: np.ndarray, n_bins: int = 15) -> float:
    cnt, mean_conf, mean_acc = _confidence_bins(y, proba, n_bins)
    m = cnt > 0
    return float(np.sum(cnt[m] / len(proba) * np.abs(mean_acc[m] - mean_conf[m])))


def confusion_plot(y, pred, classes, out_dir: Path, stem: str) -> RenderedPlot:
    cm = M.confusion_matrix(y, pred, labels=list(range(len(classes))))
    cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 + 0.6 * len(classes), 1 + 0.55 * len(classes)))
    import seaborn as sns

    sns.heatmap(cmn, annot=cm, fmt="d", cmap="Blues", xticklabels=classes, yticklabels=classes, ax=ax, cbar=False)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title("Confusion matrix (counts, color=row-normalized)")
    png = out_dir / f"{stem}.png"
    save_matplotlib(fig, png)
    errs = [(classes[i], classes[j], int(cm[i, j])) for i in range(len(classes)) for j in range(len(classes))
            if i != j and cm[i, j] > 0]
    cap = "errors: " + (", ".join(f"{a}->{b}: {n}" for a, b, n in sorted(errs, key=lambda e: -e[2])[:6]) or "none")
    pj = _write_plotly(go.Figure(go.Heatmap(z=cmn, x=classes, y=classes, text=cm, texttemplate="%{text}",
                                            colorscale="Blues")).update_layout(
        title="Confusion matrix", xaxis_title="predicted", yaxis_title="true", yaxis_autorange="reversed"),
        out_dir / f"{stem}.plotly.json")
    return RenderedPlot(kind="confusion_matrix", png_path=str(png), plotly_json_path=pj, caption=cap)


def roc_pr_plot(y, proba, classes, out_dir: Path, stem: str, pos_index: int = 1) -> RenderedPlot:
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    figp = go.Figure()
    caps = []
    pairs = [(pos_index, classes[pos_index])] if len(classes) == 2 else list(enumerate(classes))
    for ci, name in pairs:
        yt = (y == ci).astype(int)
        if yt.sum() == 0 or yt.sum() == len(yt):
            continue
        fpr, tpr, _ = M.roc_curve(yt, proba[:, ci])
        prec, rec, _ = M.precision_recall_curve(yt, proba[:, ci])
        auc = M.auc(fpr, tpr)
        ap = M.average_precision_score(yt, proba[:, ci])
        axes[0].plot(fpr, tpr, label=f"{name} AUC={auc:.3f}")
        axes[1].plot(rec, prec, label=f"{name} AP={ap:.3f}")
        figp.add_trace(go.Scatter(x=fpr, y=tpr, name=f"ROC {name} (AUC {auc:.3f})"))
        caps.append(f"{name}: AUC={auc:.3f} AP={ap:.3f}")
    axes[0].plot([0, 1], [0, 1], "k--", lw=0.6)
    axes[0].set_title("ROC")
    axes[0].set_xlabel("FPR")
    axes[0].set_ylabel("TPR")
    axes[1].set_title("Precision-Recall")
    axes[1].set_xlabel("recall")
    axes[1].set_ylabel("precision")
    for a in axes:
        a.legend(fontsize=7)
    png = out_dir / f"{stem}.png"
    save_matplotlib(fig, png)
    pj = _write_plotly(figp.update_layout(title="ROC curves", xaxis_title="FPR", yaxis_title="TPR"),
                       out_dir / f"{stem}.plotly.json")
    return RenderedPlot(kind="roc_pr", png_path=str(png), plotly_json_path=pj, caption="; ".join(caps))


def calibration_plot(y, proba, out_dir: Path, stem: str, n_bins: int = 10) -> RenderedPlot:
    cnt, mean_conf, mean_acc = _confidence_bins(y, proba, n_bins)
    xs, ys = mean_conf[cnt > 0].tolist(), mean_acc[cnt > 0].tolist()
    ece = expected_calibration_error(y, proba)
    fig, ax = plt.subplots(figsize=(4.2, 4))
    ax.plot([0, 1], [0, 1], "k--", lw=0.6)
    ax.plot(xs, ys, "o-")
    ax.set_xlabel("mean confidence")
    ax.set_ylabel("accuracy")
    ax.set_title(f"Reliability diagram (ECE={ece:.3f})")
    png = out_dir / f"{stem}.png"
    save_matplotlib(fig, png)
    pj = _write_plotly(go.Figure([go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect", line={"dash": "dash"}),
                                  go.Scatter(x=xs, y=ys, mode="lines+markers", name="model")]).update_layout(
        title=f"Reliability (ECE={ece:.3f})"), out_dir / f"{stem}.plotly.json")
    return RenderedPlot(kind="calibration", png_path=str(png), plotly_json_path=pj, caption=f"ECE={ece:.4f}")


def residual_plot(y, pred, out_dir: Path, stem: str) -> RenderedPlot:
    res = y - pred
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    axes[0].scatter(pred, res, s=8, alpha=0.6)
    axes[0].axhline(0, color="k", lw=0.6)
    axes[0].set_xlabel("predicted")
    axes[0].set_ylabel("residual")
    axes[0].set_title("Residuals vs fitted")
    axes[1].scatter(y, pred, s=8, alpha=0.6)
    lo, hi = float(min(y.min(), pred.min())), float(max(y.max(), pred.max()))
    axes[1].plot([lo, hi], [lo, hi], "k--", lw=0.6)
    axes[1].set_xlabel("actual")
    axes[1].set_ylabel("predicted")
    axes[1].set_title("Predicted vs actual")
    png = out_dir / f"{stem}.png"
    save_matplotlib(fig, png)
    cap = f"residual mean={res.mean():.4g}, std={res.std():.4g}, max|res|={np.abs(res).max():.4g}"
    pj = _write_plotly(go.Figure(go.Scatter(x=y, y=pred, mode="markers")).update_layout(
        title="Predicted vs actual", xaxis_title="actual", yaxis_title="predicted"), out_dir / f"{stem}.plotly.json")
    return RenderedPlot(kind="residuals", png_path=str(png), plotly_json_path=pj, caption=cap)


def per_class_report(y, pred, classes) -> list[dict]:
    p, r, f, s = M.precision_recall_fscore_support(y, pred, labels=list(range(len(classes))), zero_division=0)
    return [{"class": c, "precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
            for i, c in enumerate(classes)]


def learning_curve_plot(pipe_factory, X, y, folds, scorer, out_dir: Path, stem: str,
                        fractions=(0.2, 0.4, 0.6, 0.8, 1.0)) -> tuple[RenderedPlot, dict]:
    tr_scores, va_scores = [], []
    rng = np.random.default_rng(0)
    for frac in fractions:
        trs, vas = [], []
        for tr, va in folds[:5]:
            tr = np.asarray(tr)
            sub = rng.choice(tr, max(10, int(frac * len(tr))), replace=False)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                try:
                    pipe = pipe_factory()
                    pipe.fit(X.iloc[sub], y[sub])
                    trs.append(scorer(pipe, X.iloc[sub], y[sub]))
                    vas.append(scorer(pipe, X.iloc[np.asarray(va)], y[np.asarray(va)]))
                except Exception:
                    continue
        tr_scores.append(np.nanmean(trs) if trs else np.nan)
        va_scores.append(np.nanmean(vas) if vas else np.nan)
    fig, ax = plt.subplots(figsize=(5, 3.6))
    ax.plot(fractions, tr_scores, "o-", label="train")
    ax.plot(fractions, va_scores, "o-", label="validation")
    ax.set_xlabel("fraction of training data")
    ax.set_ylabel("score")
    ax.set_title("Learning curve")
    ax.legend()
    png = out_dir / f"{stem}.png"
    save_matplotlib(fig, png)
    gap = float(tr_scores[-1] - va_scores[-1]) if np.isfinite(tr_scores[-1]) and np.isfinite(va_scores[-1]) else None
    slope = float(va_scores[-1] - va_scores[-2]) if len(va_scores) > 1 and np.isfinite(va_scores[-1]) else None
    cap = (f"train={[round(x, 4) for x in tr_scores]}, validation={[round(x, 4) for x in va_scores]} at fractions "
           f"{list(fractions)}; final gap={gap}")
    pj = _write_plotly(go.Figure([go.Scatter(x=list(fractions), y=tr_scores, name="train"),
                                  go.Scatter(x=list(fractions), y=va_scores, name="validation")]).update_layout(
        title="Learning curve", xaxis_title="fraction", yaxis_title="score"), out_dir / f"{stem}.plotly.json")
    return RenderedPlot(kind="learning_curve", png_path=str(png), plotly_json_path=pj, caption=cap), {
        "gap": gap, "last_slope": slope, "train": tr_scores, "validation": va_scores}
