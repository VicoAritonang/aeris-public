"""Explainability: permutation importance on validation folds + SHAP (docs/08 §7)."""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px

from aeris.data.plots import RenderedPlot, save_matplotlib


def permutation_importance_cv(pipe_factory, X: pd.DataFrame, y: np.ndarray, folds, scoring, seed: int = 0,
                              n_repeats: int = 5, max_folds: int = 3) -> pd.DataFrame:
    from sklearn.inspection import permutation_importance

    rows = []
    for tr, va in folds[:max_folds]:
        tr, va = np.asarray(tr), np.asarray(va)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe = pipe_factory()
            pipe.fit(X.iloc[tr], y[tr])
            r = permutation_importance(pipe, X.iloc[va], y[va], scoring=scoring, n_repeats=n_repeats,
                                       random_state=seed)
        rows.append(r.importances_mean)
    imp = np.mean(rows, axis=0)
    std = np.std(rows, axis=0)
    return pd.DataFrame({"feature": list(X.columns), "importance": imp, "std": std}).sort_values(
        "importance", ascending=False)


def shap_importance(fitted_pipe, X: pd.DataFrame, task: str, out_dir: Path, stem: str, max_samples: int = 500,
                    seed: int = 0) -> tuple[pd.DataFrame | None, list[RenderedPlot], list[str]]:
    """SHAP on the transformed feature space of a fitted (inference) pipeline."""
    import shap

    from aeris.models.wrappers import unwrap

    notes: list[str] = []
    prep = fitted_pipe[:-1]
    model = unwrap(fitted_pipe.steps[-1][1])
    Xs = X.sample(min(max_samples, len(X)), random_state=seed)
    Xt = prep.transform(Xs) if len(fitted_pipe.steps) > 1 else Xs.to_numpy()
    try:
        names = [str(n) for n in prep.get_feature_names_out()]
    except Exception:
        names = [f"f{i}" for i in range(Xt.shape[1])]
    Xt = pd.DataFrame(np.asarray(Xt, dtype=float), columns=names)
    plots: list[RenderedPlot] = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree_like = type(model).__module__.split(".")[0] in ("lightgbm", "xgboost", "catboost") or any(
                k in type(model).__name__ for k in ("Forest", "Tree", "Boosting"))
            if tree_like:
                explainer = shap.TreeExplainer(model)
                sv = explainer.shap_values(Xt)
            elif hasattr(model, "coef_") and type(model).__name__ in ("LogisticRegression", "Ridge", "LinearRegression",
                                                                        "Lasso", "ElasticNet"):
                explainer = shap.LinearExplainer(model, Xt)
                sv = explainer.shap_values(Xt)
            else:
                bg = shap.sample(Xt, min(50, len(Xt)), random_state=seed)
                f = (lambda a: model.predict_proba(a)) if task != "regression" and hasattr(model, "predict_proba") else model.predict
                explainer = shap.Explainer(f, bg, algorithm="permutation")
                sv = explainer(Xt.iloc[: min(200, len(Xt))], silent=True).values
                Xt = Xt.iloc[: min(200, len(Xt))]
        except Exception as e:
            notes.append(f"SHAP failed: {type(e).__name__}: {str(e)[:200]}")
            return None, plots, notes
    arr = np.asarray(sv) if not isinstance(sv, list) else np.stack(sv, axis=-1)
    # normalize shape to (n, f, [classes])
    if arr.ndim == 3 and arr.shape[0] != len(Xt) and arr.shape[1] == len(Xt):
        arr = np.moveaxis(arr, 0, -1)
    mean_abs = np.abs(arr).mean(axis=0)
    if mean_abs.ndim == 2:
        mean_abs = mean_abs.mean(axis=1)
    imp = pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs}).sort_values("mean_abs_shap", ascending=False)
    top = imp.head(20)
    fig, ax = plt.subplots(figsize=(6, 0.3 * len(top) + 1.2))
    ax.barh(top["feature"][::-1], top["mean_abs_shap"][::-1])
    ax.set_title("Mean |SHAP value|")
    png = out_dir / f"{stem}_shap_bar.png"
    save_matplotlib(fig, png)
    pj = out_dir / f"{stem}_shap_bar.plotly.json"
    pj.write_text(px.bar(top, x="mean_abs_shap", y="feature", orientation="h", title="Mean |SHAP|").update_layout(
        template="plotly_white", yaxis_autorange="reversed").to_json(), encoding="utf-8")
    plots.append(RenderedPlot(kind="shap_bar", png_path=str(png), plotly_json_path=str(pj),
                              caption="top SHAP: " + ", ".join(f"{r.feature}={r.mean_abs_shap:.4f}" for r in top.head(8).itertuples())))
    try:
        sv2 = arr if arr.ndim == 2 else arr[..., -1]
        plt.figure()
        shap.summary_plot(sv2, Xt, show=False, max_display=15)
        fig2 = plt.gcf()
        png2 = out_dir / f"{stem}_shap_beeswarm.png"
        save_matplotlib(fig2, png2)
        plots.append(RenderedPlot(kind="shap_beeswarm", png_path=str(png2), plotly_json_path=None,
                                  caption="SHAP beeswarm (last class for multiclass)"))
    except Exception:
        pass
    notes.append("correlated features share importance; interpret jointly")
    return imp, plots, notes
