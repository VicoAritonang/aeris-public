"""EDA and diagnostic plots (docs/04 §3). PNG for vision LLM/report + Plotly JSON for the web UI."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Literal

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from pydantic import BaseModel

from aeris.core import accel
from aeris.core.pdutils import is_cat_like

PlotKind = Literal["target_distribution", "target_by_index", "missingness_matrix", "numeric_histograms",
                   "boxplots_by_target", "correlation_heatmap", "pairplot", "categorical_bars", "mutual_info_bar",
                   "pca_2d", "umap_2d", "tsne_2d", "qq_plots", "time_series_lines", "feature_vs_target_scatter",
                   "class_balance_by_split"]

ALL_KINDS: tuple[str, ...] = PlotKind.__args__  # type: ignore[attr-defined]

STANDARD_SETS: dict[str, list[str]] = {
    "classification": ["target_distribution", "target_by_index", "missingness_matrix", "numeric_histograms",
                       "boxplots_by_target", "correlation_heatmap", "mutual_info_bar", "pairplot", "pca_2d"],
    "regression": ["target_distribution", "target_by_index", "missingness_matrix", "numeric_histograms",
                   "feature_vs_target_scatter", "correlation_heatmap", "mutual_info_bar", "qq_plots"],
    "clustering": ["numeric_histograms", "correlation_heatmap", "pairplot", "pca_2d", "umap_2d"],
}

DPI = 90


class RenderedPlot(BaseModel):
    kind: str
    png_path: str
    plotly_json_path: str | None
    caption: str


def standard_set(task_type: str | None) -> list[str]:
    if task_type in ("binary", "multiclass"):
        return STANDARD_SETS["classification"]
    if task_type == "regression":
        return STANDARD_SETS["regression"]
    if task_type == "clustering":
        return STANDARD_SETS["clustering"]
    return ["numeric_histograms", "correlation_heatmap", "missingness_matrix"]


def _save(fig: plt.Figure, path: Path) -> None:
    w, h = fig.get_size_inches()
    scale = min(1.0, 1024 / (max(w, h) * DPI))
    fig.set_size_inches(w * scale, h * scale) if scale < 1 else None
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)


def _num_cols(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    return [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])
            and not pd.api.types.is_bool_dtype(df[c]) and df[c].nunique(dropna=True) > 1]


def _cat_cols(df: pd.DataFrame, exclude: set[str]) -> list[str]:
    return [c for c in df.columns if c not in exclude and is_cat_like(df[c])]


def _is_cat_target(s: pd.Series) -> bool:
    return is_cat_like(s) or s.nunique() <= 20


def select_columns(df: pd.DataFrame, target: str | None, columns: list[str] | None, k: int = 12,
                   mi_order: list[str] | None = None) -> list[str]:
    if columns:
        return [c for c in columns if c in df.columns and c != target]
    nums = _num_cols(df, {target} if target else set())
    if mi_order:
        ordered = [c for c in mi_order if c in nums] + [c for c in nums if c not in mi_order]
        return ordered[:k]
    return sorted(nums, key=lambda c: -float(df[c].astype(float).std() / (abs(df[c].astype(float).mean()) + 1e-9)))[:k]


def _sample(df: pd.DataFrame, max_points: int, seed: int = 0) -> pd.DataFrame:
    return df.sample(max_points, random_state=seed) if len(df) > max_points else df


def render(kind: str, df: pd.DataFrame, out_dir: Path, stem: str, target: str | None = None,
           columns: list[str] | None = None, max_points: int = 5000, mi: list[tuple[str, float]] | None = None,
           extra: dict | None = None) -> RenderedPlot | None:
    """Render one plot kind. Returns None if not applicable."""
    sns.set_theme(style="whitegrid", palette="colorblind")
    out_dir.mkdir(parents=True, exist_ok=True)
    png = out_dir / f"{stem}.png"
    pj = out_dir / f"{stem}.plotly.json"
    exclude = {target} if target else set()
    cols = select_columns(df, target, columns, mi_order=[m[0] for m in mi] if mi else None)
    fig_p = None
    caption = ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind == "target_distribution":
            if not target:
                return None
            s = df[target]
            fig, ax = plt.subplots(figsize=(6, 3.5))
            if _is_cat_target(s):
                vc = s.astype(str).value_counts()
                sns.barplot(x=vc.index, y=vc.values, ax=ax)
                ax.set_ylabel("count")
                caption = "class counts: " + ", ".join(f"{k}={v}" for k, v in vc.items())
                fig_p = px.bar(x=vc.index, y=vc.values, labels={"x": target, "y": "count"}, title=f"{target} distribution")
            else:
                sns.histplot(s.dropna(), kde=True, ax=ax)
                caption = (f"{target}: mean={s.mean():.4g}, std={s.std():.4g}, min={s.min():.4g}, "
                           f"max={s.max():.4g}, skew={s.skew():.3f}")
                fig_p = px.histogram(df, x=target, nbins=40, title=f"{target} distribution")
            ax.set_title(f"Target distribution: {target}")
            _save(fig, png)
        elif kind == "target_by_index":
            if not target:
                return None
            s = df[target]
            fig, ax = plt.subplots(figsize=(7, 2.8))
            if _is_cat_target(s):
                codes = s.astype("category").cat.codes
                ax.scatter(np.arange(len(s)), codes, s=6)
                cats = list(s.astype("category").cat.categories)
                ax.set_yticks(range(len(cats)))
                ax.set_yticklabels([str(c) for c in cats])
                changes = int((codes.values[1:] != codes.values[:-1]).sum())
                caption = f"target value vs row index; {changes} label changes between consecutive rows out of {len(s) - 1}"
            else:
                ax.plot(np.arange(len(s)), s.values, lw=0.6)
                ac = float(pd.Series(s.values).autocorr(1)) if len(s) > 2 else 0.0
                caption = f"target value vs row index; lag-1 autocorrelation={ac:.3f}"
            ax.set_xlabel("row index")
            ax.set_title("Target vs row index (ordering check)")
            _save(fig, png)
            fig_p = px.scatter(x=np.arange(len(s)), y=s.astype(str) if _is_cat_target(s) else s,
                               labels={"x": "row index", "y": target}, title="Target vs row index")
        elif kind == "missingness_matrix":
            miss = df.isna()
            if not miss.values.any():
                return None
            fig, ax = plt.subplots(figsize=(8, 4))
            sub = miss.iloc[:: max(1, len(df) // 500)]
            sns.heatmap(sub.T, cbar=False, ax=ax, cmap="Greys")
            ax.set_title("Missingness (black = missing)")
            ax.set_xlabel("row (sampled)")
            pct = (miss.mean() * 100).sort_values(ascending=False)
            caption = "missing %: " + ", ".join(f"{k}={v:.1f}" for k, v in pct.items() if v > 0)
            _save(fig, png)
            fig_p = px.bar(x=pct.index, y=pct.values, labels={"x": "column", "y": "missing %"}, title="Missing values")
        elif kind == "numeric_histograms":
            if not cols:
                return None
            n = len(cols)
            ncol = min(4, n)
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.5 * nrow), squeeze=False)
            for ax, c in zip(axes.flat, cols, strict=False):
                sns.histplot(df[c].dropna(), ax=ax, bins=30)
                ax.set_title(c, fontsize=9)
                ax.set_xlabel("")
            for ax in list(axes.flat)[n:]:
                ax.axis("off")
            fig.suptitle("Numeric distributions")
            caption = "; ".join(f"{c}: mean={df[c].mean():.3g} std={df[c].std():.3g} skew={df[c].skew():.2f}" for c in cols)
            _save(fig, png)
            long = df[cols].melt(var_name="feature", value_name="value")
            fig_p = px.histogram(long, x="value", facet_col="feature", facet_col_wrap=4, nbins=30,
                                 title="Numeric distributions")
            fig_p.update_xaxes(matches=None)
            fig_p.update_yaxes(matches=None)
        elif kind == "boxplots_by_target":
            if not target or not cols or not _is_cat_target(df[target]):
                return None
            n = len(cols)
            ncol = min(4, n)
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.8 * nrow), squeeze=False)
            for ax, c in zip(axes.flat, cols, strict=False):
                sns.boxplot(x=df[target].astype(str), y=df[c], ax=ax)
                ax.set_title(c, fontsize=9)
                ax.set_xlabel("")
                ax.tick_params(axis="x", labelsize=7)
            for ax in list(axes.flat)[n:]:
                ax.axis("off")
            fig.suptitle(f"Features by {target}")
            grp = df.groupby(df[target].astype(str))[cols].median()
            caption = "medians by class: " + "; ".join(
                f"{c}: " + ", ".join(f"{k}={v:.3g}" for k, v in grp[c].items()) for c in cols[:8])
            _save(fig, png)
            long = df[[*cols, target]].melt(id_vars=target, var_name="feature", value_name="value")
            long[target] = long[target].astype(str)
            fig_p = px.box(long, x=target, y="value", facet_col="feature", facet_col_wrap=4, title=f"Features by {target}")
            fig_p.update_yaxes(matches=None)
        elif kind == "correlation_heatmap":
            nums = _num_cols(df, set())[:25]
            if len(nums) < 2:
                return None
            cm = pd.DataFrame(accel.corr_matrix([df[c].to_numpy(dtype=float, na_value=np.nan) for c in nums]),
                              index=nums, columns=nums)
            fig, ax = plt.subplots(figsize=(min(12, 1 + 0.6 * len(nums)), min(10, 0.8 + 0.5 * len(nums))))
            sns.heatmap(cm, annot=len(nums) <= 12, fmt=".2f", cmap="vlag", vmin=-1, vmax=1, ax=ax)
            ax.set_title("Pearson correlation")
            iu = np.triu_indices(len(nums), 1)
            pairs = sorted(((nums[i], nums[j], cm.values[i, j]) for i, j in zip(*iu, strict=True)),
                           key=lambda t: -abs(t[2]))[:6]
            caption = "strongest correlations: " + ", ".join(f"{a}~{b}={v:.2f}" for a, b, v in pairs)
            _save(fig, png)
            fig_p = px.imshow(cm.round(3), text_auto=len(nums) <= 12, color_continuous_scale="RdBu_r",
                              zmin=-1, zmax=1, title="Pearson correlation")
        elif kind == "pairplot":
            pc = cols[:6]
            if len(pc) < 2:
                return None
            d = _sample(df, min(max_points, 2000))
            hue = target if target and _is_cat_target(df[target]) and df[target].nunique() <= 10 else None
            dd = d[[*pc, *([hue] if hue else [])]].copy()
            if hue:
                dd[hue] = dd[hue].astype(str)
            g = sns.pairplot(dd, hue=hue, height=1.7, plot_kws={"s": 12})
            g.figure.suptitle("Pairplot" + (f" colored by {hue}" if hue else ""), y=1.01)
            caption = f"pairwise scatter of {pc}" + (f" colored by {hue}" if hue else "")
            _save(g.figure, png)
            fig_p = px.scatter_matrix(dd, dimensions=pc, color=hue, title="Pairplot")
        elif kind == "categorical_bars":
            cats = _cat_cols(df, exclude)[:8]
            if not cats:
                return None
            n = len(cats)
            ncol = min(3, n)
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 2.8 * nrow), squeeze=False)
            for ax, c in zip(axes.flat, cats, strict=False):
                vc = df[c].astype(str).value_counts().head(15)
                sns.barplot(x=vc.values, y=vc.index, ax=ax, orient="h")
                ax.set_title(c, fontsize=9)
            for ax in list(axes.flat)[n:]:
                ax.axis("off")
            caption = "; ".join(f"{c}: {df[c].nunique()} levels, top={df[c].astype(str).value_counts().index[0]}" for c in cats)
            _save(fig, png)
            c0 = cats[0]
            vc = df[c0].astype(str).value_counts().head(20)
            fig_p = px.bar(x=vc.index, y=vc.values, labels={"x": c0, "y": "count"}, title=f"{c0} levels")
        elif kind == "mutual_info_bar":
            if not mi:
                return None
            names = [m[0] for m in mi][:20]
            vals = [m[1] for m in mi][:20]
            fig, ax = plt.subplots(figsize=(6, 0.35 * len(names) + 1))
            sns.barplot(x=vals, y=names, ax=ax, orient="h")
            ax.set_title(f"Mutual information with {target}")
            caption = "mutual information: " + ", ".join(f"{n}={v:.3f}" for n, v in zip(names, vals, strict=True))
            _save(fig, png)
            fig_p = px.bar(x=vals, y=names, orientation="h", title=f"Mutual information with {target}")
        elif kind in ("pca_2d", "umap_2d", "tsne_2d"):
            nums = _num_cols(df, exclude)
            if len(nums) < 2:
                return None
            d = _sample(df, min(max_points, 3000 if kind == "tsne_2d" else max_points))
            X = d[nums].astype(float)
            X = X.fillna(X.median())
            from sklearn.preprocessing import StandardScaler

            Xs = StandardScaler().fit_transform(X)
            if kind == "pca_2d":
                from sklearn.decomposition import PCA

                p = PCA(2, random_state=0)
                emb = p.fit_transform(Xs)
                caption = f"PCA on standardized numeric features; explained variance {p.explained_variance_ratio_[0]:.2f}, {p.explained_variance_ratio_[1]:.2f}"
            elif kind == "umap_2d":
                import umap

                emb = umap.UMAP(n_components=2, random_state=0).fit_transform(Xs)
                caption = "UMAP 2D embedding of standardized numeric features"
            else:
                from sklearn.manifold import TSNE

                emb = TSNE(2, random_state=0, init="pca").fit_transform(Xs)
                caption = "t-SNE 2D embedding of standardized numeric features"
            color = None
            if extra and "labels" in extra:
                color = pd.Series(extra["labels"]).astype(str).values[: len(d)]
            elif target and target in d.columns:
                color = d[target].astype(str).values if _is_cat_target(df[target]) else d[target].values
            fig, ax = plt.subplots(figsize=(5.5, 4.5))
            if color is not None and ((extra and "labels" in extra) or _is_cat_target(df[target])):
                for lab in pd.unique(color):
                    m = color == lab
                    ax.scatter(emb[m, 0], emb[m, 1], s=8, label=str(lab))
                ax.legend(fontsize=7, markerscale=2)
            elif color is not None:
                sc = ax.scatter(emb[:, 0], emb[:, 1], s=8, c=color, cmap="viridis")
                fig.colorbar(sc, ax=ax)
            else:
                ax.scatter(emb[:, 0], emb[:, 1], s=8)
            ax.set_title(kind.replace("_", " ").upper())
            _save(fig, png)
            fig_p = px.scatter(x=emb[:, 0], y=emb[:, 1], color=color, title=kind.replace("_", " ").upper())
        elif kind == "qq_plots":
            from scipy import stats as sstats

            qcols = ([target] if target and not _is_cat_target(df[target]) else []) + cols[:3]
            if not qcols:
                return None
            fig, axes = plt.subplots(1, len(qcols), figsize=(3.2 * len(qcols), 3), squeeze=False)
            for ax, c in zip(axes.flat, qcols, strict=True):
                sstats.probplot(df[c].dropna().astype(float), dist="norm", plot=ax)
                ax.set_title(f"QQ {c}", fontsize=9)
            caption = "normal QQ plots: " + ", ".join(f"{c} skew={df[c].skew():.2f}" for c in qcols)
            _save(fig, png)
        elif kind == "feature_vs_target_scatter":
            if not target or _is_cat_target(df[target]) or not cols:
                return None
            fc = [c for c in cols if c != target][:8]
            d = _sample(df, max_points)
            n = len(fc)
            ncol = min(4, n)
            nrow = int(np.ceil(n / ncol))
            fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.8 * nrow), squeeze=False)
            for ax, c in zip(axes.flat, fc, strict=False):
                ax.scatter(d[c], d[target], s=6, alpha=0.6)
                ax.set_xlabel(c, fontsize=8)
                ax.set_ylabel(target, fontsize=8)
            for ax in list(axes.flat)[n:]:
                ax.axis("off")
            corr = {c: df[[c, target]].astype(float).corr().iloc[0, 1] for c in fc}
            caption = "correlation with target: " + ", ".join(f"{c}={v:.2f}" for c, v in corr.items())
            _save(fig, png)
            long = d[[*fc, target]].melt(id_vars=target, var_name="feature", value_name="value")
            fig_p = px.scatter(long, x="value", y=target, facet_col="feature", facet_col_wrap=4, title="Features vs target")
            fig_p.update_xaxes(matches=None)
        elif kind == "time_series_lines":
            tcol = (extra or {}).get("time_column")
            if not tcol or tcol not in df.columns:
                return None
            d = df.sort_values(tcol)
            yc = [target] if target and not _is_cat_target(df[target]) else cols[:3]
            fig, ax = plt.subplots(figsize=(8, 3))
            for c in yc:
                ax.plot(d[tcol], d[c], lw=0.8, label=c)
            ax.legend()
            caption = f"time series of {yc} over {tcol}"
            _save(fig, png)
            fig_p = px.line(d, x=tcol, y=yc, title="Time series")
        elif kind == "class_balance_by_split":
            sb = (extra or {}).get("split_balance")
            if not sb:
                return None
            frame = pd.DataFrame(sb).T.fillna(0)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            frame.plot(kind="bar", ax=ax)
            ax.set_title("Class balance by split")
            caption = "class proportions per split: " + frame.round(3).to_json()
            _save(fig, png)
        else:
            return None
    if fig_p is not None:
        fig_p.update_layout(template="plotly_white", margin={"l": 40, "r": 20, "t": 50, "b": 40})
        pj.write_text(fig_p.to_json(), encoding="utf-8")
    return RenderedPlot(kind=kind, png_path=str(png), plotly_json_path=str(pj) if fig_p is not None else None,
                        caption=caption)


def save_matplotlib(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    _save(fig, path)
