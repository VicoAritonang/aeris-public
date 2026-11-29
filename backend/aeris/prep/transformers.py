"""Custom sklearn-compatible transformers/samplers used by prep steps (docs/04 §5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted


def _as_frame(X, names=None) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    arr = np.asarray(X)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    cols = names if names is not None and len(names) == arr.shape[1] else [f"x{i}" for i in range(arr.shape[1])]
    return pd.DataFrame(arr, columns=cols)


class _NamesMixin:
    feature_names_in_: np.ndarray

    def _remember(self, X) -> pd.DataFrame:
        df = _as_frame(X)
        self.feature_names_in_ = np.asarray([str(c) for c in df.columns], dtype=object)
        self.n_features_in_ = df.shape[1]
        return df


class ToStringCategorical(BaseEstimator, TransformerMixin, _NamesMixin):
    """Normalize categorical inputs to object strings with NaN for missing (robust to pandas string dtypes)."""

    def fit(self, X, y=None):
        self._remember(X)
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_)).copy()
        for c in df.columns:
            s = df[c]
            mask = s.isna()
            out = s.astype(object).where(mask, s.astype(str))
            df[c] = out.where(~mask, np.nan).astype(object)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


MISSING_TOKEN = "__missing__"


class StringImputer(BaseEstimator, TransformerMixin, _NamesMixin):
    """Impute string categoricals (most_frequent or constant). ONNX-convertible via ai.onnx.ml LabelEncoder:
    known categories map to themselves, missing ("nan") and unseen values map to the fill value."""

    def __init__(self, strategy: str = "constant", fill_value: str = MISSING_TOKEN):
        self.strategy = strategy
        self.fill_value = fill_value

    def fit(self, X, y=None):
        df = self._remember(X)
        self.fill_ = {}
        self.categories_ = {}
        for c in df.columns:
            s = df[c].dropna().astype(str)
            if self.strategy == "most_frequent" and len(s):
                self.fill_[c] = str(s.value_counts().index[0])
            else:
                self.fill_[c] = str(self.fill_value)
            self.categories_[c] = sorted(set(s.unique()) | {self.fill_[c]})
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_)).copy()
        for c in df.columns:
            s = df[c]
            ss = s.astype(object).where(s.notna(), "nan").astype(str)
            known = ss.isin(set(self.categories_[c]))
            df[c] = ss.where(known, self.fill_[c]).astype(object)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


class OutlierClipper(BaseEstimator, TransformerMixin, _NamesMixin):
    """Clip numeric columns to learned bounds (IQR, quantile or winsorize)."""

    def __init__(self, method: str = "clip_iqr", factor: float = 1.5, q_low: float = 0.01, q_high: float = 0.99):
        self.method = method
        self.factor = factor
        self.q_low = q_low
        self.q_high = q_high

    def fit(self, X, y=None):
        df = self._remember(X).astype(float)
        if self.method == "clip_iqr":
            q1, q3 = df.quantile(0.25), df.quantile(0.75)
            iqr = q3 - q1
            self.lower_, self.upper_ = (q1 - self.factor * iqr).to_numpy(), (q3 + self.factor * iqr).to_numpy()
        else:
            ql = self.q_low if self.method == "clip_quantile" else 0.05
            qh = self.q_high if self.method == "clip_quantile" else 0.95
            self.lower_, self.upper_ = df.quantile(ql).to_numpy(), df.quantile(qh).to_numpy()
        return self

    def transform(self, X):
        check_is_fitted(self, "lower_")
        arr = _as_frame(X, list(self.feature_names_in_)).astype(float).to_numpy()
        return pd.DataFrame(np.clip(arr, self.lower_, self.upper_), columns=list(self.feature_names_in_))

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


class FrequencyEncoder(BaseEstimator, TransformerMixin, _NamesMixin):
    def fit(self, X, y=None):
        df = self._remember(X)
        self.maps_ = {c: df[c].astype(str).value_counts(normalize=True).to_dict() for c in df.columns}
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_))
        out = {c: df[c].astype(str).map(self.maps_[c]).fillna(0.0).astype(float) for c in df.columns}
        return pd.DataFrame(out)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_freq" for c in self.feature_names_in_], dtype=object)


class BinaryEncoder(BaseEstimator, TransformerMixin, _NamesMixin):
    """Ordinal code -> binary digits."""

    def fit(self, X, y=None):
        df = self._remember(X)
        self.cats_ = {c: {v: i + 1 for i, v in enumerate(sorted(df[c].dropna().astype(str).unique()))} for c in df.columns}
        self.bits_ = {c: max(1, int(np.ceil(np.log2(len(m) + 2)))) for c, m in self.cats_.items()}
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_))
        cols = {}
        for c in df.columns:
            codes = df[c].astype(str).map(self.cats_[c]).fillna(0).astype(int).to_numpy()
            for b in range(self.bits_[c]):
                cols[f"{c}_bin{b}"] = ((codes >> b) & 1).astype(float)
        return pd.DataFrame(cols)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_bin{b}" for c in self.feature_names_in_ for b in range(self.bits_[c])], dtype=object)


class WOEEncoder(BaseEstimator, TransformerMixin, _NamesMixin):
    """Weight of evidence for binary targets (cross-fitting not applied; use target encoding for that)."""

    def __init__(self, smoothing: float = 0.5):
        self.smoothing = smoothing

    def fit(self, X, y=None):
        df = self._remember(X)
        yy = pd.Series(np.asarray(y)).reset_index(drop=True)
        pos_label = sorted(yy.unique())[-1]
        yb = (yy == pos_label).astype(int)
        self.maps_ = {}
        tot_pos, tot_neg = yb.sum() + self.smoothing, (1 - yb).sum() + self.smoothing
        for c in df.columns:
            g = pd.DataFrame({"v": df[c].astype(str).reset_index(drop=True), "y": yb}).groupby("v")["y"].agg(["sum", "count"])
            pos = g["sum"] + self.smoothing
            neg = g["count"] - g["sum"] + self.smoothing
            self.maps_[c] = np.log((pos / tot_pos) / (neg / tot_neg)).to_dict()
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_))
        return pd.DataFrame({f"{c}_woe": df[c].astype(str).map(self.maps_[c]).fillna(0.0).astype(float) for c in df.columns})

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_woe" for c in self.feature_names_in_], dtype=object)


class RareCategoryGrouper(BaseEstimator, TransformerMixin, _NamesMixin):
    def __init__(self, min_frequency: float = 0.01):
        self.min_frequency = min_frequency

    def fit(self, X, y=None):
        df = self._remember(X)
        self.keep_ = {}
        for c in df.columns:
            vc = df[c].astype(str).value_counts(normalize=True)
            self.keep_[c] = set(vc[vc >= self.min_frequency].index)
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_)).copy()
        for c in df.columns:
            s = df[c]
            mask = s.isna()
            ss = s.astype(str)
            df[c] = ss.where(ss.isin(self.keep_[c]) | mask, "__rare__").where(~mask, np.nan).astype(object)
        return df

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_in_, dtype=object)


class DatetimeFeatures(BaseEstimator, TransformerMixin, _NamesMixin):
    def __init__(self, method: str = "calendar", reference: str | None = None):
        self.method = method
        self.reference = reference

    def fit(self, X, y=None):
        df = self._remember(X)
        if self.method == "elapsed":
            ref = pd.to_datetime(self.reference) if self.reference else None
            if ref is None:
                mins = [pd.to_datetime(df[c], errors="coerce").min() for c in df.columns]
                ref = min(m for m in mins if pd.notna(m)) if any(pd.notna(m) for m in mins) else pd.Timestamp(0)
            self.ref_ = ref
        self.names_ = self._names()
        return self

    def _names(self) -> list[str]:
        out = []
        for c in self.feature_names_in_:
            if self.method == "calendar":
                out += [f"{c}_{p}" for p in ("year", "month", "day", "dow", "hour", "is_weekend")]
            elif self.method == "cyclical":
                out += [f"{c}_{p}" for p in ("month_sin", "month_cos", "dow_sin", "dow_cos", "hour_sin", "hour_cos")]
            else:
                out += [f"{c}_elapsed_days"]
        return out

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_))
        cols: dict[str, np.ndarray] = {}
        for c in df.columns:
            d = pd.to_datetime(df[c], errors="coerce")
            if self.method == "calendar":
                cols[f"{c}_year"] = d.dt.year.to_numpy(dtype=float)
                cols[f"{c}_month"] = d.dt.month.to_numpy(dtype=float)
                cols[f"{c}_day"] = d.dt.day.to_numpy(dtype=float)
                cols[f"{c}_dow"] = d.dt.dayofweek.to_numpy(dtype=float)
                cols[f"{c}_hour"] = d.dt.hour.to_numpy(dtype=float)
                cols[f"{c}_is_weekend"] = (d.dt.dayofweek >= 5).astype(float).to_numpy()
            elif self.method == "cyclical":
                for name, val, per in (("month", d.dt.month, 12), ("dow", d.dt.dayofweek, 7), ("hour", d.dt.hour, 24)):
                    v = val.to_numpy(dtype=float)
                    cols[f"{c}_{name}_sin"] = np.sin(2 * np.pi * v / per)
                    cols[f"{c}_{name}_cos"] = np.cos(2 * np.pi * v / per)
            else:
                cols[f"{c}_elapsed_days"] = ((d - self.ref_).dt.total_seconds() / 86400).to_numpy(dtype=float)
        return pd.DataFrame(cols)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.names_, dtype=object)


class PairwiseInteractions(BaseEstimator, TransformerMixin, _NamesMixin):
    def __init__(self, method: str = "pairwise_products"):
        self.method = method

    def fit(self, X, y=None):
        df = self._remember(X)
        cols = list(df.columns)
        self.pairs_ = [(cols[i], cols[j]) for i in range(len(cols)) for j in range(i + 1, len(cols))]
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_)).astype(float)
        out = {}
        for a, b in self.pairs_:
            if self.method == "ratios":
                out[f"{a}_div_{b}"] = df[a] / df[b].replace(0, np.nan)
            else:
                out[f"{a}_x_{b}"] = df[a] * df[b]
        return pd.DataFrame(out).fillna(0.0)

    def get_feature_names_out(self, input_features=None):
        sep = "_div_" if self.method == "ratios" else "_x_"
        return np.asarray([f"{a}{sep}{b}" for a, b in self.pairs_], dtype=object)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop one feature from each pair with |r| above threshold."""

    def __init__(self, threshold: float = 0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        arr = np.asarray(X, dtype=float)
        self.n_features_in_ = arr.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray([str(c) for c in X.columns], dtype=object)
        with np.errstate(invalid="ignore", divide="ignore"):
            cm = np.abs(np.corrcoef(arr, rowvar=False)) if arr.shape[1] > 1 else np.zeros((1, 1))
        cm = np.nan_to_num(cm)
        keep = np.ones(arr.shape[1], dtype=bool)
        for i in range(arr.shape[1]):
            if keep[i]:  # a kept feature drops every later feature it is highly correlated with
                keep[i + 1:] &= ~(cm[i, i + 1:] > self.threshold)
        self.support_ = keep
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.loc[:, self.support_]
        return np.asarray(X)[:, self.support_]

    def get_support(self):
        return self.support_

    def get_feature_names_out(self, input_features=None):
        names = input_features if input_features is not None else getattr(self, "feature_names_in_", None)
        if names is None:
            names = [f"x{i}" for i in range(self.n_features_in_)]
        return np.asarray(names, dtype=object)[self.support_]


class SentenceEmbedder(BaseEstimator, TransformerMixin, _NamesMixin):
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name

    def fit(self, X, y=None):
        self._remember(X)
        from sentence_transformers import SentenceTransformer  # optional extra aeris[text]

        self.model_ = SentenceTransformer(self.model_name)
        self.dim_ = self.model_.get_sentence_embedding_dimension()
        return self

    def transform(self, X):
        df = _as_frame(X, list(self.feature_names_in_))
        mats = [self.model_.encode(df[c].fillna("").astype(str).tolist(), show_progress_bar=False) for c in df.columns]
        return np.hstack(mats)

    def get_feature_names_out(self, input_features=None):
        return np.asarray([f"{c}_emb{i}" for c in self.feature_names_in_ for i in range(self.dim_)], dtype=object)


class Flatten1D(BaseEstimator, TransformerMixin):
    """Pass a single text column as 1D array (for TfidfVectorizer) with NaN -> ''."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = _as_frame(X)
        return df.iloc[:, 0].fillna("").astype(str).to_numpy()


def make_outlier_remover(method: str, contamination: float, seed: int):
    """imblearn FunctionSampler removing outlier rows (training folds only)."""
    from imblearn import FunctionSampler

    def _remove(X, y):
        arr = np.asarray(X, dtype=float)
        arr = np.nan_to_num(arr)
        if method == "isolation_forest_remove":
            from sklearn.ensemble import IsolationForest

            mask = IsolationForest(contamination=contamination, random_state=seed).fit_predict(arr) == 1
        else:
            from sklearn.neighbors import LocalOutlierFactor

            mask = LocalOutlierFactor(contamination=contamination).fit_predict(arr) == 1
        if isinstance(X, pd.DataFrame):
            return X.loc[mask], (y[mask] if not isinstance(y, pd.Series) else y.loc[mask])
        return arr[mask], np.asarray(y)[mask]

    return FunctionSampler(func=_remove, validate=False)
