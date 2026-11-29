"""pandas dtype helpers robust to pandas 3 string dtypes."""

from __future__ import annotations

import pandas as pd


def is_cat_like(s: pd.Series) -> bool:
    """True for string/object/category/bool columns (non-numeric features)."""
    dt = s.dtype
    return (
        pd.api.types.is_object_dtype(dt)
        or isinstance(dt, pd.CategoricalDtype)
        or pd.api.types.is_string_dtype(dt)
        or pd.api.types.is_bool_dtype(dt)
    )


def is_numeric_feature(s: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(s.dtype) and not pd.api.types.is_bool_dtype(s.dtype)


def to_object_strings(s: pd.Series) -> pd.Series:
    """Convert to object dtype with str values and np.nan for missing (sklearn-friendly)."""
    out = s.astype(object)
    mask = s.isna()
    out = out.where(mask, out.astype(str))
    return out.where(~mask, other=float("nan"))
