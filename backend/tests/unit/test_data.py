import numpy as np
import pytest

from aeris.core.types import AerisError, ErrorCode
from aeris.data.clean import CleanOp, apply_ops
from aeris.data.io import load_builtin, sanitize_columns, sanitize_name, to_pandas
from aeris.data.leakage import check_leakage
from aeris.data.profile import profile_dataset
from aeris.data.split import default_split_spec, make_split


def test_sanitize_names():
    assert sanitize_name("petal width (cm)") == "petal_width_cm"
    assert sanitize_name("1st col") == "c_1st_col"


def test_iris_profile_detects_ordering_and_duplicate(iris_df):
    p = profile_dataset(iris_df, "species")
    assert p.ordering.ordered
    assert p.duplicate_rows == 1
    assert p.target.suggested_task == "multiclass"
    assert p.target.class_counts == {"setosa": 50, "versicolor": 50, "virginica": 50}
    assert p.correlations.mutual_info[0].feature.startswith("petal")


def test_ordering_not_flagged_when_shuffled(iris_df):
    p = profile_dataset(iris_df.sample(fraction=1.0, shuffle=True, seed=1), "species")
    assert not p.ordering.ordered


def test_titanic_leak_detected():
    df, _ = sanitize_columns(load_builtin("titanic"))
    rep = check_leakage(to_pandas(df), "survived", "binary", None)
    assert rep.verdict == "leaky" and "alive" in rep.leaky_columns


def test_iris_leakage_not_leaky(iris_df):
    rep = check_leakage(to_pandas(iris_df), "species", "multiclass", None)
    assert rep.verdict != "leaky"


def test_split_guardrail_unshuffled_ordered(iris_df):
    spec = default_split_spec(150, "multiclass", 42, True, target="species")
    spec.shuffle = False
    with pytest.raises(AerisError) as e:
        make_split(to_pandas(iris_df), spec, ordered=True)
    assert e.value.code == ErrorCode.GUARDRAIL_VIOLATION


def test_split_disjoint_and_stratified(iris_df):
    pdf = to_pandas(iris_df)
    spec = default_split_spec(150, "multiclass", 42, True, target="species")
    r = make_split(pdf, spec, ordered=True)
    assert not set(r.train_idx) & set(r.holdout_idx)
    assert len(r.holdout_idx) == 30
    counts = pdf.iloc[r.holdout_idx].species.value_counts()
    assert counts.min() == counts.max() == 10
    for tr, va in r.folds:
        assert max(tr + va) < len(r.train_idx)


def test_clean_ops(iris_df):
    out, rep = apply_ops(iris_df, [CleanOp(kind="drop_duplicates"),
                                   CleanOp(kind="drop_columns", columns=["sepal_width_cm"])], "species")
    assert out.height == 149 and "sepal_width_cm" not in out.columns
    with pytest.raises(AerisError):
        apply_ops(iris_df, [CleanOp(kind="drop_columns", columns=["species"])], "species")
    with pytest.raises(AerisError) as e:
        apply_ops(iris_df, [CleanOp(kind="drop_columns", columns=["sepal_widht_cm"])], "species")
    assert e.value.code == ErrorCode.UNKNOWN_COLUMN and "sepal_width_cm" in e.value.hint


def test_replace_sentinel_makes_numeric():
    import polars as pl

    from aeris.data.clean import ValueMapping

    df = pl.DataFrame({"a": ["1", "?", "3"], "y": ["x", "y", "x"]})
    out, _ = apply_ops(df, [CleanOp(kind="replace_values", mapping=[ValueMapping(column="a", from_value="?", to_value=None)])])
    assert out.schema["a"] == pl.Float64 and out["a"].null_count() == 1
    assert np.isclose(out["a"].sum(), 4)
