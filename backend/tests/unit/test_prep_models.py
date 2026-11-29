import numpy as np
import pandas as pd
import pytest

from aeris.core.types import AerisError, ErrorCode
from aeris.data.io import load_builtin, sanitize_columns, to_pandas
from aeris.data.profile import profile_dataset
from aeris.prep.compiler import ColumnInfo, FamilyTraits, compile_pipeline, strip_samplers
from aeris.prep.steps import ColumnSelector, PrepStep, auto_pipeline_steps, validate_step


def _penguins():
    df, _ = sanitize_columns(load_builtin("penguins"))
    p = profile_dataset(df, "species")
    pdf = to_pandas(df)
    feats = [c for c in pdf.columns if c != "species"]
    info = ColumnInfo(types={c: p.column(c).inferred_type for c in feats},
                      cardinality={c: p.column(c).unique for c in feats},
                      missing={c: p.column(c).missing for c in feats},
                      numeric_dtype={c: bool(pd.api.types.is_numeric_dtype(pdf[c])) for c in feats})
    return pdf, feats, info


def test_compiler_handles_missing_and_categoricals():
    pdf, feats, info = _penguins()
    y = pdf["species"].astype(str).values
    for traits in (FamilyTraits("trees", True, False), FamilyTraits("linear_nn_distance", False, True)):
        cp = compile_pipeline(auto_pipeline_steps("auto_standard", info.types, info.cardinality, info.missing), info,
                              traits, "multiclass")
        Xt = strip_samplers(cp.pipeline).fit_transform(pdf[feats], y)
        assert not np.isnan(np.asarray(Xt, dtype=float)).any()


def test_resample_only_at_fit():
    pdf, feats, info = _penguins()
    y = pdf["species"].astype(str).values
    steps = [PrepStep(kind="resample", columns=ColumnSelector(mode="all"), method="random_over")]
    cp = compile_pipeline(steps, info, FamilyTraits(), "multiclass")
    Xr, yr = cp.pipeline.fit_resample(pdf[feats], y)
    assert len(yr) > len(y)
    assert strip_samplers(cp.pipeline).transform(pdf[feats]).shape[0] == len(y)


def test_validate_step_errors():
    _, _, info = _penguins()
    with pytest.raises(AerisError) as e:
        validate_step(PrepStep(kind="scale", columns=ColumnSelector(mode="names", names=["island"]), method="standard"), info.types)
    assert e.value.code == ErrorCode.INCOMPATIBLE_STEP
    with pytest.raises(AerisError) as e:
        validate_step(PrepStep(kind="scale", columns=ColumnSelector(mode="all_numeric"), method="zscore"), info.types)
    assert e.value.code == ErrorCode.SCHEMA_INVALID
    with pytest.raises(AerisError) as e:
        validate_step(PrepStep(kind="bin", columns=ColumnSelector(mode="all_numeric"), method="uniform",
                               params=[{"name": "n_bins", "value": 99}]), info.types)
    assert e.value.code == ErrorCode.PARAM_OUT_OF_RANGE


def test_fit_in_fold_scaler_uses_train_only():
    """Property: transform of fold B equals transform with params learned on fold A only."""
    pdf, feats, info = _penguins()
    steps = auto_pipeline_steps("auto_standard", info.types, info.cardinality, info.missing)
    cp = compile_pipeline(steps, info, FamilyTraits(), "multiclass")
    a, b = pdf.iloc[:200], pdf.iloc[200:]
    y = pdf["species"].astype(str).values
    pipe = strip_samplers(cp.pipeline).fit(a[feats], y[:200])
    t1 = pipe.transform(b[feats])
    pipe2 = strip_samplers(compile_pipeline(steps, info, FamilyTraits(), "multiclass").pipeline).fit(a[feats], y[:200])
    assert np.allclose(np.asarray(t1, float), np.asarray(pipe2.transform(b[feats]), float))


def test_registry_all_families_build():
    from aeris.models.build import build_estimator
    from aeris.models.registry import all_specs

    for fam, spec in all_specs().items():
        if fam in ("ensemble", "tabpfn"):
            continue
        task = "multiclass" if "multiclass" in spec.tasks else "regression"
        est, _ = build_estimator(fam, task, {}, 0, 3)
        assert hasattr(est, "fit")


def test_param_validation():
    from aeris.models.registry import get_spec, validate_params

    with pytest.raises(AerisError) as e:
        validate_params(get_spec("knn"), {"n_neighbors": 9999}, "multiclass")
    assert e.value.code == ErrorCode.PARAM_OUT_OF_RANGE
    with pytest.raises(AerisError) as e:
        validate_params(get_spec("random_forest"), {"min_samples_split": 3}, "multiclass")
    assert "min_samples_leaf" in e.value.hint
