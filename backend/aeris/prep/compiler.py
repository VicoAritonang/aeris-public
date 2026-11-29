"""Compile a PrepPipeline into an (imblearn) sklearn Pipeline for one model family (docs/04 §5 Compiler).

Structure produced:
    Pipeline([
      ("columns", ColumnTransformer([... one sub-pipeline per group of columns sharing a step chain ...,
                                     ... branch entries (interaction/polynomial) ...])),
      (global steps: feature_select / dim_reduce),
      (samplers: resample / outlier removers  -- training only),
    ])
The estimator is appended by the caller. Every learned transform lives inside the pipeline, so CV fits
it on training folds only (guardrail: fit-in-fold).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
    TargetEncoder,
)

from aeris.core.types import AerisError, ErrorCode
from aeris.prep import transformers as T
from aeris.prep.steps import (
    BRANCH_KINDS,
    CATEGORICAL_TYPES,
    COLUMN_KINDS,
    GLOBAL_KINDS,
    NUMERIC_TYPES,
    SAMPLER_KINDS,
    SAMPLER_OUTLIER_METHODS,
    PrepStep,
    resolve_selector,
    validate_step,
)

PrepClass = Literal["trees", "linear_nn_distance"]


@dataclass
class FamilyTraits:
    prep_class: PrepClass = "linear_nn_distance"
    handles_missing: bool = False
    needs_scaling: bool = True


@dataclass
class ColumnInfo:
    types: dict[str, str]                     # feature column -> inferred type
    cardinality: dict[str, int] = field(default_factory=dict)
    missing: dict[str, int] = field(default_factory=dict)
    numeric_dtype: dict[str, bool] = field(default_factory=dict)  # actual pandas dtype numeric?


@dataclass
class CompiledPipeline:
    pipeline: ImbPipeline
    auto_inserted: list[str]
    warnings: list[str]
    dropped_columns: list[str]
    class_weight_balanced: bool
    has_samplers: bool
    task: str


def _applies(step: PrepStep, traits: FamilyTraits) -> bool:
    return step.applies_to == "all_models" or step.applies_to == traits.prep_class


def _column_transformer_for(step: PrepStep, params: dict, ctype: str, task: str, seed: int) -> list[tuple[str, Any]]:
    k, m = step.kind, step.method
    if k == "impute":
        if ctype not in NUMERIC_TYPES and m in ("most_frequent", "constant"):
            fv = str(params.get("fill_value", T.MISSING_TOKEN)) if m == "constant" else T.MISSING_TOKEN
            return [("impute", T.StringImputer(strategy=m, fill_value=fv))]
        if m in ("median", "mean", "most_frequent"):
            return [("impute", SimpleImputer(strategy=m))]
        if m == "constant":
            fv = params.get("fill_value", 0)
            if ctype not in NUMERIC_TYPES:
                fv = str(fv)
            return [("impute", SimpleImputer(strategy="constant", fill_value=fv))]
        if m == "knn":
            return [("impute", KNNImputer(n_neighbors=int(params["n_neighbors"])))]
        if m == "iterative":
            est = None
            if params.get("estimator") == "extra_trees":
                from sklearn.ensemble import ExtraTreesRegressor

                est = ExtraTreesRegressor(n_estimators=30, random_state=seed)
            return [("impute", IterativeImputer(estimator=est, max_iter=int(params["max_iter"]), random_state=seed))]
    if k == "missing_indicator":
        strategy = "median" if ctype in NUMERIC_TYPES else "most_frequent"
        return [("impute_ind", SimpleImputer(strategy=strategy, add_indicator=True))]
    if k == "scale":
        return [("scale", {"standard": StandardScaler(), "minmax": MinMaxScaler(), "maxabs": MaxAbsScaler(),
                           "robust": RobustScaler(quantile_range=(params.get("q_low", 25.0), params.get("q_high", 75.0)))}[m or "standard"])]
    if k == "transform":
        if m == "yeo_johnson":
            return [("transform", PowerTransformer(method="yeo-johnson"))]
        if m == "box_cox":
            return [("transform", PowerTransformer(method="yeo-johnson"))]  # box_cox fails on non-positive; yeo is a superset
        if (m or "").startswith("quantile"):
            return [("transform", QuantileTransformer(n_quantiles=int(params["n_quantiles"]),
                                                      output_distribution="normal" if m == "quantile_normal" else "uniform",
                                                      random_state=seed))]
        if m == "log1p":
            return [("transform", FunctionTransformer(_signed_log1p, feature_names_out="one-to-one"))]
        if m == "sqrt":
            return [("transform", FunctionTransformer(_signed_sqrt, feature_names_out="one-to-one"))]
    if k == "encode":
        if m == "onehot":
            mf = params.get("min_frequency") or None
            return [("encode", OneHotEncoder(handle_unknown="infrequent_if_exist" if mf else "ignore",
                                             min_frequency=mf, max_categories=params.get("max_categories"),
                                             sparse_output=False))]
        if m in ("ordinal", "native"):
            return [("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                              encoded_missing_value=-2))]
        if m == "target":
            ttype = "continuous" if task == "regression" else ("binary" if task == "binary" else "multiclass")
            return [("encode", TargetEncoder(target_type=ttype, cv=int(params.get("cv", 5)), random_state=seed))]
        if m == "frequency":
            return [("encode", T.FrequencyEncoder())]
        if m == "binary":
            return [("encode", T.BinaryEncoder())]
        if m == "woe":
            if task != "binary":
                raise AerisError(ErrorCode.TASK_MISMATCH, "woe encoding requires a binary target")
            return [("encode", T.WOEEncoder())]
    if k == "rare_category_group":
        return [("rare", T.RareCategoryGrouper(min_frequency=float(params["min_frequency"])))]
    if k == "outlier":
        if m in ("clip_iqr", "clip_quantile", "winsorize"):
            return [("outlier", T.OutlierClipper(method=m, factor=float(params.get("factor", 1.5)),
                                                 q_low=float(params.get("q_low", 0.01)),
                                                 q_high=float(params.get("q_high", 0.99))))]
    if k == "bin":
        return [("bin", KBinsDiscretizer(n_bins=int(params["n_bins"]), strategy=m, encode="ordinal",
                                         quantile_method="averaged_inverted_cdf" if m == "quantile" else "linear")
                 if m == "quantile" else KBinsDiscretizer(n_bins=int(params["n_bins"]), strategy=m, encode="ordinal"))]
    if k == "datetime_features":
        return [("dt", T.DatetimeFeatures(method=m or "basic", reference=params.get("reference")))]
    if k == "text_tfidf":
        from sklearn.feature_extraction.text import TfidfVectorizer

        return [("flatten", T.Flatten1D()),
                ("tfidf", TfidfVectorizer(analyzer="word" if m == "word" else "char_wb",
                                          max_features=int(params["max_features"]),
                                          ngram_range=(1, int(params["ngram_max"])) if m == "word" else (2, max(3, int(params["ngram_max"]) + 2)),
                                          min_df=int(params["min_df"])))]
    if k == "text_embed":
        return [("embed", T.SentenceEmbedder(model_name=str(params.get("model_name") or "all-MiniLM-L6-v2")))]
    if k == "custom_plugin":
        from aeris.prep.registry import plugin_transformers

        return [(f"plugin_{m}", plugin_transformers()[m or ""](**params))]
    raise AerisError(ErrorCode.SCHEMA_INVALID, f"{k}.{m} is not a column step")


def _signed_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def _signed_sqrt(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.sqrt(np.abs(x))


def _global_step(step: PrepStep, params: dict, task: str, seed: int) -> tuple[str, Any]:
    from sklearn.feature_selection import (
        RFECV,
        SelectFromModel,
        SelectKBest,
        VarianceThreshold,
        f_classif,
        f_regression,
        mutual_info_classif,
        mutual_info_regression,
    )

    m = step.method
    clf = task in ("binary", "multiclass")
    if step.kind == "feature_select":
        if m == "variance_threshold":
            return "select", VarianceThreshold(threshold=float(params["threshold"]))
        if m == "correlation_filter":
            return "select", T.CorrelationFilter(threshold=float(params["threshold"]))
        if m in ("mutual_info_k_best", "f_test_k_best"):
            fn = (mutual_info_classif if clf else mutual_info_regression) if m == "mutual_info_k_best" else (
                f_classif if clf else f_regression)
            return "select", SelectKBest(fn, k=int(params["k"]))
        if m == "l1_model":
            from sklearn.linear_model import Lasso, LogisticRegression

            est = (LogisticRegression(penalty="l1", C=float(params["C"]), solver="liblinear", random_state=seed)
                   if clf else Lasso(alpha=1.0 / float(params["C"]), random_state=seed))
            return "select", SelectFromModel(est)
        if m in ("tree_importance", "boruta_lite"):
            from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor

            est = (ExtraTreesClassifier if clf else ExtraTreesRegressor)(n_estimators=200, random_state=seed)
            if m == "boruta_lite":
                return "select", SelectFromModel(est, threshold="1.25*mean")
            return "select", SelectFromModel(est, max_features=int(params["k"]), threshold=-np.inf)
        if m == "rfe_cv":
            from sklearn.linear_model import LogisticRegression, Ridge

            est = LogisticRegression(max_iter=2000) if clf else Ridge()
            return "select", RFECV(est, step=int(params["step"]), min_features_to_select=int(params["min_features"]), cv=3)
    if step.kind == "dim_reduce":
        if m == "pca":
            from sklearn.decomposition import PCA

            nc = params["n_components"]
            nc = float(nc) if 0 < float(nc) < 1 else int(nc)
            return "reduce", PCA(n_components=nc, random_state=seed)
        if m == "truncated_svd":
            from sklearn.decomposition import TruncatedSVD

            return "reduce", TruncatedSVD(n_components=int(params["n_components"]), random_state=seed)
        if m == "umap":
            import umap

            return "reduce", umap.UMAP(n_components=int(params["n_components"]), n_neighbors=int(params["n_neighbors"]),
                                       random_state=seed)
    raise AerisError(ErrorCode.SCHEMA_INVALID, f"{step.kind}.{m} is not a global step")


def _sampler_step(step: PrepStep, params: dict, task: str, seed: int, types: dict[str, str]) -> tuple[str, Any] | None:
    if step.kind == "outlier":
        return "outlier_remove", T.make_outlier_remover(step.method or "iqr", float(params["contamination"]), seed)
    m = step.method
    if m == "class_weight":
        return None
    if task not in ("binary", "multiclass"):
        raise AerisError(ErrorCode.TASK_MISMATCH, "resampling is only valid for classification")
    if m == "jev_augment":
        from imblearn import FunctionSampler

        from aeris.jev.augment import augment_resample

        if not params.get("rows_path"):
            raise AerisError(ErrorCode.SCHEMA_INVALID, "resample.jev_augment is not bound to an augmentation set",
                           hint="add it with add_prep_step and augment_id from jev_augment")
        return "jev_augment", FunctionSampler(func=augment_resample, kw_args={"rows_path": str(params["rows_path"])},
                                              validate=False)
    from imblearn import combine, over_sampling, under_sampling

    ss = params.get("sampling_strategy") or "auto"
    kn = int(params.get("k_neighbors") or 5)
    if m == "random_over":
        return "resample", over_sampling.RandomOverSampler(sampling_strategy=ss, random_state=seed)
    if m == "random_under":
        return "resample", under_sampling.RandomUnderSampler(sampling_strategy=ss, random_state=seed)
    if m == "smote":
        return "resample", over_sampling.SMOTE(sampling_strategy=ss, k_neighbors=kn, random_state=seed)
    if m == "borderline_smote":
        return "resample", over_sampling.BorderlineSMOTE(sampling_strategy=ss, k_neighbors=kn, random_state=seed)
    if m == "adasyn":
        return "resample", over_sampling.ADASYN(sampling_strategy=ss, n_neighbors=kn, random_state=seed)
    if m == "smote_nc":
        # after the column transformer everything is numeric; SMOTE-NC degenerates to SMOTE here
        return "resample", over_sampling.SMOTE(sampling_strategy=ss, k_neighbors=kn, random_state=seed)
    if m == "smote_tomek":
        return "resample", combine.SMOTETomek(sampling_strategy=ss, random_state=seed,
                                              smote=over_sampling.SMOTE(k_neighbors=kn, random_state=seed))
    if m == "smote_enn":
        return "resample", combine.SMOTEENN(sampling_strategy=ss, random_state=seed,
                                            smote=over_sampling.SMOTE(k_neighbors=kn, random_state=seed))
    raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown resample method {m}")


def compile_pipeline(steps: list[PrepStep], info: ColumnInfo, traits: FamilyTraits, task: str,
                     seed: int = 42, max_features: int = 5000) -> CompiledPipeline:
    types = info.types
    auto: list[str] = []
    warnings: list[str] = []
    dropped: list[str] = []
    resolved: list[tuple[PrepStep, dict, list[str]]] = []
    for st in steps:
        params = validate_step(st, types)
        cols = resolve_selector(st.columns, types) if st.kind not in GLOBAL_KINDS | SAMPLER_KINDS else []
        if st.kind == "outlier" and st.method in SAMPLER_OUTLIER_METHODS:
            cols = []
        resolved.append((st, params, cols))

    # per-column chains
    chains: dict[str, list[tuple[str, Any]]] = {}
    chain_sig: dict[str, list[str]] = {}
    for c, t in types.items():
        if t in ("id", "constant"):
            dropped.append(c)
            continue
        chain: list[tuple[str, Any]] = []
        sig: list[str] = []
        kinds_present: set[str] = set()
        for i, (st, params, cols) in enumerate(resolved):
            if st.kind in COLUMN_KINDS and c in cols and _applies(st, traits):
                if st.kind == "outlier" and st.method in SAMPLER_OUTLIER_METHODS:
                    continue
                for nm, tr in _column_transformer_for(st, params, t, task, seed):
                    chain.append((f"{nm}_{i}", tr))
                sig.append(f"s{i}")
                kinds_present.add(st.kind)
                if st.kind == "missing_indicator":
                    kinds_present.add("impute")
        is_numeric_dtype = info.numeric_dtype.get(c, t in NUMERIC_TYPES)
        if t in CATEGORICAL_TYPES or (t in ("text", "datetime") and not is_numeric_dtype and not kinds_present) or (
                not is_numeric_dtype and t not in ("text", "datetime")):
            # categorical path: normalize strings first
            if not is_numeric_dtype:
                chain.insert(0, ("tostr", T.ToStringCategorical()))
                sig.insert(0, "tostr")
                if "impute" not in kinds_present and t not in ("text", "datetime"):
                    # missing as its own category; also maps unseen values (keeps ONNX/python identical)
                    chain.insert(1, ("impute_cat", T.StringImputer(strategy="constant")))
                    sig.insert(1, "imp_cat")
            if t == "text" and not kinds_present & {"text_tfidf", "text_embed"}:
                if info.cardinality.get(c, 0) > 0:
                    chain.append(("tfidf_auto", None))  # placeholder replaced below
            if "encode" not in kinds_present and not (t == "text" and kinds_present & {"text_tfidf", "text_embed"}):
                if t == "datetime" and not is_numeric_dtype:
                    pass
                elif is_numeric_dtype and t in CATEGORICAL_TYPES:
                    # integer/boolean coded categoricals: keep numeric codes (ordinal semantics) and impute
                    if info.missing.get(c, 0) and "impute" not in kinds_present and not traits.handles_missing:
                        chain.insert(0, ("impute_auto", SimpleImputer(strategy="most_frequent")))
                        sig.insert(0, "imp_mf")
                        auto.append(f"impute.most_frequent on {c}")
                else:
                    card = info.cardinality.get(c, 0)
                    if traits.prep_class == "trees" or card > 15:
                        if card > 15 and traits.prep_class != "trees" and task in ("binary", "multiclass", "regression"):
                            ttype = "continuous" if task == "regression" else ("binary" if task == "binary" else "multiclass")
                            chain.append(("encode_auto", TargetEncoder(target_type=ttype, random_state=seed)))
                            sig.append("enc_target")
                            auto.append(f"encode.target on {c} (cardinality {card})")
                        else:
                            chain.append(("encode_auto", OrdinalEncoder(handle_unknown="use_encoded_value",
                                                                        unknown_value=-1, encoded_missing_value=-2)))
                            sig.append("enc_ord")
                            auto.append(f"encode.ordinal on {c}")
                    else:
                        chain.append(("encode_auto", OneHotEncoder(handle_unknown="ignore", sparse_output=False)))
                        sig.append("enc_ohe")
                        auto.append(f"encode.onehot on {c}")
        if t == "datetime" and "datetime_features" not in kinds_present:
            chain = [x for x in chain if x[0] != "tostr"]
            sig = [s for s in sig if s != "tostr"]
            chain.insert(0, ("dt_auto", T.DatetimeFeatures(method="calendar")))
            sig.insert(0, "dt_auto")
            auto.append(f"datetime_features.calendar on {c}")
            if not traits.handles_missing:
                chain.insert(1, ("impute_dt", SimpleImputer(strategy="median")))
                sig.insert(1, "imp_med")
        if t == "text" and not kinds_present & {"text_tfidf", "text_embed"}:
            from sklearn.feature_extraction.text import TfidfVectorizer

            chain = [x for x in chain if x[0] not in ("tostr", "tfidf_auto", "encode_auto")]
            chain = [("flatten", T.Flatten1D()), ("tfidf_auto", TfidfVectorizer(max_features=2000, min_df=2))]
            sig = ["tfidf_auto"]
            auto.append(f"text_tfidf.word on {c}")
        chain = [x for x in chain if x[1] is not None]
        if t in NUMERIC_TYPES and is_numeric_dtype:
            if info.missing.get(c, 0) and "impute" not in kinds_present and not traits.handles_missing:
                chain.insert(0, ("impute_auto", SimpleImputer(strategy="median")))
                sig.insert(0, "imp_med")
                auto.append(f"impute.median on {c}")
            if traits.needs_scaling and "scale" not in kinds_present and not (
                    kinds_present & {"transform", "bin"}):
                chain.append(("scale_auto", StandardScaler()))
                sig.append("scale_auto")
        if not chain:
            chain = [("passthrough", "passthrough")]
            sig = ["pass"]
        if t == "text":
            sig = [*sig, f"textcol:{c}"]  # text columns are always their own group (1D input)
        chains[c] = chain
        chain_sig[c] = sig

    if any("scale_auto" in s for s in chain_sig.values()):
        auto.append("scale.standard on numeric columns (model needs scaling)")

    # group columns by identical chain signature
    groups: dict[tuple[str, ...], list[str]] = {}
    for c, sig in chain_sig.items():
        groups.setdefault(tuple(sig), []).append(c)
    entries: list[tuple[str, Any, Any]] = []
    for gi, (gsig, cols) in enumerate(groups.items()):
        chain = chains[cols[0]]
        is_text = any(s.startswith("textcol:") for s in gsig)
        if chain == [("passthrough", "passthrough")]:
            entries.append((f"g{gi}_pass", "passthrough", cols))
        else:
            from sklearn.base import clone

            sub = Pipeline([(nm, clone(tr)) for nm, tr in chain])
            entries.append((f"g{gi}", sub, cols[0] if is_text else cols))
    # branch steps
    for i, (st, params, cols) in enumerate(resolved):
        if st.kind in BRANCH_KINDS and _applies(st, traits):
            pre = [("impute", SimpleImputer(strategy="median"))]
            if st.kind == "interaction":
                tr = T.PairwiseInteractions(method=st.method or "product")
            else:
                tr = PolynomialFeatures(degree=int(params["degree"]), interaction_only=st.method == "interaction_only",
                                        include_bias=False)
                n_out = sum(1 for _ in range(len(cols))) ** int(params["degree"])
                if n_out > 500:
                    raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"polynomial would create ~{n_out} features (>500)",
                                   hint="select fewer columns or use interaction_only")
            entries.append((f"branch{i}_{st.kind}", Pipeline([*pre, ("t", tr)]), cols))
    if not entries:
        raise AerisError(ErrorCode.INCOMPATIBLE_STEP, "pipeline has no usable feature columns",
                       hint="check feature_columns in set_task")
    ct = ColumnTransformer(entries, remainder="drop", sparse_threshold=0.0, verbose_feature_names_out=False)
    pipe_steps: list[tuple[str, Any]] = [("columns", ct)]
    for i, (st, params, _cols) in enumerate(resolved):
        if st.kind in GLOBAL_KINDS and _applies(st, traits):
            nm, tr = _global_step(st, params, task, seed)
            pipe_steps.append((f"{nm}_{i}", tr))
    class_weight = False
    has_samplers = False
    for i, (st, params, _cols) in enumerate(resolved):
        is_sampler = st.kind in SAMPLER_KINDS or (st.kind == "outlier" and st.method in SAMPLER_OUTLIER_METHODS)
        if is_sampler and _applies(st, traits):
            if st.kind == "resample" and st.method == "class_weight":
                class_weight = True
                continue
            res = _sampler_step(st, params, task, seed, types)
            if res and res[0] == "jev_augment":
                # synthetic raw rows must pass through every transform, and the sampler needs the raw frame
                # indexed by train position (fold-safety rule, aeris.jev.augment)
                pipe_steps.insert(0, (f"{res[0]}_{i}", res[1]))
                has_samplers = True
            elif res:
                pipe_steps.append((f"{res[0]}_{i}", res[1]))
                has_samplers = True
    if dropped:
        warnings.append(f"dropped id/constant columns: {dropped}")
    return CompiledPipeline(pipeline=ImbPipeline(pipe_steps), auto_inserted=auto, warnings=warnings,
                            dropped_columns=dropped, class_weight_balanced=class_weight, has_samplers=has_samplers,
                            task=task)


def strip_samplers(pipe: ImbPipeline) -> Pipeline:
    """Inference pipeline: remove training-only sampler steps (docs/10 §1)."""
    keep = [(n, s) for n, s in pipe.steps if not (hasattr(s, "fit_resample"))]
    return Pipeline(keep)


def feature_names_out(fitted_prep: Any, n_features: int) -> list[str]:
    try:
        return [str(x) for x in fitted_prep.get_feature_names_out()]
    except Exception:
        return [f"f{i}" for i in range(n_features)]
