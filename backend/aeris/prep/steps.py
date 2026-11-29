"""PrepStep / PrepPipeline models and the method+param registry (docs/04 §5, docs/07 §4)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from aeris.core.types import AerisError, ErrorCode, Param, closest_matches, params_to_dict

StepKind = Literal["impute", "scale", "transform", "encode", "outlier", "bin", "polynomial", "interaction",
                   "datetime_features", "text_tfidf", "text_embed", "feature_select", "dim_reduce",
                   "rare_category_group", "missing_indicator", "resample", "custom_plugin"]
AppliesTo = Literal["all_models", "linear_nn_distance", "trees"]


class ColumnSelector(BaseModel):
    model_config = ConfigDict(extra="forbid")
    mode: Literal["names", "dtype", "all_numeric", "all_categorical", "regex", "all"]
    names: list[str] | None = None  # column names (mode=names) or inferred types (mode=dtype)
    pattern: str | None = None


class PrepStep(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: StepKind
    columns: ColumnSelector
    method: str | None = Field(None, description="method for the kind; may be null for single-method kinds")
    params: list[Param] = Field(default_factory=list)
    applies_to: AppliesTo = "all_models"
    rationale: str | None = None

    @model_validator(mode="after")
    def _default_method(self) -> PrepStep:
        methods = STEP_METHODS.get(self.kind) or {}
        if self.kind != "custom_plugin" and methods and (self.method is None or self.method == self.kind)                 and len(methods) == 1:
            self.method = next(iter(methods))
        if self.method is None:
            raise ValueError(f"method is required for {self.kind}; valid: {list(methods)}")
        return self


class PrepPipeline(BaseModel):
    id: str
    version: int
    dataset_version_id: str
    name: str | None = None
    steps: list[PrepStep] = Field(default_factory=list)


class ParamSpec(BaseModel):
    name: str
    type: Literal["int", "float", "str", "bool", "number_or_str"]
    default: float | int | str | bool | None = None
    low: float | None = None
    high: float | None = None
    choices: list[str] | None = None
    description: str = ""


def P(name, type_, default=None, low=None, high=None, choices=None, d=""):
    return ParamSpec(name=name, type=type_, default=default, low=low, high=high, choices=choices, description=d)


# kind -> method -> params
STEP_METHODS: dict[str, dict[str, list[ParamSpec]]] = {
    "impute": {
        "median": [], "mean": [], "most_frequent": [],
        "constant": [P("fill_value", "number_or_str", 0)],
        "knn": [P("n_neighbors", "int", 5, 2, 20)],
        "iterative": [P("max_iter", "int", 10, 5, 30), P("estimator", "str", "bayesian_ridge",
                                                         choices=["bayesian_ridge", "extra_trees"])],
    },
    "missing_indicator": {"indicator": []},
    "scale": {
        "standard": [], "minmax": [], "maxabs": [],
        "robust": [P("q_low", "float", 25.0, 1, 49), P("q_high", "float", 75.0, 51, 99)],
    },
    "transform": {
        "yeo_johnson": [], "box_cox": [], "log1p": [], "sqrt": [],
        "quantile_normal": [P("n_quantiles", "int", 1000, 10, 1000)],
        "quantile_uniform": [P("n_quantiles", "int", 1000, 10, 1000)],
    },
    "encode": {
        "onehot": [P("min_frequency", "float", 0.0, 0.0, 0.05), P("max_categories", "int", None, 2, 200)],
        "ordinal": [], "native": [], "frequency": [], "binary": [], "woe": [],
        "target": [P("cv", "int", 5, 2, 10)],
    },
    "rare_category_group": {"threshold": [P("min_frequency", "float", 0.01, 0.005, 0.05)]},
    "outlier": {
        "clip_iqr": [P("factor", "float", 1.5, 1.0, 3.0)],
        "clip_quantile": [P("q_low", "float", 0.01, 0.0, 0.1), P("q_high", "float", 0.99, 0.9, 1.0)],
        "winsorize": [],
        "isolation_forest_remove": [P("contamination", "float", 0.05, 0.01, 0.1)],
        "lof_remove": [P("contamination", "float", 0.05, 0.01, 0.1)],
    },
    "bin": {m: [P("n_bins", "int", 5, 3, 20)] for m in ("uniform", "quantile", "kmeans")},
    "polynomial": {"degree2": [P("degree", "int", 2, 2, 3)], "interaction_only": [P("degree", "int", 2, 2, 3)]},
    "interaction": {"pairwise_products": [], "ratios": []},
    "datetime_features": {"calendar": [], "cyclical": [], "elapsed": [P("reference", "str", None)]},
    "text_tfidf": {m: [P("max_features", "int", 5000, 100, 50000), P("ngram_max", "int", 1, 1, 3),
                       P("min_df", "int", 1, 1, 20)] for m in ("word", "char_wb")},
    "text_embed": {"sentence_transformer": [P("model_name", "str", "all-MiniLM-L6-v2")]},
    "feature_select": {
        "variance_threshold": [P("threshold", "float", 0.0, 0.0, 1.0)],
        "correlation_filter": [P("threshold", "float", 0.95, 0.7, 0.999)],
        "mutual_info_k_best": [P("k", "int", 10, 1, 5000)],
        "f_test_k_best": [P("k", "int", 10, 1, 5000)],
        "l1_model": [P("C", "float", 1.0, 1e-4, 100)],
        "tree_importance": [P("k", "int", 20, 1, 5000)],
        "rfe_cv": [P("step", "int", 1, 1, 50), P("min_features", "int", 1, 1, 500)],
        "boruta_lite": [P("iterations", "int", 10, 3, 50)],
    },
    "dim_reduce": {
        "pca": [P("n_components", "float", 0.95, 0.5, 5000, d="int count, or float in (0,1) = variance ratio")],
        "truncated_svd": [P("n_components", "int", 50, 2, 5000)],
        "umap": [P("n_components", "int", 10, 2, 100), P("n_neighbors", "int", 15, 5, 100)],
    },
    "resample": {
        "class_weight": [],
        **{m: [P("sampling_strategy", "str", "auto", choices=["auto", "minority", "not majority", "all"]),
               P("k_neighbors", "int", 5, 2, 10)]
           for m in ("smote", "borderline_smote", "adasyn", "smote_nc", "smote_tomek", "smote_enn")},
        "random_over": [P("sampling_strategy", "str", "auto", choices=["auto", "minority", "not majority", "all"])],
        "random_under": [P("sampling_strategy", "str", "auto", choices=["auto", "majority", "not minority", "all"])],
        "jev_augment": [P("augment_id", "str", None, d="augmentation set id from jev_augment"),
                        P("rows_path", "str", None, d="set by the engine")],
    },
    "custom_plugin": {},
}

COLUMN_KINDS = {"impute", "missing_indicator", "scale", "transform", "encode", "rare_category_group", "outlier",
                "bin", "datetime_features", "text_tfidf", "text_embed", "custom_plugin"}
BRANCH_KINDS = {"interaction", "polynomial"}
GLOBAL_KINDS = {"feature_select", "dim_reduce"}
SAMPLER_KINDS = {"resample"}
SAMPLER_OUTLIER_METHODS = {"isolation_forest_remove", "lof_remove"}

NUMERIC_TYPES = {"numeric", "integer"}
CATEGORICAL_TYPES = {"categorical", "boolean"}


def resolve_selector(sel: ColumnSelector, types: dict[str, str]) -> list[str]:
    cols = list(types)
    if sel.mode == "all":
        return cols
    if sel.mode == "all_numeric":
        return [c for c in cols if types[c] in NUMERIC_TYPES]
    if sel.mode == "all_categorical":
        return [c for c in cols if types[c] in CATEGORICAL_TYPES]
    if sel.mode == "dtype":
        want = set(sel.names or [])
        return [c for c in cols if types[c] in want]
    if sel.mode == "regex":
        if not sel.pattern:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "regex selector requires pattern")
        rx = re.compile(sel.pattern)
        return [c for c in cols if rx.search(c)]
    names = sel.names or []
    for n in names:
        if n not in types:
            raise AerisError(ErrorCode.UNKNOWN_COLUMN, f"unknown column {n!r} in selector",
                           hint=f"closest: {closest_matches(n, cols)}; feature columns: {cols[:60]}")
    return list(names)


def validate_step(step: PrepStep, types: dict[str, str]) -> dict:
    """Validate method + params + column compatibility. Returns resolved params dict (with defaults)."""
    methods = STEP_METHODS.get(step.kind)
    if methods is None:
        raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown step kind {step.kind}")
    if step.kind == "custom_plugin":
        from aeris.prep.registry import plugin_transformers

        if step.method not in plugin_transformers():
            raise AerisError(ErrorCode.UNKNOWN_ID, f"unknown plugin transformer {step.method!r}",
                           hint=f"registered: {list(plugin_transformers())}")
        return params_to_dict(step.params)
    if step.method not in methods:
        raise AerisError(ErrorCode.SCHEMA_INVALID, f"invalid method {step.method!r} for {step.kind}",
                       hint=f"valid methods: {list(methods)}")
    specs = {p.name: p for p in methods[step.method]}
    given = params_to_dict(step.params)
    resolved = {k: v.default for k, v in specs.items()}
    for k, v in given.items():
        if k not in specs:
            raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown param {k!r} for {step.kind}.{step.method}",
                           hint=f"valid params: {list(specs)}")
        sp = specs[k]
        if v is not None and sp.type in ("int", "float"):
            try:
                v = int(v) if sp.type == "int" and float(v).is_integer() else float(v)
            except (TypeError, ValueError) as e:
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"param {k} must be numeric") from e
            if (sp.low is not None and v < sp.low) or (sp.high is not None and v > sp.high):
                raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"param {k}={v} out of range",
                               hint=f"allowed range [{sp.low}, {sp.high}]")
        if sp.choices and v is not None and str(v) not in sp.choices:
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"param {k}={v} not allowed", hint=f"choices: {sp.choices}")
        resolved[k] = v
    cols = resolve_selector(step.columns, types)
    if step.kind not in GLOBAL_KINDS | SAMPLER_KINDS and not cols:
        raise AerisError(ErrorCode.INCOMPATIBLE_STEP, f"selector matched no columns for {step.kind}",
                       hint=f"column types: {types}")
    numeric_only = {"scale", "transform", "bin", "polynomial", "interaction"} | (
        {"outlier"} if step.method not in SAMPLER_OUTLIER_METHODS else set())
    if step.kind in numeric_only:
        bad = [c for c in cols if types[c] not in NUMERIC_TYPES]
        if bad:
            raise AerisError(ErrorCode.INCOMPATIBLE_STEP, f"{step.kind} requires numeric columns; got non-numeric {bad}",
                           hint="restrict the selector to numeric columns (mode=all_numeric)")
    if step.kind in ("encode", "rare_category_group"):
        bad = [c for c in cols if types[c] not in CATEGORICAL_TYPES | {"text"}]
        if bad:
            raise AerisError(ErrorCode.INCOMPATIBLE_STEP, f"{step.kind} applies to categorical columns; got {bad}",
                           hint="use mode=all_categorical")
    if step.kind in ("text_tfidf", "text_embed"):
        bad = [c for c in cols if types[c] != "text"]
        if bad:
            raise AerisError(ErrorCode.INCOMPATIBLE_STEP, f"{step.kind} applies to text columns; got {bad}")
    if step.kind == "datetime_features":
        bad = [c for c in cols if types[c] != "datetime"]
        if bad:
            raise AerisError(ErrorCode.INCOMPATIBLE_STEP, f"datetime_features applies to datetime columns; got {bad}")
    if step.kind == "impute" and step.method in ("median", "mean", "knn", "iterative"):
        bad = [c for c in cols if types[c] not in NUMERIC_TYPES]
        if bad:
            raise AerisError(ErrorCode.INCOMPATIBLE_STEP, f"impute.{step.method} needs numeric columns; got {bad}",
                           hint="use method=most_frequent or constant for categorical columns")
    if step.kind == "transform" and step.method == "box_cox":
        pass  # positivity is checked at fit time (falls back to yeo_johnson with a warning)
    return resolved


def step_summary(step: PrepStep) -> str:
    p = ", ".join(f"{x.name}={x.value}" for x in step.params)
    sel = step.columns.mode if step.columns.mode != "names" else ",".join((step.columns.names or [])[:4])
    extra = f" [{step.applies_to}]" if step.applies_to != "all_models" else ""
    return f"{step.kind}.{step.method}({p}) on {sel}{extra}"


def auto_pipeline_steps(base: str, types: dict[str, str], cardinality: dict[str, int],
                        missing: dict[str, int]) -> list[PrepStep]:
    """Explicit steps for create_pipeline base=auto_minimal|auto_standard (docs/07 §4)."""
    if base == "empty":
        return []
    steps: list[PrepStep] = []
    nums = [c for c, t in types.items() if t in NUMERIC_TYPES]
    cats = [c for c, t in types.items() if t in CATEGORICAL_TYPES]
    num_missing = [c for c in nums if missing.get(c, 0) > 0]
    cat_missing = [c for c in cats if missing.get(c, 0) > 0]
    if num_missing:
        steps.append(PrepStep(kind="impute", columns=ColumnSelector(mode="names", names=num_missing), method="median",
                              rationale="auto: median imputation for numeric columns with missing values"))
    if cat_missing:
        steps.append(PrepStep(kind="impute", columns=ColumnSelector(mode="names", names=cat_missing),
                              method="most_frequent", rationale="auto: mode imputation for categoricals"))
    low = [c for c in cats if cardinality.get(c, 0) <= 15]
    high = [c for c in cats if cardinality.get(c, 0) > 15]
    if low:
        steps.append(PrepStep(kind="encode", columns=ColumnSelector(mode="names", names=low), method="onehot",
                              rationale="auto: one-hot for low-cardinality categoricals"))
    if high:
        steps.append(PrepStep(kind="encode", columns=ColumnSelector(mode="names", names=high), method="ordinal",
                              rationale="auto: ordinal for high-cardinality categoricals (trees)"))
    if base == "auto_standard" and nums:
        steps.append(PrepStep(kind="scale", columns=ColumnSelector(mode="all_numeric"), method="standard",
                              applies_to="linear_nn_distance",
                              rationale="auto: standardize numeric features for linear/NN/distance models"))
    return steps
