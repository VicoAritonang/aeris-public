"""Model family registry (docs/05). Each family: traits, param specs, default search space, builder."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel

from aeris.core.types import AerisError, ErrorCode, Param, closest_matches, params_to_dict
from aeris.prep.compiler import FamilyTraits

Tier = Literal["baseline", "classical", "gbdt", "dl", "foundation", "meta"]


class ParamSpec(BaseModel):
    name: str
    type: Literal["int", "float", "str", "bool", "int_or_none", "float_or_str"]
    default: Any = None
    low: float | None = None
    high: float | None = None
    choices: list[Any] | None = None
    description: str = ""


class ParamSpace(BaseModel):
    name: str
    type: Literal["int", "float", "categorical"]
    low: float | None = None
    high: float | None = None
    log: bool = False
    choices: list[float | int | str | bool | None] | None = None


@dataclass
class ModelFamilySpec:
    family: str
    display_name: str
    tasks: set[str]
    tier: Tier
    traits: FamilyTraits
    handles_categorical: Literal["no", "native", "ordinal_ok"]
    params: list[ParamSpec]
    space: list[ParamSpace]
    builder: Callable[[str, dict, int, int | None], Any]
    max_rows_hint: int | None = None
    supports_gpu: bool = False
    onnx_export: Literal["yes", "partial", "no"] = "yes"
    notes: str = ""
    requires: str | None = None  # optional import needed
    est_cost: float = 1.0  # relative fit-cost factor
    extra: dict = field(default_factory=dict)


UNIVERSAL_PARAMS = [
    ParamSpec(name="calibration", type="str", default="none", choices=["none", "sigmoid", "isotonic"],
              description="probability calibration wrapper (classifiers)"),
    ParamSpec(name="class_weight", type="str", default="none", choices=["none", "balanced"],
              description="class weighting (classifiers)"),
    ParamSpec(name="target_transform", type="str", default="none", choices=["none", "log1p", "yeo_johnson"],
              description="regression target transform"),
]

_REGISTRY: dict[str, ModelFamilySpec] = {}


def register(spec: ModelFamilySpec) -> None:
    _REGISTRY[spec.family] = spec


def get_spec(family: str) -> ModelFamilySpec:
    _ensure_loaded()
    if family not in _REGISTRY:
        raise AerisError(ErrorCode.UNKNOWN_ID, f"unknown model family {family!r}",
                       hint=f"closest: {closest_matches(family, list(_REGISTRY))}; valid: {sorted(_REGISTRY)}")
    return _REGISTRY[family]


def all_specs() -> dict[str, ModelFamilySpec]:
    _ensure_loaded()
    return dict(_REGISTRY)


_loaded = False


def _ensure_loaded() -> None:
    global _loaded
    if _loaded:
        return
    _loaded = True
    from aeris.models import (
        dl_specs,  # noqa: F401
        plugins,
        specs,  # noqa: F401  registers built-ins
    )

    plugins.load_plugins()


# Common library-native names the LLM may use -> our canonical param names (only applied if the canonical one
# exists for the family and is not given explicitly).
PARAM_ALIASES: dict[str, dict[str, str]] = {
    "lightgbm": {"reg_lambda": "lambda_l2", "reg_alpha": "lambda_l1", "colsample_bytree": "feature_fraction",
                 "subsample": "bagging_fraction", "subsample_freq": "bagging_freq", "min_data_in_leaf": "min_child_samples",
                 "num_iterations": "n_estimators", "num_boost_round": "n_estimators", "eta": "learning_rate"},
    "xgboost": {"lambda": "reg_lambda", "alpha": "reg_alpha", "eta": "learning_rate", "num_boost_round": "n_estimators",
                "min_split_loss": "gamma"},
    "catboost": {"n_estimators": "iterations", "num_boost_round": "iterations", "max_depth": "depth",
                 "reg_lambda": "l2_leaf_reg", "eta": "learning_rate"},
    "hist_gradient_boosting": {"n_estimators": "max_iter", "num_leaves": "max_leaf_nodes", "l2_reg": "l2_regularization"},
    "mlp": {"hidden_units": "width", "num_layers": "n_layers", "learning_rate": "lr"},
    "realmlp": {"learning_rate": "lr", "num_layers": "n_layers"},
    "tabm": {"learning_rate": "lr", "num_blocks": "n_blocks"},
    "ft_transformer": {"learning_rate": "lr", "num_blocks": "n_blocks"},
    "resnet_mlp": {"learning_rate": "lr", "num_blocks": "n_blocks"},
    "knn": {"k": "n_neighbors"},
}


def normalize_param_names(spec: ModelFamilySpec, given: dict) -> dict:
    names = {p.name for p in [*spec.params, *UNIVERSAL_PARAMS]}
    aliases = PARAM_ALIASES.get(spec.family, {})
    out = {}
    for k, v in given.items():
        canon = aliases.get(k)
        if k not in names and canon in names and canon not in given:
            out[canon] = v
        else:
            out[k] = v
    return out


def validate_params(spec: ModelFamilySpec, params: list[Param] | dict | None, task: str) -> dict:
    given = normalize_param_names(spec, params if isinstance(params, dict) else params_to_dict(params))
    specs = {p.name: p for p in [*spec.params, *UNIVERSAL_PARAMS]}
    out = {p.name: p.default for p in spec.params}
    for k, v in given.items():
        if k not in specs:
            raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown param {k!r} for {spec.family}",
                           hint=f"valid params: {[p.name for p in spec.params] + [p.name for p in UNIVERSAL_PARAMS]}")
        ps = specs[k]
        if v is None:
            out[k] = None
            continue
        if ps.type in ("int", "int_or_none"):
            try:
                fv = float(v)
            except (TypeError, ValueError) as e:
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"param {k} must be an integer") from e
            v = int(round(fv))
        elif ps.type == "float":
            try:
                v = float(v)
            except (TypeError, ValueError) as e:
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"param {k} must be a number") from e
        elif ps.type == "bool":
            v = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes")
        elif ps.type == "float_or_str":
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = str(v)
        if isinstance(v, int | float) and not isinstance(v, bool) and (
                (ps.low is not None and v < ps.low) or (ps.high is not None and v > ps.high)):
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"param {k}={v} out of range for {spec.family}",
                           hint=f"allowed range [{ps.low}, {ps.high}]")
        if ps.choices is not None and v not in ps.choices:
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"param {k}={v!r} not allowed", hint=f"choices: {ps.choices}")
        out[k] = v
    if task == "regression" and given.get("calibration", "none") != "none":
        raise AerisError(ErrorCode.TASK_MISMATCH, "calibration only applies to classifiers")
    return out


class ModelCard(BaseModel):
    family: str
    display_name: str
    tier: str
    default_params: list[Param]
    search_space: list[ParamSpace]
    est_fit_seconds: float
    needs_scaling: bool
    handles_missing: bool
    handles_categorical: str
    notes: str
    params: list[ParamSpec]


def available(spec: ModelFamilySpec) -> bool:
    if not spec.requires:
        return True
    import importlib.util

    return importlib.util.find_spec(spec.requires) is not None


def rank_families(task: str, n_rows: int, n_features: int, has_categoricals: bool, has_text: bool,
                  allow_dl: bool = True, allow_tabpfn: bool = False, include: list[str] | None = None,
                  exclude: list[str] | None = None) -> list[ModelFamilySpec]:
    """docs/05 §4 data-size heuristics."""
    _ensure_loaded()
    if task == "clustering":
        return []
    if n_rows < 1000:
        order = ["logistic_regression", "ridge", "svm_rbf", "knn", "random_forest", "catboost", "tabpfn", "realmlp",
                 "lightgbm", "extra_trees", "xgboost", "hist_gradient_boosting", "mlp", "lda", "naive_bayes"]
    elif n_rows <= 10_000:
        order = ["catboost", "lightgbm", "xgboost", "random_forest", "realmlp", "tabm", "tabpfn", "svm_rbf",
                 "logistic_regression", "ridge", "extra_trees", "hist_gradient_boosting", "mlp", "knn"]
    elif n_rows <= 100_000:
        order = ["lightgbm", "catboost", "xgboost", "tabm", "realmlp", "ft_transformer", "mlp",
                 "hist_gradient_boosting", "random_forest", "logistic_regression", "ridge", "extra_trees"]
    else:
        order = ["lightgbm", "xgboost", "catboost", "hist_gradient_boosting", "tabm", "mlp", "logistic_regression",
                 "ridge", "sgd"]
    if has_categoricals and "catboost" in order:
        order.remove("catboost")
        order.insert(0, "catboost")
    rest = [f for f in _REGISTRY if f not in order]
    out = []
    for f in [*order, *rest]:
        spec = _REGISTRY.get(f)
        if spec is None or task not in spec.tasks or f in ("ensemble",):
            continue
        if include and f not in include and f != "dummy":
            continue
        if exclude and f in exclude:
            continue
        if spec.tier == "dl" and not allow_dl:
            continue
        if f == "tabpfn" and not allow_tabpfn:
            continue
        if spec.max_rows_hint and n_rows > spec.max_rows_hint:
            continue
        if n_features > 1000 and f in ("knn", "gaussian_process", "svm_rbf"):
            continue
        if not available(spec):
            continue
        out.append(spec)
    return out


def model_card(spec: ModelFamilySpec, n_rows: int) -> ModelCard:
    est = round(spec.est_cost * max(0.05, n_rows / 5000), 2)
    return ModelCard(family=spec.family, display_name=spec.display_name, tier=spec.tier,
                     default_params=[Param(name=p.name, value=p.default) for p in spec.params
                                     if isinstance(p.default, int | float | str | bool) or p.default is None],
                     search_space=spec.space, est_fit_seconds=est, needs_scaling=spec.traits.needs_scaling,
                     handles_missing=spec.traits.handles_missing, handles_categorical=spec.handles_categorical,
                     notes=spec.notes, params=spec.params)
