"""Shared types used by engine, tools, agent and API (docs/07 §0)."""

from __future__ import annotations

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict

TaskType = Literal["binary", "multiclass", "regression", "clustering"]

Metric = Literal[
    "accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "f1", "roc_auc", "roc_auc_ovr", "log_loss",
    "pr_auc", "mcc",
    "rmse", "mae", "r2", "mape", "rmsle",
    "silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi",
]

CLASSIFICATION_METRICS = {"accuracy", "balanced_accuracy", "f1_macro", "f1_weighted", "f1", "roc_auc",
                          "roc_auc_ovr", "log_loss", "pr_auc", "mcc"}
BINARY_ONLY_METRICS = {"f1", "roc_auc", "pr_auc"}
REGRESSION_METRICS = {"rmse", "mae", "r2", "mape", "rmsle"}
CLUSTERING_METRICS = {"silhouette", "davies_bouldin", "calinski_harabasz", "ari", "nmi"}
LOWER_IS_BETTER = {"log_loss", "rmse", "mae", "mape", "rmsle", "davies_bouldin"}


def metric_direction(metric: str) -> int:
    """+1 if greater is better, -1 otherwise."""
    return -1 if metric in LOWER_IS_BETTER else 1


def metric_compatible(metric: str, task: str) -> bool:
    if task == "binary":
        return metric in CLASSIFICATION_METRICS and metric != "roc_auc_ovr"
    if task == "multiclass":
        return metric in CLASSIFICATION_METRICS and metric not in BINARY_ONLY_METRICS
    if task == "regression":
        return metric in REGRESSION_METRICS
    if task == "clustering":
        return metric in CLUSTERING_METRICS
    return False


ModelFamily = Literal[
    "dummy", "logistic_regression", "linear_regression", "ridge", "lasso", "elastic_net", "sgd", "linear_svm",
    "naive_bayes", "lda", "qda",
    "svm_rbf", "knn", "gaussian_process",
    "decision_tree", "random_forest", "extra_trees", "hist_gradient_boosting", "lightgbm", "xgboost", "catboost",
    "mlp", "resnet_mlp", "realmlp", "tabm", "ft_transformer",
    "tabpfn",
    "ensemble",
]


class Phase(StrEnum):
    UNDERSTAND = "UNDERSTAND"
    EDA = "EDA"
    PREPARE = "PREPARE"
    BASELINE = "BASELINE"
    SEARCH = "SEARCH"
    REFINE = "REFINE"
    FINALIZE = "FINALIZE"
    REPORT = "REPORT"
    DONE = "DONE"
    FAILED = "FAILED"
    CANCELLED = "CANCELLED"


PHASE_ORDER = [Phase.UNDERSTAND, Phase.EDA, Phase.PREPARE, Phase.BASELINE, Phase.SEARCH, Phase.REFINE,
               Phase.FINALIZE, Phase.REPORT, Phase.DONE]
ALL_WORK_PHASES = set(PHASE_ORDER[:-1])


class ErrorCode(StrEnum):
    SCHEMA_INVALID = "SCHEMA_INVALID"
    UNKNOWN_COLUMN = "UNKNOWN_COLUMN"
    UNKNOWN_ID = "UNKNOWN_ID"
    PHASE_NOT_ALLOWED = "PHASE_NOT_ALLOWED"
    TASK_MISMATCH = "TASK_MISMATCH"
    GUARDRAIL_VIOLATION = "GUARDRAIL_VIOLATION"
    PARAM_OUT_OF_RANGE = "PARAM_OUT_OF_RANGE"
    INCOMPATIBLE_STEP = "INCOMPATIBLE_STEP"
    TRAINING_FAILED = "TRAINING_FAILED"
    TIMEOUT = "TIMEOUT"
    OUT_OF_MEMORY = "OUT_OF_MEMORY"
    BUDGET_EXHAUSTED = "BUDGET_EXHAUSTED"
    TOOL_DISABLED = "TOOL_DISABLED"
    CANCELLED = "CANCELLED"
    INTERNAL = "INTERNAL"


RETRYABLE = {
    ErrorCode.SCHEMA_INVALID, ErrorCode.UNKNOWN_COLUMN, ErrorCode.UNKNOWN_ID, ErrorCode.PHASE_NOT_ALLOWED,
    ErrorCode.TASK_MISMATCH, ErrorCode.GUARDRAIL_VIOLATION, ErrorCode.PARAM_OUT_OF_RANGE,
    ErrorCode.INCOMPATIBLE_STEP, ErrorCode.TRAINING_FAILED, ErrorCode.TIMEOUT, ErrorCode.OUT_OF_MEMORY,
}


class ToolErrorModel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: ErrorCode
    message: str
    hint: str | None = None
    retryable: bool = True


class AerisError(Exception):
    """Raised by engine/tools; converted to ToolErrorModel at the tool boundary."""

    def __init__(self, code: ErrorCode, message: str, hint: str | None = None, retryable: bool | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.hint = hint
        self.retryable = (code in RETRYABLE) if retryable is None else retryable

    def to_model(self) -> ToolErrorModel:
        return ToolErrorModel(code=self.code, message=self.message, hint=self.hint, retryable=self.retryable)


class Param(BaseModel):
    """Strict-compatible scalar param (docs/07)."""

    model_config = ConfigDict(extra="forbid")
    name: str
    value: float | int | str | bool | None


def params_to_dict(params: list[Param] | None) -> dict:
    return {p.name: p.value for p in (params or [])}


def dict_to_params(d: dict) -> list[Param]:
    out = []
    for k, v in d.items():
        if isinstance(v, float | int | str | bool) or v is None:
            out.append(Param(name=k, value=v))
        else:
            out.append(Param(name=k, value=str(v)))
    return out


class FoldStats(BaseModel):
    mean: float
    std: float
    per_fold: list[float]


def closest_matches(name: str, options: list[str], n: int = 3) -> list[str]:
    import difflib

    return difflib.get_close_matches(name, options, n=n, cutoff=0.4)
