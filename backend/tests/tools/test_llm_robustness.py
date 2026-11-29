"""Regressions found in live LLM runs (Jev / OpenAI on Titanic, 2026-10-12): inputs real planners send."""

import numpy as np
from sklearn.base import is_classifier, is_regressor

from aeris.core.types import ErrorCode, Phase
from aeris.models.build import build_estimator
from aeris.models.registry import get_spec, normalize_param_names
from aeris.prep.steps import PrepStep


def _ok(ex, tool, inp):
    r = ex.execute(tool, inp)
    assert r.ok, (tool, r.error)
    return r.output


def test_wrapped_estimators_report_their_type():
    for fam in ("lightgbm", "xgboost", "catboost", "mlp"):
        assert is_classifier(build_estimator(fam, "binary", {}, 0, 2)[0])
        assert is_regressor(build_estimator(fam, "regression", {}, 0, None)[0])
    assert is_classifier(build_estimator("knn", "binary", {"class_weight": "balanced"}, 0, 2)[0])


def test_param_aliases():
    assert normalize_param_names(get_spec("lightgbm"), {"reg_lambda": 1.0, "colsample_bytree": 0.8}) == \
        {"lambda_l2": 1.0, "feature_fraction": 0.8}
    assert normalize_param_names(get_spec("catboost"), {"max_depth": 4}) == {"depth": 4}
    # canonical name given explicitly wins; unknown names are kept (and rejected by validation)
    assert normalize_param_names(get_spec("lightgbm"), {"reg_lambda": 1, "lambda_l2": 2}) == {"reg_lambda": 1, "lambda_l2": 2}


def test_single_method_kind_defaults():
    s = PrepStep.model_validate({"kind": "missing_indicator", "columns": {"mode": "all_numeric"}, "method": None})
    assert s.method == "indicator"
    s = PrepStep.model_validate({"kind": "missing_indicator", "columns": {"mode": "all_numeric"}, "method": "missing_indicator"})
    assert s.method == "indicator"


def test_null_strings_and_aliases_through_executor(executor):
    _ok(executor, "load_dataset", {"source": "builtin", "path_or_name": "breast_cancer"})
    _ok(executor, "set_task", {"target": "diagnosis", "task_type": "binary", "rationale": "t"})
    _ok(executor, "create_split", {})
    _ok(executor, "create_pipeline", {})
    out = _ok(executor, "train_candidate", {"model": {"family": "lightgbm", "params": [
        {"name": "reg_lambda", "value": 1.0}, {"name": "n_estimators", "value": 50}]},
        "parent_trial_id": "null", "rationale": "aliases"})
    assert out["status"] == "ok" and out["params_used"].get("lambda_l2") == 1.0
    assert executor.project.trial(out["trial_id"]).params_json == {"lambda_l2": 1.0, "n_estimators": 50}
    # explain on a binary roc_auc task used to crash (estimator type not detected)
    exp = _ok(executor, "explain_model", {"trial_id": out["trial_id"], "method": "permutation"})
    assert exp["global_importance"] and np.isfinite(exp["global_importance"][0]["importance"])
    executor.state.phase = Phase.EDA
    r = executor.execute("add_prep_step", {"step": {"kind": "missing_indicator", "columns": {"mode": "all_numeric"},
                                                    "method": None}, "rationale": "x"})
    assert r.ok or r.error.code != ErrorCode.SCHEMA_INVALID


def test_cleaning_resolves_column_findings(executor):
    _ok(executor, "load_dataset", {"source": "builtin", "path_or_name": "titanic"})
    _ok(executor, "set_task", {"target": "survived", "task_type": "binary", "rationale": "t"})
    _ok(executor, "check_leakage", {})
    leak = next(f for f in executor.state.findings if f.id == "leak_alive")
    assert leak.status == "open"
    _ok(executor, "clean_dataset", {"ops": [{"kind": "drop_columns", "columns": ["alive"]}], "reason": "leak"})
    assert leak.status == "addressed" and "alive" in leak.note
