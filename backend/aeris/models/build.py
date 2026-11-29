"""Build an estimator for a family + params, applying universal wrapper params (docs/05 §1 note)."""

from __future__ import annotations

from typing import Any

from aeris.models.registry import get_spec, validate_params
from aeris.models.wrappers import BalancedWeights, GBDTEarlyStopping


def build_estimator(family: str, task: str, params: dict | Any, seed: int, n_classes: int | None,
                    n_rows: int | None = None, class_weight_balanced: bool = False,
                    n_features: int | None = None) -> tuple[Any, dict]:
    spec = get_spec(family)
    if task not in spec.tasks:
        from aeris.core.types import AerisError, ErrorCode

        raise AerisError(ErrorCode.TASK_MISMATCH, f"{family} does not support task {task}",
                       hint=f"supported tasks: {sorted(spec.tasks)}")
    prm = validate_params(spec, params, task)
    from aeris.models.registry import normalize_param_names

    given = normalize_param_names(spec, params if isinstance(params, dict) else {p.name: p.value for p in (params or [])})
    # small-data defaults (e.g. LightGBM min_child_samples) unless explicitly given
    small = spec.extra.get("small_data_defaults", {})
    if n_rows is not None and n_rows < 1000:
        for k, v in small.items():
            if k not in given:
                prm[k] = v
    est = spec.builder(task, prm, seed, n_classes)
    from aeris.core import device

    est = device.apply(est, family, device.plan(family, n_rows, n_features))  # ADR-0011: GPU only when it pays off
    clf = task in ("binary", "multiclass")
    balanced = clf and (prm.get("class_weight") == "balanced" or class_weight_balanced)
    if balanced:
        if isinstance(est, GBDTEarlyStopping):
            est.set_params(balanced=True)
        elif "class_weight" in est.get_params():
            est.set_params(class_weight="balanced")
        elif hasattr(est, "balanced"):
            est.set_params(balanced=True)
        else:
            est = BalancedWeights(est)
    cal = prm.get("calibration", "none") if clf else "none"
    if cal and cal != "none":
        from sklearn.calibration import CalibratedClassifierCV

        est = CalibratedClassifierCV(est, method=cal, cv=3)
    tt = prm.get("target_transform", "none") if task == "regression" else "none"
    if tt and tt != "none":
        import numpy as np
        from sklearn.compose import TransformedTargetRegressor
        from sklearn.preprocessing import PowerTransformer

        if tt == "log1p":
            est = TransformedTargetRegressor(est, func=np.log1p, inverse_func=np.expm1, check_inverse=False)
        else:
            est = TransformedTargetRegressor(est, transformer=PowerTransformer())
    clean = {k: v for k, v in prm.items() if k not in ("calibration", "class_weight", "target_transform")}
    for k in ("calibration", "class_weight", "target_transform"):
        if given.get(k) not in (None, "none"):
            clean[k] = given[k]
    return est, clean
