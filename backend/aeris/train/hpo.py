"""Optuna HPO around a family (docs/05 §2, docs/07 tune_candidate)."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
import optuna

from aeris.core.types import metric_direction
from aeris.models.registry import ParamSpace, get_spec
from aeris.prep.steps import PrepStep
from aeris.train.cv_runner import CVResult, TaskData, run_cv

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass
class HPOTrial:
    number: int
    params: dict
    result: CVResult
    state: str


@dataclass
class HPOResult:
    trials: list[HPOTrial]
    best_index: int | None
    importance: dict[str, float]
    history: list[tuple[int, float | None]]
    n_pruned: int


def _suggest(trial: optuna.Trial, sp: ParamSpace) -> Any:
    if sp.type == "int":
        return trial.suggest_int(sp.name, int(sp.low or 0), int(sp.high or 0), log=bool(sp.log and sp.low and sp.low > 0))
    if sp.type == "float":
        return trial.suggest_float(sp.name, float(sp.low or 0.0), float(sp.high or 0.0), log=bool(sp.log and sp.low and sp.low > 0))
    choices = list(sp.choices or [])
    # optuna requires hashable primitive choices; map via index for safety
    idx = trial.suggest_categorical(sp.name, [str(c) for c in choices])
    return choices[[str(c) for c in choices].index(idx)]


def tune(steps: list[PrepStep], family: str, data: TaskData, space: list[ParamSpace] | None, n_trials: int,
         timeout_s: float, pruner: str = "median", warm_start_params: dict | None = None,
         storage_path: str | None = None, progress: Callable[[float, str], None] | None = None,
         cancel: Callable[[], bool] | None = None, trial_timeout_s: float | None = None,
         on_trial: Callable[[HPOTrial], None] | None = None) -> HPOResult:
    spec = get_spec(family)
    space = space or spec.space
    direction = "maximize" if metric_direction(data.primary_metric) > 0 else "minimize"
    if pruner == "hyperband":
        pr: optuna.pruners.BasePruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=len(data.folds))
    elif pruner == "median":
        pr = optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1)
    else:
        pr = optuna.pruners.NopPruner()
    storage = f"sqlite:///{storage_path}" if storage_path else None
    study = optuna.create_study(direction=direction, sampler=optuna.samplers.TPESampler(seed=data.seed),  # type: ignore[arg-type]
                                pruner=pr, storage=storage, study_name=f"{family}_{int(time.time())}",
                                load_if_exists=False)
    if warm_start_params:
        ws = {k: (str(v) if any(s.name == k and s.type == "categorical" for s in space) else v)
              for k, v in warm_start_params.items() if any(s.name == k for s in space)}
        if ws:
            study.enqueue_trial(ws)
    out: list[HPOTrial] = []
    t0 = time.time()

    def objective(trial: optuna.Trial) -> float:
        if cancel and cancel():
            study.stop()
            raise optuna.TrialPruned()
        params = {sp.name: _suggest(trial, sp) for sp in space}
        running: list[float] = []

        def cb(fi: int, val: float) -> bool:
            running.append(val)
            trial.report(float(np.nanmean(running)), fi)
            return trial.should_prune()

        res = run_cv(steps, family, params, data, timeout_s=trial_timeout_s, fold_callback=cb, cancel=cancel)
        state = res.status
        ht = HPOTrial(number=trial.number, params=params, result=res, state=state)
        out.append(ht)
        if on_trial:
            on_trial(ht)
        if progress:
            progress(min(1.0, max(len(out) / n_trials, (time.time() - t0) / timeout_s)),
                     f"trial {len(out)}/{n_trials} {state}")
        if state == "pruned":
            raise optuna.TrialPruned()
        cv = res.cv_scores.get(data.primary_metric, {})
        if state != "ok" or cv.get("mean") is None:
            raise optuna.TrialPruned()  # treat failures as pruned so the study continues
        return float(cv["mean"])

    study.optimize(objective, n_trials=n_trials, timeout=timeout_s, catch=(Exception,))
    ok = [i for i, t in enumerate(out) if t.state == "ok" and t.result.cv_scores.get(data.primary_metric, {}).get("mean") is not None]
    best_index = None
    if ok:
        d = metric_direction(data.primary_metric)
        best_index = max(ok, key=lambda i: d * out[i].result.cv_scores[data.primary_metric]["mean"])
    importance: dict[str, float] = {}
    try:
        if len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]) >= 4:
            importance = {k: float(v) for k, v in optuna.importance.get_param_importances(study).items()}
    except Exception:
        importance = {}
    history = []
    best_so_far: float | None = None
    dsign = metric_direction(data.primary_metric)
    for t in out:
        v = t.result.cv_scores.get(data.primary_metric, {}).get("mean") if t.state == "ok" else None
        if v is not None and (best_so_far is None or dsign * v > dsign * best_so_far):
            best_so_far = v
        history.append((t.number, best_so_far))
    return HPOResult(trials=out, best_index=best_index, importance=importance, history=history,
                     n_pruned=sum(1 for t in out if t.state == "pruned"))
