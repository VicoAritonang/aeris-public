"""Best-first tree search helpers: UCT node selection and stopping (docs/06 §4)."""

from __future__ import annotations

import math

import numpy as np

from aeris.core.state import RunState, SearchNode
from aeris.core.types import metric_direction

LAMBDA = 0.5
C_EXPLORE = 0.7


def uct_scores(st: RunState) -> list[tuple[SearchNode, float]]:
    task = st.task
    nodes = [n for n in st.ok_nodes() if n.family not in ("dummy",) and not n.family.startswith("cluster:")]
    if not nodes or task is None:
        return []
    d = metric_direction(task.primary_metric)
    means = np.array([d * (n.cv_mean or 0) for n in nodes])
    stds = np.array([n.cv_std or 0 for n in nodes])
    zm = (means - means.mean()) / (means.std() + 1e-9)
    zs = (stds - stds.mean()) / (stds.std() + 1e-9)
    N = max(1, len(st.search_tree))
    out = []
    for i, n in enumerate(nodes):
        s = zm[i] - LAMBDA * zs[i] + C_EXPLORE * math.sqrt(math.log(N + 1) / (1 + n.children))
        out.append((n, float(s)))
    return sorted(out, key=lambda x: -x[1])


def select_node(st: RunState) -> SearchNode | None:
    sc = uct_scores(st)
    return sc[0][0] if sc else None


def families_in_top(st: RunState, k: int = 5) -> set[str]:
    task = st.task
    if task is None:
        return set()
    d = metric_direction(task.primary_metric)
    nodes = sorted([n for n in st.ok_nodes() if n.family != "dummy"], key=lambda n: -d * (n.cv_mean or 0))[:k]
    return {n.family for n in nodes}


def update_patience(st: RunState, prev_best: float | None) -> bool:
    """Call after each SEARCH round. Returns True if the run should stop searching."""
    task = st.task
    best = st.node(st.best_trial_id) if st.best_trial_id else None
    cur = best.cv_mean if best else None
    if task is None or cur is None:
        return False
    d = metric_direction(task.primary_metric)
    bounded = abs(cur) <= 1.0
    delta_req = st.budgets.min_delta if bounded else abs(prev_best or cur) * 0.005
    if prev_best is None or d * (cur - prev_best) > delta_req:
        st.used.rounds_without_improvement = 0
    else:
        st.used.rounds_without_improvement += 1
    if st.target_score is not None and d * (cur - st.target_score) >= 0:
        return True
    return st.used.rounds_without_improvement >= st.budgets.patience
