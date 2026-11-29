"""Dataset/run signals -> taxonomy conditions (ADR-0010). Deterministic: no LLM, so retrieval is reproducible."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from aeris.core.state import RunState
    from aeris.data.profile import DatasetProfile


def profile_signals(p: DatasetProfile, target: str | None = None) -> set[str]:
    s: set[str] = set()
    feats = [c for c in p.columns if c.name != (target or (p.target.name if p.target else None))]
    if p.n_rows < 1000:
        s.add("small_data")
    if p.n_rows > 100_000:
        s.add("large_data")
    if len(feats) > 500 or len(feats) > p.n_rows / 10:
        s.add("wide_data")
    if any(c.missing_pct > 0 for c in feats):
        s.add("missing_values")
    if any(c.missing_pct > 30 for c in feats):
        s.add("heavy_missing")
    cats = [c for c in feats if c.inferred_type in ("categorical", "boolean")]
    if cats:
        s.add("categorical_features")
    if any(c.unique > 50 for c in cats):
        s.add("high_cardinality")
    if any(c.inferred_type == "text" for c in feats):
        s.add("text_features")
    if any(c.inferred_type == "datetime" for c in feats):
        s.add("datetime_features")
    if p.ordering.ordered:
        s.add("time_ordered")
    if p.duplicate_rows or p.conflicting_duplicates:
        s.add("duplicates")
    if any(c.numeric and c.numeric.outliers_iqr and c.numeric.outliers_iqr > 0.05 * p.n_rows for c in feats):
        s.add("outliers")
    if p.suspected_ids:
        s.add("suspected_ids")
    if p.suspected_leakage:
        s.add("leakage_suspect")
    t = p.target
    if t is not None:
        if t.kind == "categorical" and t.class_counts:
            n = sum(t.class_counts.values())
            minority = min(t.class_counts.values()) / max(1, n)
            if minority < 0.10:
                s.add("imbalanced")
            if minority < 0.01:
                s.add("severe_imbalance")
        if t.kind == "numeric" and t.numeric and t.numeric.skew is not None and abs(t.numeric.skew) > 1.0:
            s.add("skewed_target")
    return s


def state_signals(st: RunState) -> set[str]:
    s: set[str] = set()
    t = st.task
    if t is not None:
        s.add(t.task_type)
        if t.time_column:
            s.add("time_ordered")
        if t.group_column:
            s.add("grouped")
    if st.leakage_verdict and st.leakage_verdict not in ("clean", "none", "ok"):
        s.add("leakage_suspect")
    ok = [n for n in st.search_tree if n.status == "ok"]
    if any("overfit" in n.flags for n in ok[-8:]):
        s.add("overfitting")
    if any("unstable_folds" in n.flags for n in ok[-8:]):
        s.add("unstable_cv")
    return s


def gpu_signal() -> set[str]:
    try:
        from aeris.core.device import detect

        return {"gpu_available"} if detect().gpu else set()
    except Exception:
        return set()
