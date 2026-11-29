"""Semantic features: turn text / categories / whole records into numbers with Jev (docs/20 §3.1).

The transform is row-wise, deterministic (cached) and never sees the target, so it is a non-learned cleaning-level
operation (docs/04 §4): it is safe before the split and identical at inference time. The `FeatureRecipe` is stored
in the dataset version's ops so the same columns can be computed for new data (`apply_recipe`).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date, datetime
from typing import Any, Literal

import polars as pl
from pydantic import BaseModel, ConfigDict, Field

from aeris.jev.client import JevClient
from aeris.jev.questions import JevQuestionSpec, answer_columns, to_question

MAX_VALUE_CHARS = 4000


class FeatureRecipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    columns: list[str]
    mode: Literal["per_value", "per_row"]
    context: str | None = None
    questions: list[JevQuestionSpec]
    models: list[str] = Field(default_factory=list)


class ColumnStat(BaseModel):
    column: str
    kind: Literal["numeric", "category"]
    non_null: int
    mean: float | None = None
    std: float | None = None
    min: float | None = None
    max: float | None = None
    top: list[tuple[str, int]] | None = None


class FeatureReport(BaseModel):
    n_rows: int
    n_states: int
    n_skipped_missing: int
    refused: dict[str, int]
    new_columns: list[str]
    stats: list[ColumnStat]
    warnings: list[str]


def _py(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, float):
        return None if math.isnan(v) else v
    if isinstance(v, datetime | date):
        return v.isoformat()
    if isinstance(v, str):
        return v[:MAX_VALUE_CHARS]
    if isinstance(v, int | bool):
        return v
    return str(v)[:MAX_VALUE_CHARS]


def _record(row: dict, cols: list[str]) -> dict:
    return {c: _py(row.get(c)) for c in cols}


def build_states(df: pl.DataFrame, recipe: FeatureRecipe) -> list[Any | None]:
    """One state per row (None = nothing to ask, e.g. a missing text value)."""
    states: list[Any | None] = []
    rows = df.select(recipe.columns).to_dicts()
    for row in rows:
        if recipe.mode == "per_value":
            c = recipe.columns[0]
            v = _py(row.get(c))
            if v is None or (isinstance(v, str) and not v.strip()):
                states.append(None)
                continue
            st: dict[str, Any] = {c: v}
        else:
            st = {"record": _record(row, recipe.columns)}
        if recipe.context:
            st = {"context": recipe.context, **st}
        states.append(st)
    return states


def estimate_cost(df: pl.DataFrame, recipe: FeatureRecipe) -> tuple[int, float]:
    states = build_states(df, recipe)
    seen: dict[str, Any] = {}
    for s in states:
        if s is not None:
            seen.setdefault(repr(s), s)
    qs = {q.name: to_question(q) for q in recipe.questions}
    return len(seen), sum(JevClient.estimate_cost(s, qs) for s in seen.values())


def apply_recipe(df: pl.DataFrame, recipe: FeatureRecipe, client: JevClient,
                 progress: Callable[[int, int], None] | None = None,
                 cancelled: Callable[[], bool] | None = None) -> tuple[pl.DataFrame, FeatureReport]:
    states = build_states(df, recipe)
    qs = {q.name: to_question(q) for q in recipe.questions}
    idx = [i for i, s in enumerate(states) if s is not None]
    decisions = client.decide_many([states[i] for i in idx], qs, progress=progress, cancelled=cancelled)
    cols: dict[str, list[Any]] = {c: [None] * df.height for q in recipe.questions for c in q.output_columns()}
    refused = {q.name: 0 for q in recipe.questions}
    for i, d in zip(idx, decisions, strict=True):
        for q in recipe.questions:
            a = d.answers.get(q.name)
            if a is None:
                refused[q.name] += 1
            for c, v in answer_columns(q, a).items():
                cols[c][i] = v
    series = []
    stats: list[ColumnStat] = []
    warnings: list[str] = []
    for q in recipe.questions:
        for c in q.output_columns():
            is_cat = q.type == "choice" and c == q.name
            s = pl.Series(c, cols[c], dtype=pl.String if is_cat else pl.Float64)
            series.append(s)
            nn = s.len() - s.null_count()
            if is_cat:
                vc = s.drop_nulls().value_counts(sort=True).head(8)
                stats.append(ColumnStat(column=c, kind="category", non_null=nn,
                                        top=[(str(r[0]), int(r[1])) for r in vc.iter_rows()]))
                if vc.height == 1 and nn > 20:
                    warnings.append(f"{c}: every answer is {vc.item(0, 0)!r} (no information)")
            else:
                f = s.drop_nulls()
                stats.append(ColumnStat(column=c, kind="numeric", non_null=nn,
                                        mean=_r(f.mean()), std=_r(f.std()), min=_r(f.min()), max=_r(f.max())))
                if c == q.name and nn > 20 and float(f.std() or 0.0) < 1e-6:  # type: ignore[arg-type]
                    warnings.append(f"{c}: constant output (no information)")
    for q, n in refused.items():
        if idx and n / len(idx) > 0.05:
            warnings.append(f"{q}: {n}/{len(idx)} answers refused or missing (null)")
    out = df.with_columns(series)
    report = FeatureReport(n_rows=df.height, n_states=len({repr(states[i]) for i in idx}),
                           n_skipped_missing=df.height - len(idx), refused=refused,
                           new_columns=[s.name for s in series], stats=stats, warnings=warnings)
    return out, report


def _r(v: Any) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else round(f, 4)
