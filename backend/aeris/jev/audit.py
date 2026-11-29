"""Semantic column audit with Jev (docs/20 §3.3): System-1 judgement on what a column *means*.

Statistics see that `alive` predicts `survived` perfectly; they cannot see that `refund_issued` is only known after
churn, that `email` is personal data, or that `review_text` carries sentiment worth extracting. Jev reads the column
name, type and a few values and answers four calibrated yes/no questions per column.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel

from aeris.jev.client import JevClient, Question

QUESTIONS = {
    "post_outcome": Question(type="noul", instructions=(
        "Is this column's value only known AFTER the target outcome happens, or computed from the target "
        "(so using it to predict the target would be data leakage)?")),
    "pii": Question(type="noul", instructions=(
        "Does this column contain personally identifying information (person names, emails, phone numbers, street "
        "addresses, national/tax IDs, exact birth dates, account numbers)?")),
    "identifier": Question(type="noul", instructions=(
        "Is this column an arbitrary identifier or key (row id, ticket number, uuid, code) with no predictive "
        "meaning of its own?")),
    "semantic_text": Question(type="noul", instructions=(
        "Does this column contain natural-language text whose meaning (sentiment, topic, intent, severity) could be "
        "turned into useful numeric features?")),
}


class ColumnVerdict(BaseModel):
    column: str
    post_outcome: float | None
    pii: float | None
    identifier: float | None
    semantic_text: float | None


def column_state(name: str, inferred_type: str, dtype: str, samples: list[Any], unique_pct: float,
                 missing_pct: float, target: str | None, goal: str | None) -> dict:
    st: dict[str, Any] = {"column": name, "inferred_type": inferred_type, "dtype": dtype,
                          "unique_pct": round(unique_pct, 2), "missing_pct": round(missing_pct, 2)}
    if samples:
        st["sample_values"] = [str(s)[:200] for s in samples[:5]]
    if target:
        st["prediction_target"] = target
    if goal:
        st["project_goal"] = goal[:500]
    return st


def audit_columns(client: JevClient, states: list[dict]) -> list[ColumnVerdict]:
    decisions = client.decide_many(states, QUESTIONS)
    out = []
    for st, d in zip(states, decisions, strict=True):
        vals = {}
        for k in QUESTIONS:
            a = d.answers.get(k)
            vals[k] = None if a is None else round(float(a.value), 4)  # type: ignore[arg-type]
        out.append(ColumnVerdict(column=st["column"], **vals))
    return out
