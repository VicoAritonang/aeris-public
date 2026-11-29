"""Zero-shot task predictions with Jev: world-knowledge baseline, label audit and teacher prior (docs/20 §3.2).

Jev predicts the target from a record *without seeing any label*. The labels are used only afterwards, to score
that prediction (how much does general knowledge already explain?) and to list rows where Jev confidently
disagrees with the label (label-noise suspects). The probabilities can be added as a `jev_prior*` feature:
because they never depend on a row's label, the feature is leakage-free, and the model learns how far to trust it
(knowledge distillation as a feature rather than as a loss).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import polars as pl
from pydantic import BaseModel

from aeris.jev.client import Decision, JevClient, Question
from aeris.jev.features import _record
from aeris.jev.questions import snake

ANSWER_KEY = "target"


class Agreement(BaseModel):
    n_rows: int
    accuracy: float
    balanced_accuracy: float
    f1_macro: float
    roc_auc: float | None
    log_loss: float | None
    majority_accuracy: float
    refused: int
    verdict: Literal["strong", "useful", "weak", "chance"]


class Suspect(BaseModel):
    row: int
    label: str
    jev_label: str
    jev_confidence: float


def class_keys(classes: list[str]) -> dict[str, str]:
    """Wire option key per class label (unique snake_case)."""
    keys: dict[str, str] = {}
    used: set[str] = set()
    for c in classes:
        k = snake(c)
        base, i = k, 2
        while k in used:
            k, i = f"{base}_{i}", i + 1
        used.add(k)
        keys[c] = k
    return keys


def task_question(target: str, classes: list[str], goal: str | None, instructions: str | None,
                  descriptions: dict[str, str] | None = None) -> tuple[dict[str, Question], dict[str, str]]:
    keys = class_keys(classes)
    desc = descriptions or {}
    text = instructions or (f"Predict the value of '{target}' for this record."
                            + (f" Context: {goal}" if goal else ""))
    q = Question(type="choice", instructions=text,
                 criteria={keys[c]: desc.get(c) or f"{target} = {c}" for c in classes})
    return {ANSWER_KEY: q}, keys


def record_states(df: pl.DataFrame, feature_cols: list[str], context: str | None) -> list[dict]:
    out = []
    for row in df.select(feature_cols).to_dicts():
        st: dict[str, Any] = {"record": _record(row, feature_cols)}
        if context:
            st = {"context": context, **st}
        out.append(st)
    return out


def predict(client: JevClient, df: pl.DataFrame, feature_cols: list[str], target: str, classes: list[str],
            goal: str | None, instructions: str | None, context: str | None,
            descriptions: dict[str, str] | None = None,
            progress: Callable[[int, int], None] | None = None,
            cancelled: Callable[[], bool] | None = None) -> tuple[np.ndarray, list[Decision]]:
    """(n, k) probability matrix in `classes` order; rows Jev refused are NaN."""
    qs, keys = task_question(target, classes, goal, instructions, descriptions)
    decisions = client.decide_many(record_states(df, feature_cols, context), qs, progress=progress, cancelled=cancelled)
    P = np.full((df.height, len(classes)), np.nan)
    for i, d in enumerate(decisions):
        a = d.answers.get(ANSWER_KEY)
        if a is None or not a.probabilities:
            continue
        row = np.array([a.probabilities.get(keys[c], 0.0) for c in classes], dtype=float)
        s = row.sum()
        P[i] = row / s if s > 0 else np.full(len(classes), 1.0 / len(classes))
    return P, decisions


def agreement(P: np.ndarray, y: list[str], classes: list[str], pos_index: int) -> Agreement:
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, log_loss, roc_auc_score

    ok = ~np.isnan(P).any(axis=1)
    yv = np.array([classes.index(v) if v in classes else -1 for v in y])
    ok &= yv >= 0
    Pk, yk = P[ok], yv[ok]
    k = len(classes)
    if len(yk) == 0:
        return Agreement(n_rows=0, accuracy=0, balanced_accuracy=0, f1_macro=0, roc_auc=None, log_loss=None,
                         majority_accuracy=0, refused=int((~ok).sum()), verdict="chance")
    pred = Pk.argmax(axis=1)
    auc: float | None = None
    try:
        if k == 2 and len(set(yk)) == 2:
            auc = float(roc_auc_score(yk == pos_index, Pk[:, pos_index]))
        elif k > 2 and len(set(yk)) == k:
            auc = float(roc_auc_score(yk, Pk, multi_class="ovr", labels=list(range(k))))
    except ValueError:
        auc = None
    try:
        ll = float(log_loss(yk, np.clip(Pk, 1e-6, 1), labels=list(range(k))))
    except ValueError:
        ll = None
    bal = float(balanced_accuracy_score(yk, pred))
    chance = 1.0 / k
    if (auc is not None and auc >= 0.85) or bal >= 0.8:
        verdict: Literal["strong", "useful", "weak", "chance"] = "strong"
    elif (auc is not None and auc >= 0.7) or bal >= chance + 0.2:
        verdict = "useful"
    elif (auc is not None and auc >= 0.58) or bal >= chance + 0.07:
        verdict = "weak"
    else:
        verdict = "chance"
    return Agreement(n_rows=int(len(yk)), accuracy=round(float(accuracy_score(yk, pred)), 4),
                     balanced_accuracy=round(bal, 4),
                     f1_macro=round(float(f1_score(yk, pred, average="macro", labels=list(range(k)), zero_division=0)), 4),
                     roc_auc=None if auc is None else round(auc, 4), log_loss=None if ll is None else round(ll, 4),
                     majority_accuracy=round(float(np.bincount(yk, minlength=k).max() / len(yk)), 4),
                     refused=int((~ok).sum()), verdict=verdict)


def suspects(P: np.ndarray, y: list[str], rows: list[int], classes: list[str], min_conf: float = 0.9,
             limit: int = 20) -> list[Suspect]:
    out = []
    for i in range(len(y)):
        if np.isnan(P[i]).any() or y[i] not in classes:
            continue
        j = int(P[i].argmax())
        if classes[j] != y[i] and P[i, j] >= min_conf:
            out.append(Suspect(row=int(rows[i]), label=y[i], jev_label=classes[j], jev_confidence=round(float(P[i, j]), 4)))
    out.sort(key=lambda s: -s.jev_confidence)
    return out[:limit]


def prior_columns(P: np.ndarray, classes: list[str], pos_index: int) -> dict[str, np.ndarray]:
    """Binary: one `jev_prior` = P(positive class). Multiclass: `jev_prior__<class>` per class."""
    if len(classes) == 2:
        return {"jev_prior": P[:, pos_index]}
    keys = class_keys(classes)
    return {f"jev_prior__{keys[c]}": P[:, j] for j, c in enumerate(classes)}
