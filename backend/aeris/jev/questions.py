"""Question specs used by the Jev tools and how answers become numeric columns (docs/20 §3).

A `JevQuestionSpec` is the strict-mode-compatible form the planner writes; `to_question` turns it into the wire
format. `answer_columns` maps one answer to the output columns of that question, so every row gets the same
columns (refusals become nulls, never a default value).
"""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import AerisError, ErrorCode
from aeris.jev.client import Answer, Question

_NAME = re.compile(r"^[a-z][a-z0-9_]{0,47}$")


class JevOption(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str = Field(description="snake_case option key, e.g. 'billing'")
    description: str = Field(description="what this option means; the model reads it")


class JevQuestionSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(description="snake_case output column name, e.g. 'review_sentiment'")
    type: Literal["score", "choice", "noul"] = Field(
        description="score = ordinal rating (e.g. 1..10); choice = one of options (+ probabilities); "
                    "noul = probability that a yes/no statement is true")
    instructions: str = Field(description="the question, e.g. 'How positive is the review?'. Say what the ends "
                                          "of the scale mean.")
    options: list[JevOption] | None = Field(None, description="choice only: 2..20 options")
    scale_min: int | None = Field(None, description="score only: lowest rating (default 1)")
    scale_max: int | None = Field(None, description="score only: highest rating (default 10)")
    with_probabilities: bool | None = Field(None, description="choice only: also add one probability column per "
                                                              "option (default true when <= 8 options)")
    with_confidence: bool | None = Field(None, description="add a <name>_conf column (default false)")

    def validate_spec(self) -> None:
        if not _NAME.match(self.name):
            raise AerisError(ErrorCode.SCHEMA_INVALID, f"question name {self.name!r} must be snake_case "
                             "([a-z][a-z0-9_]*, <= 48 chars)")
        if self.type == "choice":
            keys = [o.key for o in self.options or []]
            if not 2 <= len(keys) <= 20:
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"choice question {self.name!r} needs 2..20 options")
            if len(set(keys)) != len(keys) or not all(_NAME.match(k) for k in keys):
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"option keys of {self.name!r} must be unique snake_case")
        elif self.options:
            raise AerisError(ErrorCode.SCHEMA_INVALID, f"options are only valid for choice questions ({self.name})")
        if self.type == "score":
            lo, hi = self.bounds()
            if not 2 <= hi - lo + 1 <= 21:
                raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"score scale of {self.name!r} must have 2..21 levels",
                                 hint="e.g. scale_min=1, scale_max=10")

    def bounds(self) -> tuple[int, int]:
        return (1 if self.scale_min is None else self.scale_min), (10 if self.scale_max is None else self.scale_max)

    def probs_enabled(self) -> bool:
        if self.type != "choice":
            return False
        return self.with_probabilities if self.with_probabilities is not None else len(self.options or []) <= 8

    def output_columns(self) -> list[str]:
        cols = [self.name]
        if self.probs_enabled():
            cols += [f"{self.name}__{o.key}" for o in self.options or []]
        if self.with_confidence:
            cols.append(f"{self.name}_conf")
        return cols


def to_question(spec: JevQuestionSpec) -> Question:
    if spec.type == "choice":
        return Question(type="choice", instructions=spec.instructions,
                        criteria={o.key: o.description for o in spec.options or []})
    if spec.type == "score":
        lo, hi = spec.bounds()
        return Question(type="score", instructions=spec.instructions, criteria=[str(i) for i in range(lo, hi + 1)])
    return Question(type="noul", instructions=spec.instructions)


def answer_columns(spec: JevQuestionSpec, ans: Answer | None) -> dict[str, float | str | None]:
    """Columns for one answer. score -> rating on the user's scale (interpolated, e.g. 7.4 on 1..10)."""
    out: dict[str, float | str | None] = dict.fromkeys(spec.output_columns())
    if ans is None or not ans.answered:
        return out
    if spec.type == "score":
        lo, _ = spec.bounds()
        out[spec.name] = round(lo + float(ans.value), 4)  # type: ignore[arg-type]
    elif spec.type == "noul":
        out[spec.name] = round(float(ans.value), 4)  # type: ignore[arg-type]
    else:
        out[spec.name] = str(ans.value)
        if spec.probs_enabled():
            for o in spec.options or []:
                out[f"{spec.name}__{o.key}"] = round(float(ans.probabilities.get(o.key, 0.0)), 4)
    if spec.with_confidence:
        out[f"{spec.name}_conf"] = None if ans.confidence is None else round(float(ans.confidence), 4)
    return out


def snake(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")
    if not s or not s[0].isalpha():
        s = "c_" + s
    return s[:48]
