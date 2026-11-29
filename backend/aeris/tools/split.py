"""create_split (docs/07 §5) with ordering/holdout guardrails."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import AerisError, ErrorCode, Phase
from aeris.data.split import CVStrategy, HoldoutStrategy, SplitSpec, default_split_spec, make_split
from aeris.tools.base import Tool, ToolContext


class CreateSplitInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: str | None = None
    holdout_strategy: HoldoutStrategy | None = Field(None, description="None = recommended default for the task")
    holdout_fraction: float | None = None
    cv_strategy: CVStrategy | None = None
    cv_folds: int | None = None
    cv_repeats: int | None = None
    shuffle: bool | None = None
    seed: int | None = None


class CreateSplitOutput(BaseModel):
    split_id: str
    spec: dict
    n_train: int
    n_holdout: int
    fold_sizes: list[int]
    class_balance: dict[str, dict[str, float]] | None
    warnings: list[str]


class CreateSplit(Tool):
    name = "create_split"
    group = "split"
    description = ("Create the sealed holdout + CV folds on the current dataset version. Omitted fields use the "
                   "recommended defaults (stratified, shuffled, repeated CV for small data, group/time aware). "
                   "Unshuffled splits on ordered data are rejected.")
    Input = CreateSplitInput
    Output = CreateSplitOutput
    allowed_phases = {Phase.PREPARE}
    side_effects = "state"

    def validate(self, inp: CreateSplitInput, ctx: ToolContext) -> None:
        ctx.require_dataset(inp.dataset_version_id)
        ctx.require_task()
        if ctx.state.holdout_opened:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "holdout already evaluated; cannot re-split in this run")

    def run(self, inp: CreateSplitInput, ctx: ToolContext) -> CreateSplitOutput:
        ds = ctx.require_dataset(inp.dataset_version_id)
        task = ctx.require_task()
        pdf = ctx.project.pandas(ds)
        if task.target:
            before = len(pdf)
            pdf = pdf[pdf[task.target].notna()]
            if len(pdf) != before:
                raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"{before - len(pdf)} rows have a missing target",
                               hint="clean_dataset with drop_rows_missing_target first")
        prof, _ = ctx.project.profile(ds, task.target)
        ordered = prof.ordering.ordered
        spec = default_split_spec(len(pdf), task.task_type, inp.seed or ctx.seed, ordered, task.group_column,
                                  task.time_column, task.target)
        upd = {k: v for k, v in inp.model_dump().items() if v is not None and k != "dataset_version_id"}
        spec = SplitSpec.model_validate({**spec.model_dump(), **upd})
        res = make_split(pdf.reset_index(drop=True), spec, ordered)
        warnings = list(res.warnings)
        if ordered and spec.cv_strategy != "time_series":
            warnings.append("data is ordered: folds and holdout are shuffled (guardrail)")
        balance = None
        if task.task_type in ("binary", "multiclass"):
            y = pdf[task.target].astype(str).reset_index(drop=True)
            tr = y.iloc[res.train_idx].value_counts(normalize=True).round(4).to_dict()
            ho = y.iloc[res.holdout_idx].value_counts(normalize=True).round(4).to_dict() if res.holdout_idx else {}
            balance = {"train": tr, "holdout": ho}
        row = ctx.project.save_split(ds, spec.model_dump(mode="json"), res.train_idx, res.holdout_idx,
                                     [list(f) for f in res.folds], warnings)
        ctx.state.split_id = row.id
        ctx.state.search_tree = [n for n in ctx.state.search_tree if False]  # new split invalidates old comparisons
        ctx.state.best_trial_id = None
        return CreateSplitOutput(split_id=row.id, spec=spec.model_dump(mode="json"), n_train=len(res.train_idx),
                                 n_holdout=len(res.holdout_idx), fold_sizes=[len(b) for _, b in res.folds],
                                 class_balance=balance, warnings=warnings)

    def summarize(self, out: CreateSplitOutput) -> str:
        s = out.spec
        return (f"{out.split_id}: holdout={s['holdout_strategy']} {out.n_holdout} rows; cv={s['cv_strategy']} "
                f"x{len(out.fold_sizes)} folds; shuffle={s['shuffle']}")


TOOLS = [CreateSplit()]
