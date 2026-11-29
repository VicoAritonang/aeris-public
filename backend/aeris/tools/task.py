"""set_task (docs/07 §3)."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from aeris.core.state import TaskSpec
from aeris.core.types import AerisError, ErrorCode, Metric, Phase, TaskType, metric_compatible
from aeris.eval.metrics import default_metrics
from aeris.tools.base import Tool, ToolContext


class SetTaskInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str | None
    task_type: TaskType
    primary_metric: Metric | None = None
    secondary_metrics: list[Metric] | None = None
    positive_class: str | None = None
    n_clusters: int | None = None
    time_column: str | None = None
    group_column: str | None = None
    feature_columns: list[str] | None = None
    evaluation_only_label: str | None = None
    rationale: str


class SetTaskOutput(BaseModel):
    task: TaskSpec
    n_classes: int | None
    class_counts: dict[str, int] | None
    warnings: list[str]


class SetTask(Tool):
    name = "set_task"
    group = "task"
    description = ("Define the ML problem: target column, task type (binary/multiclass/regression/clustering), primary "
                   "metric, optional time/group columns, feature columns and (clustering) an evaluation-only label. "
                   "Required before PREPARE; changing it later resets downstream state.")
    Input = SetTaskInput
    Output = SetTaskOutput
    allowed_phases = {Phase.UNDERSTAND, Phase.EDA, Phase.PREPARE}
    side_effects = "state"

    def validate(self, inp: SetTaskInput, ctx: ToolContext) -> None:
        ds = ctx.require_dataset()
        cols = [c for c in [inp.target, inp.time_column, inp.group_column, inp.evaluation_only_label] if c]
        ctx.check_columns(ds, cols + (inp.feature_columns or []))
        if inp.task_type != "clustering" and not inp.target:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "supervised tasks need a target")
        if inp.task_type == "clustering" and inp.target:
            raise AerisError(ErrorCode.TASK_MISMATCH, "clustering has no target",
                           hint="use evaluation_only_label for a known label used only for reporting")
        if inp.primary_metric and not metric_compatible(inp.primary_metric, inp.task_type):
            raise AerisError(ErrorCode.TASK_MISMATCH, f"metric {inp.primary_metric} incompatible with {inp.task_type}")
        if inp.feature_columns:
            bad = {inp.target, inp.evaluation_only_label} & set(inp.feature_columns)
            if bad - {None}:
                raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"feature_columns contains target/label {bad}")
        if inp.target:
            s = ctx.project.frame(ds).get_column(inp.target)
            nun = s.drop_nulls().n_unique()
            if inp.task_type == "binary" and nun != 2:
                raise AerisError(ErrorCode.TASK_MISMATCH, f"target has {nun} classes, not 2",
                               hint="use multiclass" if nun > 2 else "target is constant")
            if inp.task_type == "multiclass" and nun < 3:
                raise AerisError(ErrorCode.TASK_MISMATCH, f"target has {nun} classes", hint="use binary")
            if inp.task_type == "regression" and not s.dtype.is_numeric():
                raise AerisError(ErrorCode.TASK_MISMATCH, "regression target must be numeric",
                               hint="cast_types via clean_dataset or use classification")
            if inp.task_type in ("binary", "multiclass") and s.dtype.is_float() and nun > 50:
                raise AerisError(ErrorCode.TASK_MISMATCH, f"float target with {nun} unique values looks continuous",
                               hint="use regression")

    def run(self, inp: SetTaskInput, ctx: ToolContext) -> SetTaskOutput:
        ds = ctx.require_dataset()
        warnings: list[str] = []
        prof, _ = ctx.project.profile(ds, inp.target)
        classes, counts = None, None
        if inp.task_type in ("binary", "multiclass"):
            s = ctx.project.frame(ds).get_column(inp.target).drop_nulls().cast(str)  # type: ignore[arg-type]
            vc = s.value_counts(sort=True)
            counts = {str(k): int(v) for k, v in zip(vc.get_column(vc.columns[0]).to_list(),
                                                     vc.get_column(vc.columns[1]).to_list(), strict=False)}
            classes = sorted(counts)
            if min(counts.values()) < 5:
                warnings.append(f"smallest class has {min(counts.values())} rows")
            if inp.positive_class and inp.positive_class not in classes:
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"positive_class {inp.positive_class!r} not in {classes}")
        imb = prof.target.imbalance_ratio if prof.target else None
        kurt = prof.target.numeric.kurtosis if prof.target and prof.target.numeric else None
        default_primary, default_secondary = default_metrics(inp.task_type, imb, kurt)
        primary = inp.primary_metric or default_primary
        if imb and imb > 3 and primary == "accuracy":
            warnings.append("accuracy is misleading with imbalance > 3:1; consider f1_macro/pr_auc/balanced_accuracy")
        spec = TaskSpec(target=inp.target, task_type=inp.task_type, primary_metric=primary,
                        secondary_metrics=inp.secondary_metrics or [m for m in default_secondary if m != primary],
                        positive_class=inp.positive_class or (classes[-1] if classes and inp.task_type == "binary" else None),
                        n_clusters=inp.n_clusters, time_column=inp.time_column, group_column=inp.group_column,
                        feature_columns=inp.feature_columns, evaluation_only_label=inp.evaluation_only_label,
                        classes=classes)
        prev = ctx.state.task
        if prev and (prev.target != spec.target or prev.task_type != spec.task_type):
            warnings.append("task changed: split/pipelines/search reset")
            ctx.state.split_id = None
            ctx.state.current_pipeline_id = None
            ctx.state.search_tree = []
            ctx.state.best_trial_id = None
            ctx.state.leakage_checked = False
        ctx.state.task = spec
        if prof.target is None and inp.target:
            prof, _ = ctx.project.profile(ds, inp.target)
        return SetTaskOutput(task=spec, n_classes=len(classes) if classes else None, class_counts=counts,
                             warnings=warnings)

    def summarize(self, out: SetTaskOutput) -> str:
        t = out.task
        return f"{t.task_type} target={t.target} metric={t.primary_metric} classes={out.n_classes} {out.warnings or ''}"


TOOLS = [SetTask()]
