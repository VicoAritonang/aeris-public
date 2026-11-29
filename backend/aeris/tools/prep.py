"""Prep pipeline tools: create_pipeline, add/remove/replace_prep_step, preview_pipeline (docs/07 §4)."""

from __future__ import annotations

import warnings
from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import AerisError, ErrorCode
from aeris.ids import new_id
from aeris.prep.compiler import FamilyTraits, compile_pipeline, feature_names_out, strip_samplers
from aeris.prep.steps import PrepStep, auto_pipeline_steps, step_summary, validate_step
from aeris.tools.base import PH_PREP, Tool, ToolContext
from aeris.tools.jev import bind_augment_step
from aeris.tools.taskdata import column_info, encode_target, feature_columns


def _types(ctx: ToolContext, ds: str):
    task = ctx.require_task()
    pdf = ctx.project.pandas(ds)
    prof, _ = ctx.project.profile(ds, task.target)
    feats = feature_columns(task, list(pdf.columns))
    return column_info(prof, pdf, feats), pdf, feats


class PipelineOutput(BaseModel):
    pipeline_id: str
    version: int
    steps: list[PrepStep]
    output_feature_count_estimate: int | None
    warnings: list[str]


def _estimate(ctx: ToolContext, steps: list[PrepStep], ds: str) -> tuple[int | None, list[str]]:
    info, pdf, feats = _types(ctx, ds)
    task = ctx.require_task()
    try:
        cp = compile_pipeline(steps, info, FamilyTraits(), task.task_type, seed=ctx.seed)
        sample = pdf[feats].head(min(500, len(pdf)))
        prep = cp.pipeline
        inf = strip_samplers(prep)
        y = None
        if task.target:
            y, _ = encode_target(task, pdf[task.target].head(len(sample)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            n = int(np.asarray(inf.fit_transform(sample, y)).shape[1])
        return n, cp.warnings + [f"auto: {a}" for a in cp.auto_inserted]
    except AerisError:
        raise
    except Exception as e:
        return None, [f"estimate failed: {type(e).__name__}: {str(e)[:150]}"]


def _save(ctx: ToolContext, pl_id: str, version: int, ds: str, steps: list[PrepStep], name: str | None) -> PipelineOutput:
    n, warns = _estimate(ctx, steps, ds)
    ctx.project.save_pipeline(pl_id, version, ds, [s.model_dump(mode="json") for s in steps], name)
    if pl_id not in ctx.state.pipeline_ids:
        ctx.state.pipeline_ids.append(pl_id)
    ctx.state.current_pipeline_id = pl_id
    return PipelineOutput(pipeline_id=pl_id, version=version, steps=steps, output_feature_count_estimate=n,
                          warnings=warns)


def _load(ctx: ToolContext, pl_id: str):
    row = ctx.project.pipeline(pl_id)
    return row, [PrepStep.model_validate(s) for s in row.steps_json or []]


class CreatePipelineInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: str | None = None
    base: Literal["empty", "auto_minimal", "auto_standard"] = "auto_standard"
    name: str | None = None


class CreatePipeline(Tool):
    name = "create_pipeline"
    group = "prep"
    description = ("Create a prep pipeline. auto_minimal = impute + encode; auto_standard = auto_minimal + scaling for "
                   "linear/NN/distance models (trees skip scaling automatically). Steps are fitted inside CV folds.")
    Input = CreatePipelineInput
    Output = PipelineOutput
    allowed_phases = PH_PREP
    side_effects = "state"

    def validate(self, inp: CreatePipelineInput, ctx: ToolContext) -> None:
        ctx.require_dataset(inp.dataset_version_id)
        ctx.require_task()

    def run(self, inp: CreatePipelineInput, ctx: ToolContext) -> PipelineOutput:
        ds = ctx.require_dataset(inp.dataset_version_id)
        info, _pdf, _ = _types(ctx, ds)
        steps = auto_pipeline_steps(inp.base, info.types, info.cardinality, info.missing)
        return _save(ctx, new_id("pl"), 1, ds, steps, inp.name or inp.base)

    def summarize(self, out: PipelineOutput) -> str:
        return f"{out.pipeline_id} v{out.version}: " + " | ".join(step_summary(s) for s in out.steps) + \
            f" -> ~{out.output_feature_count_estimate} features"


class AddPrepStepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pipeline_id: str | None = Field(None, description="defaults to the current pipeline")
    step: PrepStep
    position: int | None = None
    rationale: str


class AddPrepStep(Tool):
    name = "add_prep_step"
    group = "prep"
    description = ("Add a prep step (impute/scale/transform/encode/outlier/bin/polynomial/interaction/datetime_features/"
                   "text_tfidf/feature_select/dim_reduce/rare_category_group/missing_indicator/resample) to a "
                   "pipeline, creating a new pipeline version. applies_to restricts it to trees or linear/NN models.")
    Input = AddPrepStepInput
    Output = PipelineOutput
    allowed_phases = PH_PREP
    side_effects = "state"

    def validate(self, inp: AddPrepStepInput, ctx: ToolContext) -> None:
        pl_id = inp.pipeline_id or ctx.state.current_pipeline_id
        if not pl_id:
            raise AerisError(ErrorCode.UNKNOWN_ID, "no pipeline", hint="call create_pipeline first")
        row, _ = _load(ctx, pl_id)
        info, _, _ = _types(ctx, row.dataset_version_id)
        validate_step(inp.step, info.types)
        if inp.step.kind == "resample" and ctx.require_task().task_type not in ("binary", "multiclass"):
            raise AerisError(ErrorCode.TASK_MISMATCH, "resample steps are only valid for classification")
        bind_augment_step(ctx, inp.step)

    def run(self, inp: AddPrepStepInput, ctx: ToolContext) -> PipelineOutput:
        pl_id = inp.pipeline_id or ctx.state.current_pipeline_id
        row, steps = _load(ctx, pl_id)  # type: ignore[arg-type]
        step = bind_augment_step(ctx, inp.step.model_copy(update={"rationale": inp.step.rationale or inp.rationale}))
        pos = len(steps) if inp.position is None else max(0, min(len(steps), inp.position))
        steps.insert(pos, step)
        return _save(ctx, row.id, row.version + 1, row.dataset_version_id, steps, row.name)

    summarize = CreatePipeline.summarize


class RemovePrepStepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pipeline_id: str | None = None
    index: int
    rationale: str


class RemovePrepStep(Tool):
    name = "remove_prep_step"
    group = "prep"
    description = "Remove the step at `index` from a pipeline (new version)."
    Input = RemovePrepStepInput
    Output = PipelineOutput
    allowed_phases = PH_PREP
    side_effects = "state"

    def run(self, inp: RemovePrepStepInput, ctx: ToolContext) -> PipelineOutput:
        pl_id = inp.pipeline_id or ctx.state.current_pipeline_id
        if not pl_id:
            raise AerisError(ErrorCode.UNKNOWN_ID, "no pipeline")
        row, steps = _load(ctx, pl_id)
        if not 0 <= inp.index < len(steps):
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"index {inp.index} out of range", hint=f"0..{len(steps) - 1}")
        steps.pop(inp.index)
        return _save(ctx, row.id, row.version + 1, row.dataset_version_id, steps, row.name)

    summarize = CreatePipeline.summarize


class ReplacePrepStepInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pipeline_id: str | None = None
    index: int
    step: PrepStep
    rationale: str


class ReplacePrepStep(Tool):
    name = "replace_prep_step"
    group = "prep"
    description = "Replace the step at `index` (new version)."
    Input = ReplacePrepStepInput
    Output = PipelineOutput
    allowed_phases = PH_PREP
    side_effects = "state"

    def validate(self, inp: ReplacePrepStepInput, ctx: ToolContext) -> None:
        pl_id = inp.pipeline_id or ctx.state.current_pipeline_id
        if not pl_id:
            raise AerisError(ErrorCode.UNKNOWN_ID, "no pipeline")
        row, _ = _load(ctx, pl_id)
        info, _, _ = _types(ctx, row.dataset_version_id)
        validate_step(inp.step, info.types)
        bind_augment_step(ctx, inp.step)

    def run(self, inp: ReplacePrepStepInput, ctx: ToolContext) -> PipelineOutput:
        pl_id = inp.pipeline_id or ctx.state.current_pipeline_id
        row, steps = _load(ctx, pl_id)  # type: ignore[arg-type]
        if not 0 <= inp.index < len(steps):
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"index {inp.index} out of range", hint=f"0..{len(steps) - 1}")
        steps[inp.index] = bind_augment_step(ctx, inp.step.model_copy(
            update={"rationale": inp.step.rationale or inp.rationale}))
        return _save(ctx, row.id, row.version + 1, row.dataset_version_id, steps, row.name)

    summarize = CreatePipeline.summarize


class PreviewPipelineInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pipeline_id: str | None = None
    family_class: Literal["linear_nn_distance", "trees"] = "linear_nn_distance"
    n_rows: int = 5


class PreviewPipelineOutput(BaseModel):
    n_features_in: int
    n_features_out: int
    feature_names_out: list[str]
    nan_after: int
    inf_after: int
    class_counts_after_resample: dict[str, int] | None
    sample_head: list[list[float | None]]
    auto_inserted: list[str]
    warnings: list[str]


class PreviewPipeline(Tool):
    name = "preview_pipeline"
    group = "prep"
    description = ("Fit the pipeline on the first CV training fold and show output features, NaN/inf counts, class "
                   "counts after resampling and a sample. Cheap; call after non-trivial edits.")
    Input = PreviewPipelineInput
    Output = PreviewPipelineOutput
    allowed_phases = PH_PREP

    def validate(self, inp: PreviewPipelineInput, ctx: ToolContext) -> None:
        if not (inp.pipeline_id or ctx.state.current_pipeline_id):
            raise AerisError(ErrorCode.UNKNOWN_ID, "no pipeline", hint="call create_pipeline first")
        if not ctx.state.split_id:
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no split", hint="call create_split first")

    def run(self, inp: PreviewPipelineInput, ctx: ToolContext) -> PreviewPipelineOutput:
        from aeris.tools.taskdata import build_task_data, make_payload

        row, steps = _load(ctx, inp.pipeline_id or ctx.state.current_pipeline_id)  # type: ignore[arg-type]
        data = build_task_data(make_payload(ctx))
        traits = FamilyTraits(inp.family_class, handles_missing=False, needs_scaling=inp.family_class != "trees")
        cp = compile_pipeline(steps, data.col_info, traits, data.task, seed=ctx.seed)
        tr = np.asarray(data.folds[0][0]) if data.folds else np.arange(len(data.y))
        Xtr, ytr = data.X.iloc[tr], data.y[tr]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipe = cp.pipeline
            Xo, yo = Xtr, ytr
            for _nm, s in pipe.steps:  # samplers may sit first (jev_augment) or last
                if hasattr(s, "fit_resample"):
                    Xo, yo = s.fit_resample(Xo, yo)
                else:
                    Xo = s.fit_transform(Xo, yo)
        Xo = np.asarray(Xo, dtype=float)
        counts = None
        if data.classes and cp.has_samplers:
            u, c = np.unique(yo, return_counts=True)
            counts = {data.classes[int(i)]: int(n) for i, n in zip(u, c, strict=True)}
        inf = strip_samplers(pipe)
        names = feature_names_out(inf[0], Xo.shape[1]) if len(inf.steps) == 1 else feature_names_out(inf, Xo.shape[1])
        head = [[None if not np.isfinite(v) else round(float(v), 5) for v in r] for r in Xo[: inp.n_rows, :30]]
        return PreviewPipelineOutput(n_features_in=data.X.shape[1], n_features_out=Xo.shape[1],
                                     feature_names_out=names[:200], nan_after=int(np.isnan(Xo).sum()),
                                     inf_after=int(np.isinf(Xo).sum()), class_counts_after_resample=counts,
                                     sample_head=head, auto_inserted=cp.auto_inserted, warnings=cp.warnings)

    def summarize(self, out: PreviewPipelineOutput) -> str:
        return (f"{out.n_features_in}->{out.n_features_out} features, NaN={out.nan_after}, inf={out.inf_after}"
                + (f", resampled={out.class_counts_after_resample}" if out.class_counts_after_resample else ""))


TOOLS = [CreatePipeline(), AddPrepStep(), RemovePrepStep(), ReplacePrepStep(), PreviewPipeline()]
