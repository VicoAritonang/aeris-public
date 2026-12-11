"""Jev System-1 tools (docs/07 §12, docs/20, ADR-0012): jev_audit_columns, jev_features, jev_zero_shot, jev_augment.

Thin adapters: the logic lives in `aeris.jev`. All four are opt-in (`allow.jev`), because they send row values to
OpenRouter/TypeSafe, and their cost counts against the run's LLM budget.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from aeris.core.state import Finding
from aeris.core.types import AerisError, ErrorCode, Param, Phase
from aeris.ids import new_id
from aeris.jev.audit import ColumnVerdict, audit_columns, column_state
from aeris.jev.client import JEV_MODELS, JevClient, JevError
from aeris.jev.features import FeatureRecipe, apply_recipe, estimate_cost
from aeris.jev.questions import JevQuestionSpec
from aeris.jev.zero_shot import Agreement, Suspect, agreement, predict, prior_columns, suspects
from aeris.prep.steps import ColumnSelector, PrepStep
from aeris.storage.workspace import write_json
from aeris.tools.base import PH_PREP, Tool, ToolContext
from aeris.tools.taskdata import column_info, feature_columns, pos_index

MAX_STATES = 50_000
# a missed leak costs far more than a second look, so post-outcome flags early (live Titanic: alive 0.68, others <= 0.18)
FLAG_AT = {"post_outcome": 0.5, "pii": 0.7, "identifier": 0.7, "semantic_text": 0.6}
PH_JEV_DATA = {Phase.EDA, Phase.PREPARE}


# ------------------------------------------------------------------------ shared helpers
def jev_client(ctx: ToolContext, models: list[str] | None = None) -> JevClient:
    if not ctx.state.allow.get("jev", ctx.project.config.allow.jev):
        raise AerisError(ErrorCode.TOOL_DISABLED, "Jev tools are disabled for this run (they send row values to "
                         "OpenRouter)", hint="enable allow.jev (run option --allow-jev / aeris.yaml allow.jev: true)",
                         retryable=False)
    mock = getattr(ctx.app, "jev_mock", None)
    if mock is None and not JevClient.configured():
        raise AerisError(ErrorCode.TOOL_DISABLED, "Jev needs OPENROUTER_API_KEY", retryable=False)
    st = ctx.state
    cli: JevClient | None = None

    def budget(est: float) -> None:
        spent = st.used.llm_usd + (cli.total_cost if cli else 0.0)
        if st.mode != "manual" and spent + est > st.budgets.max_llm_usd:
            raise AerisError(ErrorCode.BUDGET_EXHAUSTED, f"LLM budget ${st.budgets.max_llm_usd} would be exceeded "
                             "by Jev calls", retryable=False)

    from aeris.llm.policy import allowed

    wanted = models or ctx.project.config.llm.jev_models or list(JEV_MODELS)
    permitted = [m for m in wanted if mock is not None or allowed(f"openrouter:{m}")]
    if not permitted:
        raise AerisError(ErrorCode.TOOL_DISABLED, f"no Jev model in {wanted} is in AERIS_MODEL_ALLOWLIST",
                         retryable=False)
    cli = JevClient(models=permitted,
                    cache_path=ctx.app.workspace.meta_dir / "jev_cache.sqlite", budget_check=budget, mock=mock)
    return cli


def record_usage(ctx: ToolContext, cli: JevClient, purpose: str) -> dict:
    u = cli.usage()
    on_call = getattr(ctx.llm, "on_call", None)
    info = {"role": "jev", "model": ",".join(u["models"]) or cli.models[0], "provider": "openrouter",
            "tokens_in": u["input_tokens"], "tokens_out": 0, "cost_usd": u["cost_usd"], "latency_ms": 0.0,
            "cache_hit": u["requests"] == 0, "purpose": purpose, "prompt_version": None, "run_id": ctx.run_id}
    if on_call is not None:
        on_call(info)  # agent loop: adds to used.llm_usd, writes the llm_call row, emits the event
    else:
        ctx.state.used.llm_usd += u["cost_usd"]
    return u


def _run_jev(fn: Any) -> Any:
    try:
        return fn()
    except JevError as e:
        raise AerisError(ErrorCode.INTERNAL, f"Jev call failed: {str(e)[:300]}",
                         hint="retry later or continue without Jev", retryable=True) from e


def _guard_columns(ctx: ToolContext, ds: str, cols: list[str]) -> None:
    ctx.check_columns(ds, cols)
    task = ctx.state.task
    banned = {task.target, task.evaluation_only_label} - {None} if task else set()
    bad = [c for c in cols if c in banned]
    if bad:
        raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"Jev inputs must not include the target/label {bad}",
                         hint="the answer would be computed from the label (leakage)")


def _new_version(ctx: ToolContext, ds: str, df: Any, op: dict, new_cols: list[str]) -> tuple[str, list[str]]:
    """Store a new dataset version with added columns; a split on the old version is invalidated."""
    row = ctx.project.add_dataset(df, ctx.project.dataset_row(ds).name, ds, [op])
    ctx.state.dataset_version_id = row.id
    warnings = []
    if ctx.state.split_id:
        warnings.append(f"split {ctx.state.split_id} refers to the previous dataset version; call create_split again "
                        "(same seed and rows give the same folds)")
        ctx.state.split_id = None
        ctx.state.current_pipeline_id = None
    task = ctx.state.task
    if task and task.feature_columns is not None:
        task.feature_columns = [*task.feature_columns, *[c for c in new_cols if c not in task.feature_columns]]
    return row.id, warnings


# ------------------------------------------------------------------------ jev_audit_columns
class JevAuditColumnsInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: str | None = None
    columns: list[str] | None = Field(None, description="None = every column except the target")
    rationale: str | None = None


class JevAuditColumnsOutput(BaseModel):
    verdicts: list[ColumnVerdict]
    post_outcome_risk: list[str]
    pii: list[str]
    identifiers: list[str]
    semantic_text: list[str]
    usage: dict


class JevAuditColumns(Tool):
    name = "jev_audit_columns"
    group = "jev"
    description = ("System-1 semantic audit of columns (Jev): calibrated probabilities that a column is post-outcome "
                   "leakage, personal data, a meaningless identifier, or text worth turning into features. Reads names, "
                   "types and a few values. Cheap; use in EDA next to check_leakage. Flags become findings.")
    Input = JevAuditColumnsInput
    Output = JevAuditColumnsOutput
    allowed_phases = {Phase.UNDERSTAND, Phase.EDA, Phase.PREPARE}
    disabled_flag = "jev"

    def validate(self, inp: JevAuditColumnsInput, ctx: ToolContext) -> None:
        ds = ctx.require_dataset(inp.dataset_version_id)
        ctx.check_columns(ds, inp.columns)

    def run(self, inp: JevAuditColumnsInput, ctx: ToolContext) -> JevAuditColumnsOutput:
        ds = ctx.require_dataset(inp.dataset_version_id)
        target = ctx.state.task.target if ctx.state.task else None
        prof, _ = ctx.project.profile(ds, target)
        df = ctx.project.frame(ds)
        cols = inp.columns or [c for c in df.columns if c != target]
        send = ctx.project.config.privacy.send_samples
        states = []
        for c in cols:
            cp = prof.column(c)
            samples = df.get_column(c).drop_nulls().unique(maintain_order=True).head(5).to_list() if send else []
            states.append(column_state(c, cp.inferred_type if cp else "unknown", str(df.schema[c]), samples,
                                       cp.unique_pct if cp else 0.0, cp.missing_pct if cp else 0.0, target,
                                       ctx.state.goal))
        cli = jev_client(ctx)
        verdicts = _run_jev(lambda: audit_columns(cli, states))
        usage = record_usage(ctx, cli, "jev_audit_columns")
        flags: dict[str, list[str]] = {"post_outcome": [], "pii": [], "identifier": [], "semantic_text": []}
        prefix = {"post_outcome": ("jevleak_", "warn", "may be known only after the outcome (leakage risk)"),
                  "pii": ("jevpii_", "warn", "looks like personal data"),
                  "identifier": ("jevid_", "info", "looks like an identifier without predictive meaning"),
                  "semantic_text": ("jevtext_", "info", "holds text whose meaning could become features (jev_features)")}
        known = {f.id for f in ctx.state.findings}
        for v in verdicts:
            for k, (pfx, sev, what) in prefix.items():
                p = getattr(v, k)
                if p is not None and p >= FLAG_AT[k]:
                    flags[k].append(v.column)
                    fid = f"{pfx}{v.column}"
                    if fid not in known:
                        ctx.state.findings.append(Finding(id=fid, source="jev_audit_columns", severity=sev,  # type: ignore[arg-type]
                                                          statement=f"column {v.column!r} {what}",
                                                          evidence=f"Jev P={p:.2f}", confidence=p))
        return JevAuditColumnsOutput(verdicts=verdicts, post_outcome_risk=flags["post_outcome"], pii=flags["pii"],
                                     identifiers=flags["identifier"], semantic_text=flags["semantic_text"], usage=usage)

    def summarize(self, out: JevAuditColumnsOutput) -> str:
        return (f"{len(out.verdicts)} columns; leakage risk {out.post_outcome_risk}; pii {out.pii}; ids {out.identifiers}; "
                f"text {out.semantic_text}; ${out.usage['cost_usd']}")


# ------------------------------------------------------------------------ jev_features
class JevFeaturesInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: str | None = None
    columns: list[str] = Field(description="source columns (never the target)")
    mode: Literal["per_value", "per_row"] = Field("per_value", description="per_value = ask about one column's value (unique values asked once; "
                                               "good for text/categories); per_row = ask about the whole record of "
                                               "`columns`")
    questions: list[JevQuestionSpec] = Field(description="1..8 questions; each adds columns named after it")
    context: str | None = Field(None, description="one or two sentences about the data/domain; improves answers")
    reason: str


class JevFeaturesOutput(BaseModel):
    dataset_version_id: str
    parent_id: str
    new_columns: list[str]
    n_rows: int
    n_states: int
    refused: dict[str, int]
    stats: list[dict]
    usage: dict
    warnings: list[str]


class JevFeatures(Tool):
    name = "jev_features"
    group = "jev"
    description = ("Turn text, categories or whole records into numeric features with Jev (System-1 decisions): "
                   "score = rating on a scale (e.g. sentiment 1-10, urgency), choice = category + probabilities "
                   "(topic, intent), noul = probability a statement is true ('mentions a refund'). Target-free and "
                   "row-wise, so leakage-safe; creates a new dataset version. Compare CV with and without.")
    Input = JevFeaturesInput
    Output = JevFeaturesOutput
    allowed_phases = PH_JEV_DATA
    side_effects = "new_dataset_version"
    disabled_flag = "jev"

    def _recipe(self, inp: JevFeaturesInput, models: list[str]) -> FeatureRecipe:
        return FeatureRecipe(columns=inp.columns, mode=inp.mode, context=inp.context, questions=inp.questions,
                             models=models)

    def validate(self, inp: JevFeaturesInput, ctx: ToolContext) -> None:
        ds = ctx.require_dataset(inp.dataset_version_id)
        if not inp.columns:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "columns must not be empty")
        _guard_columns(ctx, ds, inp.columns)
        if inp.mode == "per_value" and len(inp.columns) != 1:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "per_value mode takes exactly one column",
                             hint="call once per column, or use mode=per_row for a joint judgement")
        if not 1 <= len(inp.questions) <= 8:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "give 1..8 questions")
        existing = set(ctx.project.frame(ds).columns)
        out_cols: list[str] = []
        for q in inp.questions:
            q.validate_spec()
            out_cols += q.output_columns()
        clash = sorted({c for c in out_cols if c in existing or out_cols.count(c) > 1})
        if clash:
            raise AerisError(ErrorCode.SCHEMA_INVALID, f"output columns already exist or repeat: {clash}",
                             hint="rename the questions")
        n_states, _ = estimate_cost(ctx.project.frame(ds), self._recipe(inp, []))
        if n_states > MAX_STATES:
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"{n_states} distinct inputs exceed {MAX_STATES}",
                             hint="use per_value on a categorical/text column, or fewer columns")

    def run(self, inp: JevFeaturesInput, ctx: ToolContext) -> JevFeaturesOutput:
        ds = ctx.require_dataset(inp.dataset_version_id)
        df = ctx.project.frame(ds)
        cli = jev_client(ctx)
        recipe = self._recipe(inp, cli.models)
        out, rep = _run_jev(lambda: apply_recipe(df, recipe, cli, progress=lambda i, n: ctx.progress(i / n, f"{i}/{n}"),
                                                 cancelled=ctx.cancelled))
        usage = record_usage(ctx, cli, "jev_features")
        new_id_, warns = _new_version(ctx, ds, out, {"op": "jev_features", "recipe": recipe.model_dump(mode="json"),
                                                      "reason": inp.reason}, rep.new_columns)
        return JevFeaturesOutput(dataset_version_id=new_id_, parent_id=ds, new_columns=rep.new_columns, n_rows=rep.n_rows,
                                 n_states=rep.n_states, refused=rep.refused,
                                 stats=[s.model_dump(mode="json") for s in rep.stats], usage=usage,
                                 warnings=rep.warnings + warns)

    def summarize(self, out: JevFeaturesOutput) -> str:
        return (f"{out.dataset_version_id}: +{out.new_columns} from {out.n_states} distinct inputs; "
                f"${out.usage['cost_usd']} ({out.usage['cache_hits']} cached)")


# ------------------------------------------------------------------------ jev_zero_shot
class ClassDescription(BaseModel):
    model_config = ConfigDict(extra="forbid")
    label: str
    description: str


class JevZeroShotInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    feature_columns: list[str] | None = Field(None, description="None = task features without id-like columns")
    instructions: str | None = Field(None, description="question override; default 'Predict <target> ...' + goal")
    class_descriptions: list[ClassDescription] | None = Field(None, description="what each class means (improves "
                                                                                "zero-shot accuracy)")
    context: str | None = None
    sample_rows: int | None = Field(None, description="rows scored for the audit (default 300; max 5000)")
    add_prior_feature: bool = Field(False, description="add Jev's class probabilities as jev_prior* feature columns "
                                                       "for ALL rows (teacher signal; leakage-free)")
    rationale: str


class JevZeroShotOutput(BaseModel):
    agreement: Agreement
    label_suspects: list[Suspect]
    prior_columns: list[str]
    dataset_version_id: str
    usage: dict
    warnings: list[str]


class JevZeroShot(Tool):
    name = "jev_zero_shot"
    group = "jev"
    description = ("Ask Jev to predict the classification target from each record WITHOUT labels, then score it "
                   "against the labels: a world-knowledge baseline (verdict strong/useful/weak/chance), rows where Jev "
                   "confidently disagrees (label-noise suspects), and optionally jev_prior* feature columns so models "
                   "can learn from Jev as a teacher. Near-perfect agreement can mean a leaky column.")
    Input = JevZeroShotInput
    Output = JevZeroShotOutput
    allowed_phases = PH_JEV_DATA
    side_effects = "new_dataset_version"
    disabled_flag = "jev"

    def validate(self, inp: JevZeroShotInput, ctx: ToolContext) -> None:
        task = ctx.require_task()
        if task.task_type not in ("binary", "multiclass"):
            raise AerisError(ErrorCode.TASK_MISMATCH, "jev_zero_shot needs a classification task",
                             hint="for regression use jev_features with a score question")
        ds = ctx.require_dataset()
        if inp.feature_columns:
            _guard_columns(ctx, ds, inp.feature_columns)
        if inp.sample_rows is not None and not 20 <= inp.sample_rows <= 5000:
            raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, "sample_rows must be in [20, 5000]")
        if inp.add_prior_feature and any(c.startswith("jev_prior") for c in ctx.project.frame(ds).columns):
            raise AerisError(ErrorCode.SCHEMA_INVALID, "jev_prior columns already exist on this dataset version")

    def run(self, inp: JevZeroShotInput, ctx: ToolContext) -> JevZeroShotOutput:
        import polars as pl

        task = ctx.require_task()
        ds = ctx.require_dataset()
        df = ctx.project.frame(ds)
        prof, _ = ctx.project.profile(ds, task.target)
        feats = inp.feature_columns or [c for c in feature_columns(task, df.columns) if c not in prof.suspected_ids]
        classes = task.classes or sorted(df.get_column(task.target).drop_nulls().cast(pl.String).unique().to_list())  # type: ignore[arg-type]
        labels = df.get_column(task.target).cast(pl.String).to_list()  # type: ignore[arg-type]
        if ctx.state.split_id and ctx.project.split_row(ctx.state.split_id).dataset_version_id == ds:
            eval_rows = [int(i) for i in ctx.project.split_train(ctx.state.split_id)[0]]  # train rows only
        else:
            eval_rows = [i for i, v in enumerate(labels) if v is not None]
        rng = np.random.default_rng(ctx.seed)
        n = min(inp.sample_rows or 300, len(eval_rows))
        sample = sorted(rng.choice(eval_rows, n, replace=False).tolist()) if n < len(eval_rows) else eval_rows
        descr = {d.label: d.description for d in inp.class_descriptions or []}
        cli = jev_client(ctx)
        rows = list(range(df.height)) if inp.add_prior_feature else sample
        sub = df if inp.add_prior_feature else df[sample]
        P, _ = _run_jev(lambda: predict(cli, sub, feats, task.target, classes, ctx.state.goal,  # type: ignore[arg-type]
                                        inp.instructions, inp.context, descr,
                                        progress=lambda i, m: ctx.progress(i / m, f"{i}/{m}"), cancelled=ctx.cancelled))
        usage = record_usage(ctx, cli, "jev_zero_shot")
        at = {r: i for i, r in enumerate(rows)}
        Ps = P[[at[r] for r in sample]]
        ys = [labels[r] for r in sample]
        agr = agreement(Ps, ys, classes, pos_index(task))  # type: ignore[arg-type]
        sus = suspects(Ps, ys, sample, classes)
        warnings = []
        if agr.accuracy >= 0.98 and agr.n_rows >= 30:
            warnings.append("near-perfect zero-shot agreement: some input column may reveal the label; check leakage")
        if agr.refused > 0.05 * max(1, n):
            warnings.append(f"{agr.refused} rows refused/unanswered")
        prior_cols: list[str] = []
        new_ds = ds
        if inp.add_prior_feature:
            cols = prior_columns(P, classes, pos_index(task))
            out = df.with_columns([pl.Series(k, np.round(v, 4), dtype=pl.Float64) for k, v in cols.items()])
            prior_cols = list(cols)
            new_ds, w = _new_version(ctx, ds, out, {"op": "jev_zero_shot_prior", "feature_columns": feats,
                                                     "classes": classes, "instructions": inp.instructions,
                                                     "context": inp.context, "class_descriptions": descr,
                                                     "models": cli.models}, prior_cols)
            warnings += w
        ctx.state.findings = [f for f in ctx.state.findings if f.id != "jev_zero_shot"]
        ctx.state.findings.append(Finding(id="jev_zero_shot", source="jev_zero_shot",
                                          severity="warn" if warnings[:1] and "leak" in warnings[0] else "info",
                                          statement=f"Jev zero-shot verdict {agr.verdict}: balanced accuracy "
                                                    f"{agr.balanced_accuracy}, ROC-AUC {agr.roc_auc} on {agr.n_rows} rows; "
                                                    f"{len(sus)} label-noise suspects",
                                          evidence="jev_zero_shot", confidence=1.0))
        return JevZeroShotOutput(agreement=agr, label_suspects=sus, prior_columns=prior_cols, dataset_version_id=new_ds,
                                 usage=usage, warnings=warnings)

    def summarize(self, out: JevZeroShotOutput) -> str:
        a = out.agreement
        return (f"verdict={a.verdict} bal_acc={a.balanced_accuracy} auc={a.roc_auc} (n={a.n_rows}, majority "
                f"{a.majority_accuracy}); suspects={len(out.label_suspects)}; prior={out.prior_columns}; "
                f"${out.usage['cost_usd']}")


# ------------------------------------------------------------------------ jev_augment
class JevAugmentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target_class: str | None = Field(None, description="class to augment; None = rarest class in the train split")
    n_rows: int | None = Field(None, description="synthetic rows wanted (10..2000); None = min(gap to majority, 300)")
    seeds_per_call: int | None = Field(None, description="real rows shown per generator call (1..8, default 3); "
                                                         "fewer seeds = usable in more CV folds")
    rows_per_call: int | None = Field(None, description="rows per generator call (2..25, default 10)")
    min_class_prob: float | None = Field(None, description="Jev P(target_class) needed to keep a row (default 0.6)")
    min_plausibility: float | None = Field(None, description="Jev P(plausible record) needed (default 0.5)")
    context: str | None = None
    rationale: str


class JevAugmentOutput(BaseModel):
    augment_id: str
    target_class: str
    n_requested: int
    n_generated: int
    n_schema_valid: int
    n_accepted: int
    acceptance_rate: float
    verifier_auc: float | None
    verifier_recall: float | None
    usable_per_fold: list[int]
    suggested_step: PrepStep
    usage: dict
    warnings: list[str]


class JevAugment(Tool):
    name = "jev_augment"
    group = "jev"
    description = ("Imbalance: an LLM writes synthetic records of a rare class from a few real train rows, schema checks "
                   "reject impossible values, Jev keeps rows it judges to be that class and plausible. Stored as an "
                   "augmentation set; add it with add_prep_step resample.jev_augment (fold-safe: a synthetic row only "
                   "trains folds that contain all its seed rows) and compare CV against class_weight/SMOTE.")
    Input = JevAugmentInput
    Output = JevAugmentOutput
    allowed_phases = PH_PREP
    side_effects = "new_artifact"
    disabled_flag = "jev"

    def validate(self, inp: JevAugmentInput, ctx: ToolContext) -> None:
        task = ctx.require_task()
        if task.task_type not in ("binary", "multiclass"):
            raise AerisError(ErrorCode.TASK_MISMATCH, "jev_augment is for classification imbalance")
        if not ctx.state.split_id:
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no split", hint="call create_split first (seeds come from "
                             "the train split only)")
        if inp.target_class is not None and inp.target_class not in (task.classes or []):
            raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown class {inp.target_class!r}", hint=f"classes: {task.classes}")
        for name, v, lo, hi in (("n_rows", inp.n_rows, 10, 2000), ("seeds_per_call", inp.seeds_per_call, 1, 8),
                                ("rows_per_call", inp.rows_per_call, 2, 25), ("min_class_prob", inp.min_class_prob, 0, 1),
                                ("min_plausibility", inp.min_plausibility, 0, 1)):
            if v is not None and not lo <= v <= hi:
                raise AerisError(ErrorCode.PARAM_OUT_OF_RANGE, f"{name} must be in [{lo}, {hi}]")

    def run(self, inp: JevAugmentInput, ctx: ToolContext) -> JevAugmentOutput:
        from aeris.data.io import to_pandas
        from aeris.jev.augment import run_augment

        task = ctx.require_task()
        split = ctx.project.split_row(ctx.state.split_id)  # type: ignore[arg-type]
        tr_idx, folds = ctx.project.split_train(split.id)
        pdf = to_pandas(ctx.project.frame(split.dataset_version_id))
        train = pdf.iloc[tr_idx].reset_index(drop=True)  # indexed by train position, like TaskData
        prof, _ = ctx.project.profile(split.dataset_version_id, task.target)
        feats = feature_columns(task, list(pdf.columns))
        types = column_info(prof, train, feats).types
        y = train[task.target].astype(str).tolist()  # type: ignore[index]
        classes = task.classes or sorted(set(y))
        counts = {c: y.count(c) for c in classes}
        target_class = inp.target_class or min(counts, key=lambda c: counts[c])
        n_rows = inp.n_rows or max(10, min(max(counts.values()) - counts[target_class], 300))
        llm = generator_llm(ctx)
        cli = jev_client(ctx)
        rows, rep = _run_jev(lambda: run_augment(
            llm, cli, train, feats, types, y, task.target, classes, target_class, folds, n_rows,  # type: ignore[arg-type]
            inp.seeds_per_call or 3, inp.rows_per_call or 10,
            0.6 if inp.min_class_prob is None else inp.min_class_prob,
            0.5 if inp.min_plausibility is None else inp.min_plausibility, ctx.state.goal, inp.context, ctx.seed,
            ctx.run_id, progress=ctx.progress))
        usage = record_usage(ctx, cli, "jev_augment")
        au = new_id("au")
        d = ctx.project.paths.augmentations / au
        d.mkdir(parents=True, exist_ok=True)
        rows.to_parquet(d / "rows.parquet")
        meta = {"augment_id": au, "split_id": split.id, "dataset_version_id": split.dataset_version_id,
                "rows_path": str(d / "rows.parquet"), "report": rep.model_dump(mode="json"), "rationale": inp.rationale}
        write_json(d / "meta.json", meta)
        ctx.project.add_artifact("jev_augment", d / "meta.json", meta=meta, run_id=ctx.run_id, artifact_id=au)
        step = PrepStep(kind="resample", method="jev_augment", columns=ColumnSelector(mode="all"),
                        params=[Param(name="augment_id", value=au)],
                        rationale=f"{rep.n_accepted} Jev-verified synthetic {target_class!r} rows")
        return JevAugmentOutput(augment_id=au, target_class=target_class, n_requested=rep.n_requested,
                                n_generated=rep.n_generated, n_schema_valid=rep.n_schema_valid, n_accepted=rep.n_accepted,
                                acceptance_rate=rep.acceptance_rate, verifier_auc=rep.verifier_auc,
                                verifier_recall=rep.verifier_recall, usable_per_fold=rep.usable_per_fold,
                                suggested_step=step, usage=usage, warnings=rep.warnings)

    def summarize(self, out: JevAugmentOutput) -> str:
        return (f"{out.augment_id}: {out.n_accepted}/{out.n_schema_valid} valid rows kept for {out.target_class!r} "
                f"(verifier AUC {out.verifier_auc}); per fold {out.usable_per_fold}; ${out.usage['cost_usd']}")


def generator_llm(ctx: ToolContext) -> Any:
    if ctx.llm is not None and ctx.llm.available("generator"):
        return ctx.llm
    from aeris.llm.adapter import LLMClient
    from aeris.llm.providers import resolve_preset

    cfg = ctx.project.config.llm
    preset = resolve_preset(ctx.state.llm_preset or cfg.preset or ctx.app.settings.llm_preset)
    llm = LLMClient(routes={k: v.model_dump() for k, v in cfg.roles.items()}, preset=preset,
                    cache_dir=ctx.app.workspace.llm_cache_dir, mock=getattr(ctx.app, "llm_mock", None))
    if not llm.available("generator"):
        raise AerisError(ErrorCode.TOOL_DISABLED, "jev_augment needs a generator LLM (no provider configured)",
                         retryable=False)
    return llm


def bind_augment_step(ctx: ToolContext, step: PrepStep) -> PrepStep:
    """resample.jev_augment: check the augmentation set belongs to the current split and pin its rows file."""
    if not (step.kind == "resample" and step.method == "jev_augment"):
        return step
    au = next((p.value for p in step.params if p.name == "augment_id"), None)
    if not isinstance(au, str):
        raise AerisError(ErrorCode.SCHEMA_INVALID, "resample.jev_augment needs param augment_id", hint="from jev_augment")
    art = ctx.project.artifact(au)
    if art.kind != "jev_augment":
        raise AerisError(ErrorCode.UNKNOWN_ID, f"{au} is not a jev_augment set")
    meta = art.meta_json or {}
    if meta.get("split_id") != ctx.state.split_id:
        raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"augmentation {au} was built on split {meta.get('split_id')}, "
                         f"current split is {ctx.state.split_id}", hint="seed positions only hold for their own split; "
                         "run jev_augment again")
    return step.model_copy(update={"params": [Param(name="augment_id", value=au),
                                              Param(name="rows_path", value=meta["rows_path"])]})


def check_augment_steps(ctx: ToolContext, steps: list[dict]) -> None:
    for s in steps:
        if s.get("kind") == "resample" and s.get("method") == "jev_augment":
            bind_augment_step(ctx, PrepStep.model_validate(s))


TOOLS = [JevAuditColumns(), JevFeatures(), JevZeroShot(), JevAugment()]
