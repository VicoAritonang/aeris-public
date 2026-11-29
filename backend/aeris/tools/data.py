"""Data tools: load_dataset, clean_dataset (docs/07 §1)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import AerisError, ErrorCode, Phase
from aeris.data.clean import INFERENCE_SAFE_OPS, CleanOp, apply_ops
from aeris.data.io import BUILTINS, CsvOptions, download_url, load_builtin, read_file, sanitize_columns
from aeris.tools.base import PH_EDA_UP, PH_UNDERSTAND, Tool, ToolContext


class ColumnBrief(BaseModel):
    name: str
    dtype: str


class LoadDatasetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: Literal["file", "builtin", "url"]
    path_or_name: str = Field(description="file path inside workspace uploads, builtin name, or https URL")
    format: Literal["auto", "csv", "parquet", "xlsx", "json", "feather"] = "auto"
    csv_options: CsvOptions | None = None
    name: str | None = None


class LoadDatasetOutput(BaseModel):
    dataset_version_id: str
    n_rows: int
    n_cols: int
    columns: list[ColumnBrief]
    sha256: str
    warnings: list[str]


class LoadDataset(Tool):
    name = "load_dataset"
    group = "data"
    description = ("Ingest a file, builtin dataset (iris, wine, breast_cancer, diabetes, california_housing, penguins, "
                   "titanic) or URL as a new immutable dataset version. Column names are sanitized to snake_case.")
    Input = LoadDatasetInput
    Output = LoadDatasetOutput
    allowed_phases = PH_UNDERSTAND
    side_effects = "new_dataset_version"

    def validate(self, inp: LoadDatasetInput, ctx: ToolContext) -> None:
        if inp.source == "builtin" and inp.path_or_name not in BUILTINS:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"unknown builtin {inp.path_or_name!r}", hint=f"valid: {list(BUILTINS)}")
        if inp.source == "url" and not ctx.project.config.allow.url_datasets:
            raise AerisError(ErrorCode.TOOL_DISABLED, "URL datasets are disabled", hint="set allow.url_datasets: true")

    def run(self, inp: LoadDatasetInput, ctx: ToolContext) -> LoadDatasetOutput:
        if inp.source == "builtin":
            df = load_builtin(inp.path_or_name)
            name = inp.name or inp.path_or_name
        elif inp.source == "url":
            p = download_url(inp.path_or_name, ctx.project.paths.uploads, ctx.app.settings.max_upload_mb)
            df = read_file(p, inp.format, inp.csv_options)
            name = inp.name or p.stem
        else:
            p = Path(inp.path_or_name)
            if not p.is_absolute():
                p = ctx.project.paths.uploads / p
            p = ctx.app.workspace.ensure_inside(p)
            if not p.exists():
                raise AerisError(ErrorCode.UNKNOWN_ID, f"file not found: {p.name}",
                               hint=f"uploads: {[x.name for x in ctx.project.paths.uploads.glob('*')][:20]}")
            if p.stat().st_size > ctx.app.settings.max_upload_mb * 1024 * 1024:
                raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "file exceeds AERIS_MAX_UPLOAD_MB")
            df = read_file(p, inp.format, inp.csv_options)
            name = inp.name or p.stem
        df, warnings = sanitize_columns(df)
        if df.height == 0 or df.width == 0:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "dataset is empty")
        row = ctx.project.add_dataset(df, name, None, [{"op": "load", "source": inp.source, "ref": inp.path_or_name}])
        ctx.state.dataset_version_id = row.id
        ctx.state.original_dataset_version_id = ctx.state.original_dataset_version_id or row.id
        return LoadDatasetOutput(dataset_version_id=row.id, n_rows=row.n_rows, n_cols=row.n_cols,
                                 columns=[ColumnBrief(name=s["name"], dtype=s["dtype"]) for s in row.columns_json or []],
                                 sha256=row.sha256, warnings=warnings)

    def summarize(self, out: LoadDatasetOutput) -> str:
        return f"{out.dataset_version_id}: {out.n_rows} rows x {out.n_cols} cols"


class CleanDatasetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_version_id: str | None = Field(None, description="defaults to the run's current dataset version")
    ops: list[CleanOp]
    reason: str


class CleanDatasetOutput(BaseModel):
    dataset_version_id: str
    parent_id: str
    rows_before: int
    rows_after: int
    cols_before: int
    cols_after: int
    op_reports: list[str]
    warnings: list[str] = Field(default_factory=list)


class CleanDataset(Tool):
    name = "clean_dataset"
    group = "data"
    description = ("Apply deterministic, NON-learned cleaning ops (drop duplicates/columns, cast types, replace sentinel "
                   "values, drop invalid rows, normalize case...) producing a new dataset version. Learned transforms "
                   "(imputation, scaling, encoding) belong in the prep pipeline instead.")
    Input = CleanDatasetInput
    Output = CleanDatasetOutput
    allowed_phases = {Phase.EDA, Phase.PREPARE, Phase.UNDERSTAND}
    side_effects = "new_dataset_version"

    def validate(self, inp: CleanDatasetInput, ctx: ToolContext) -> None:
        ctx.require_dataset(inp.dataset_version_id)
        if not inp.ops:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "ops must not be empty")

    def run(self, inp: CleanDatasetInput, ctx: ToolContext) -> CleanDatasetOutput:
        ds = ctx.require_dataset(inp.dataset_version_id)
        df = ctx.project.frame(ds)
        target = ctx.state.task.target if ctx.state.task else None
        warnings = []
        if ctx.state.split_id:
            unsafe = [o.kind for o in inp.ops if o.kind not in INFERENCE_SAFE_OPS]
            if unsafe:
                warnings.append(f"split {ctx.state.split_id} invalidated by row/column-changing ops {unsafe}; "
                                f"a new split must be created (create_split)")
        out, reports = apply_ops(df, inp.ops, target)
        if out.height == 0:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "cleaning removed all rows")
        if target and target not in out.columns:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "target column was removed")
        _resolve_findings(ctx, inp.ops, df.columns, out.columns, reports)
        row = ctx.project.add_dataset(out, ctx.project.dataset_row(ds).name, ds,
                                      [{"op": "clean", "ops": [o.model_dump(exclude_none=True) for o in inp.ops],
                                        "reason": inp.reason}])
        ctx.state.dataset_version_id = row.id
        if ctx.state.split_id and warnings:
            ctx.state.split_id = None
            ctx.state.current_pipeline_id = None
        if ctx.state.task and ctx.state.task.feature_columns:
            ctx.state.task.feature_columns = [c for c in ctx.state.task.feature_columns if c in out.columns]
        ctx.state.leakage_checked = (ctx.state.leakage_checked and not any(o.kind == "drop_columns" for o in inp.ops)) or \
            ctx.state.leakage_checked
        return CleanDatasetOutput(dataset_version_id=row.id, parent_id=ds, rows_before=df.height, rows_after=out.height,
                                  cols_before=df.width, cols_after=out.width, op_reports=reports, warnings=warnings)

    def summarize(self, out: CleanDatasetOutput) -> str:
        return f"{out.dataset_version_id}: rows {out.rows_before}->{out.rows_after}, cols {out.cols_before}->{out.cols_after}; " + "; ".join(out.op_reports)


COLUMN_FINDING_PREFIXES = ("leak_", "id_", "constant_", "dominant_", "leakname_", "missing_", "skew_", "highcard_",
                           "jevleak_", "jevpii_", "jevid_", "jevtext_")


def _resolve_findings(ctx: ToolContext, ops: list[CleanOp], before: list[str], after: list[str], reports: list[str]) -> None:
    """Mark findings about removed columns / removed duplicates as addressed, so later reviews see a consistent state."""
    removed = set(before) - set(after)
    dedup = any(o.kind in ("drop_duplicates", "dedupe_near") for o in ops)
    for f in ctx.state.findings:
        if f.status != "open":
            continue
        col = next((f.id[len(pfx):] for pfx in COLUMN_FINDING_PREFIXES if f.id.startswith(pfx)), None)
        if col is not None and col in removed:
            f.status, f.note = "addressed", f"column {col!r} removed by clean_dataset"
        elif dedup and f.id == "duplicates":
            f.status, f.note = "addressed", "; ".join(r for r in reports if "duplicates" in r or "dedupe" in r)
        elif col is None and removed and any(c in f.statement for c in removed) and f.source in ("analyze_plots", "check_leakage"):
            f.status, f.note = "addressed", f"columns {sorted(removed)} removed by clean_dataset"


TOOLS = [LoadDataset(), CleanDataset()]
_ = PH_EDA_UP
