"""Non-learned, deterministic cleaning operations (docs/04 §4, docs/07 clean_dataset)."""

from __future__ import annotations

from typing import Literal

import polars as pl
from pydantic import BaseModel, ConfigDict

from aeris.core.types import AerisError, ErrorCode, closest_matches

CleanKind = Literal["drop_duplicates", "drop_columns", "rename_columns", "cast_types", "parse_datetime",
                    "strip_whitespace", "normalize_case", "replace_values", "drop_rows_where",
                    "drop_rows_missing_target", "clip_values_domain", "dedupe_near"]

# ops that are applied identically to inference data and therefore allowed after a split exists
INFERENCE_SAFE_OPS = {"cast_types", "strip_whitespace", "normalize_case", "replace_values", "parse_datetime"}


class ColumnDtype(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    dtype: Literal["int", "float", "category", "bool", "string", "datetime"]


class RowCondition(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str
    op: Literal["<", "<=", "==", "!=", ">=", ">", "isin", "isnull"]
    value: float | int | str | bool | list[str] | list[float] | None


class ValueMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    column: str | None  # None = all columns
    from_value: str | float | int | bool
    to_value: str | float | int | bool | None


class RenameMapping(BaseModel):
    model_config = ConfigDict(extra="forbid")
    old: str
    new: str


class CleanOp(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: CleanKind
    columns: list[str] | None = None
    keep: Literal["first", "last", "none"] | None = None
    dtype_map: list[ColumnDtype] | None = None
    condition: RowCondition | None = None
    mapping: list[ValueMapping] | None = None
    renames: list[RenameMapping] | None = None
    datetime_format: str | None = None
    case: Literal["lower", "upper", "title"] | None = None
    min_value: float | None = None
    max_value: float | None = None
    decimals: int | None = None


def _check_cols(df: pl.DataFrame, cols: list[str] | None) -> list[str]:
    cols = cols or []
    for c in cols:
        if c not in df.columns:
            close = closest_matches(c, df.columns)
            raise AerisError(ErrorCode.UNKNOWN_COLUMN, f"unknown column {c!r}",
                           hint=f"closest: {close}; valid columns: {df.columns[:50]}")
    return cols


def _string_cols(df: pl.DataFrame, cols: list[str] | None) -> list[str]:
    if cols:
        return _check_cols(df, cols)
    return [c for c, t in df.schema.items() if t == pl.String]


def apply_op(df: pl.DataFrame, op: CleanOp, target: str | None = None) -> tuple[pl.DataFrame, str]:
    k = op.kind
    if k == "drop_duplicates":
        subset = _check_cols(df, op.columns) or None
        keep = {"first": "first", "last": "last", "none": "none"}[op.keep or "first"]
        out = df.unique(subset=subset, keep=keep, maintain_order=True)  # type: ignore[arg-type]
        return out, f"drop_duplicates removed {df.height - out.height} rows"
    if k == "drop_columns":
        cols = _check_cols(df, op.columns)
        if target and target in cols:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "cannot drop the target column")
        return df.drop(cols), f"dropped columns {cols}"
    if k == "rename_columns":
        if not op.renames:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "rename_columns requires renames")
        _check_cols(df, [r.old for r in op.renames])
        return df.rename({r.old: r.new for r in op.renames}), f"renamed {len(op.renames)} columns"
    if k == "cast_types":
        if not op.dtype_map:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "cast_types requires dtype_map")
        exprs = []
        for m in op.dtype_map:
            _check_cols(df, [m.column])
            c = pl.col(m.column)
            exprs.append({
                "int": c.cast(pl.Float64, strict=False).round(0).cast(pl.Int64, strict=False),
                "float": c.cast(pl.Float64, strict=False),
                "category": c.cast(pl.String),
                "bool": c.cast(pl.Boolean, strict=False),
                "string": c.cast(pl.String),
                "datetime": c.cast(pl.String).str.to_datetime(strict=False),
            }[m.dtype])
        return df.with_columns(exprs), f"cast {[(m.column, m.dtype) for m in op.dtype_map]}"
    if k == "parse_datetime":
        cols = _check_cols(df, op.columns)
        exprs = [pl.col(c).cast(pl.String).str.to_datetime(format=op.datetime_format, strict=False) for c in cols]
        return df.with_columns(exprs), f"parsed datetime {cols}"
    if k == "strip_whitespace":
        cols = _string_cols(df, op.columns)
        return df.with_columns([pl.col(c).str.strip_chars() for c in cols]), f"stripped whitespace in {len(cols)} columns"
    if k == "normalize_case":
        cols = _string_cols(df, op.columns)
        fn = {"lower": lambda e: e.str.to_lowercase(), "upper": lambda e: e.str.to_uppercase(),
              "title": lambda e: e.str.to_titlecase()}[op.case or "lower"]
        return df.with_columns([fn(pl.col(c)) for c in cols]), f"normalized case ({op.case or 'lower'}) in {cols}"
    if k == "replace_values":
        if not op.mapping:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "replace_values requires mapping")
        out = df
        n_changed = 0
        for m in op.mapping:
            cols = _check_cols(df, [m.column]) if m.column else list(df.columns)
            for c in cols:
                col = out.get_column(c)
                if col.dtype == pl.String:
                    mask = col == str(m.from_value)
                else:
                    try:
                        mask = col == m.from_value
                    except Exception:
                        continue
                cnt = int(mask.fill_null(False).sum())
                if cnt == 0:
                    continue
                n_changed += cnt
                to = m.to_value
                out = out.with_columns(
                    pl.when(mask.fill_null(False)).then(pl.lit(to, dtype=col.dtype if to is not None else None))
                    .otherwise(pl.col(c)).alias(c))
            # columns that became numeric-like strings after sentinel removal: try numeric cast
        for c, t in out.schema.items():
            if t == pl.String:
                casted = out.get_column(c).cast(pl.Float64, strict=False)
                if casted.null_count() == out.get_column(c).null_count() and out.get_column(c).null_count() < out.height:
                    out = out.with_columns(casted.alias(c))
        return out, f"replaced {n_changed} values"
    if k == "drop_rows_where":
        if not op.condition:
            raise AerisError(ErrorCode.SCHEMA_INVALID, "drop_rows_where requires condition")
        cnd = op.condition
        _check_cols(df, [cnd.column])
        c = pl.col(cnd.column)
        expr = {
            "<": lambda: c < cnd.value, "<=": lambda: c <= cnd.value, "==": lambda: c == cnd.value,
            "!=": lambda: c != cnd.value, ">=": lambda: c >= cnd.value, ">": lambda: c > cnd.value,
            "isin": lambda: c.is_in(cnd.value if isinstance(cnd.value, list) else [cnd.value]),
            "isnull": lambda: c.is_null(),
        }[cnd.op]()
        out = df.filter(~expr.fill_null(False))
        return out, f"dropped {df.height - out.height} rows where {cnd.column} {cnd.op} {cnd.value}"
    if k == "drop_rows_missing_target":
        if not target:
            return df, "no target set"
        out = df.filter(pl.col(target).is_not_null())
        return out, f"dropped {df.height - out.height} rows with missing target"
    if k == "clip_values_domain":
        cols = _check_cols(df, op.columns)
        return (df.with_columns([pl.col(c).clip(op.min_value, op.max_value) for c in cols]),
                f"clipped {cols} to [{op.min_value}, {op.max_value}]")
    if k == "dedupe_near":
        cols = _check_cols(df, op.columns) or [c for c, t in df.schema.items() if t.is_numeric()]
        dec = op.decimals if op.decimals is not None else 2
        tmp = df.with_columns([pl.col(c).round(dec).alias(f"__r_{c}") for c in cols if df.schema[c].is_float()])
        key = [f"__r_{c}" if df.schema[c].is_float() else c for c in cols]
        out = tmp.unique(subset=key, keep="first", maintain_order=True).drop([x for x in key if x.startswith("__r_")])
        return out, f"dedupe_near removed {df.height - out.height} rows"
    raise AerisError(ErrorCode.SCHEMA_INVALID, f"unknown clean op {k}")


def apply_ops(df: pl.DataFrame, ops: list[CleanOp], target: str | None = None) -> tuple[pl.DataFrame, list[str]]:
    reports = []
    for op in ops:
        df, r = apply_op(df, op, target)
        reports.append(r)
    return df, reports
