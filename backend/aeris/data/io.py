"""Dataset ingestion and versioned storage (docs/04 §1)."""

from __future__ import annotations

import hashlib
import io
import ipaddress
import json
import re
import socket
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import polars as pl
from pydantic import BaseModel

from aeris.core.types import AerisError, ErrorCode

BUILTINS = ("iris", "wine", "breast_cancer", "diabetes", "california_housing", "penguins", "titanic")
BUILTIN_DIR = Path(__file__).parent / "builtin"


class CsvOptions(BaseModel):
    delimiter: str | None = None
    encoding: str | None = None
    decimal: str | None = None
    header_row: int | None = None
    na_values: list[str] | None = None
    sheet: str | None = None


def sanitize_name(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z]+", "_", str(name).strip()).strip("_").lower()
    if not s:
        s = "col"
    if s[0].isdigit():
        s = f"c_{s}"
    return s


def sanitize_columns(df: pl.DataFrame) -> tuple[pl.DataFrame, list[str]]:
    seen: dict[str, int] = {}
    new_names = []
    warnings = []
    for c in df.columns:
        s = sanitize_name(c)
        if s in seen:
            seen[s] += 1
            s = f"{s}_{seen[s]}"
        else:
            seen[s] = 0
        new_names.append(s)
        if s != c:
            warnings.append(f"renamed column {c!r} -> {s!r}")
    if new_names != list(df.columns):
        df = df.rename(dict(zip(df.columns, new_names, strict=True)))
    return df, warnings


def _from_pandas(pdf: pd.DataFrame) -> pl.DataFrame:
    return pl.from_pandas(pdf.reset_index(drop=True))


def load_builtin(name: str) -> pl.DataFrame:
    from sklearn import datasets as skd

    if name == "iris":
        b = skd.load_iris(as_frame=True)
        pdf = b.data.copy()
        pdf["species"] = np.asarray(b.target_names)[b.target.to_numpy()]
        return _from_pandas(pdf)
    if name == "wine":
        b = skd.load_wine(as_frame=True)
        pdf = b.data.copy()
        pdf["cultivar"] = np.asarray(b.target_names)[b.target.to_numpy()]
        return _from_pandas(pdf)
    if name == "breast_cancer":
        b = skd.load_breast_cancer(as_frame=True)
        pdf = b.data.copy()
        pdf["diagnosis"] = np.asarray(b.target_names)[b.target.to_numpy()]
        return _from_pandas(pdf)
    if name == "diabetes":
        b = skd.load_diabetes(as_frame=True, scaled=False)
        pdf = b.data.copy()
        pdf["progression"] = b.target
        return _from_pandas(pdf)
    if name == "california_housing":
        b = skd.fetch_california_housing(as_frame=True)
        pdf = b.data.copy()
        pdf["median_house_value"] = b.target
        return _from_pandas(pdf)
    if name in ("penguins", "titanic"):
        p = BUILTIN_DIR / f"{name}.csv"
        if not p.exists():
            raise AerisError(ErrorCode.UNKNOWN_ID, f"builtin dataset file missing: {p}")
        return pl.read_csv(p, infer_schema_length=10000, null_values=["", "NA", "NaN"])
    raise AerisError(ErrorCode.UNKNOWN_ID, f"unknown builtin dataset {name!r}", hint=f"valid: {list(BUILTINS)}")


def _sniff_encoding(raw: bytes) -> str:
    from charset_normalizer import from_bytes

    best = from_bytes(raw[:200_000]).best()
    return (best.encoding if best else "utf-8") or "utf-8"


def _sniff_delimiter(sample: str) -> str:
    import csv

    try:
        return csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        return ","


def read_file(path: Path, fmt: str = "auto", opts: CsvOptions | None = None) -> pl.DataFrame:
    opts = opts or CsvOptions()
    ext = path.suffix.lower()
    if fmt == "auto":
        fmt = {".csv": "csv", ".tsv": "csv", ".txt": "csv", ".parquet": "parquet", ".pq": "parquet",
               ".xlsx": "xlsx", ".xls": "xlsx", ".json": "json", ".ndjson": "json", ".jsonl": "json",
               ".feather": "feather", ".arrow": "feather"}.get(ext, "csv")
    try:
        if fmt == "csv":
            raw = path.read_bytes()
            enc = opts.encoding or _sniff_encoding(raw)
            text = raw.decode(enc, errors="replace")
            delim = opts.delimiter or ("\t" if ext == ".tsv" else _sniff_delimiter(text[:20000]))
            na = opts.na_values or ["", "NA", "N/A", "NaN", "nan", "null", "NULL", "None"]
            pdf = pd.read_csv(io.StringIO(text), sep=delim, na_values=na, keep_default_na=True,
                              decimal=opts.decimal or ".", header=opts.header_row if opts.header_row is not None else "infer")
            return _from_pandas(pdf)
        if fmt == "parquet":
            return pl.read_parquet(path)
        if fmt == "feather":
            return pl.read_ipc(path)
        if fmt == "xlsx":
            if opts.sheet:
                return pl.read_excel(path, sheet_name=opts.sheet)
            return pl.read_excel(path)
        if fmt == "json":
            if ext in (".ndjson", ".jsonl"):
                return pl.read_ndjson(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            return _from_pandas(pd.json_normalize(data))
    except AerisError:
        raise
    except Exception as e:
        raise AerisError(ErrorCode.SCHEMA_INVALID, f"could not read {path.name} as {fmt}: {e}",
                       hint="check format/csv_options (delimiter, encoding)") from e
    raise AerisError(ErrorCode.SCHEMA_INVALID, f"unsupported format {fmt}")


def _check_public_url(url: str) -> None:
    u = urlparse(url)
    if u.scheme != "https" or not u.hostname:
        raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "only https URLs are allowed")
    for info in socket.getaddrinfo(u.hostname, 443):
        ip = ipaddress.ip_address(info[4][0])
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "URL resolves to a private address (blocked)")


def download_url(url: str, dest_dir: Path, max_mb: int) -> Path:
    import httpx

    _check_public_url(url)
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = sanitize_name(Path(urlparse(url).path).stem or "download") + (Path(urlparse(url).path).suffix or ".csv")
    dest = dest_dir / name
    total = 0
    with httpx.stream("GET", url, timeout=60, follow_redirects=False) as r:
        r.raise_for_status()
        with dest.open("wb") as f:
            for chunk in r.iter_bytes():
                total += len(chunk)
                if total > max_mb * 1024 * 1024:
                    raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"download exceeds {max_mb} MB")
                f.write(chunk)
    return dest


def normalize_frame(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize dtypes for storage: categoricals -> strings, objects already handled by polars."""
    casts = []
    for c, dt in df.schema.items():
        if dt in (pl.Categorical, pl.Enum) or isinstance(dt, pl.Categorical | pl.Enum):
            casts.append(pl.col(c).cast(pl.String))
        elif dt == pl.Object:
            casts.append(pl.col(c).map_elements(str, return_dtype=pl.String))
    return df.with_columns(casts) if casts else df


def frame_sha256(df: pl.DataFrame) -> str:
    h = hashlib.sha256()
    h.update(json.dumps([(c, str(t)) for c, t in df.schema.items()]).encode())
    buf = io.BytesIO()
    df.write_ipc(buf, compression="uncompressed")
    h.update(buf.getvalue())
    return h.hexdigest()


class StoredDataset(BaseModel):
    path: str
    sha256: str
    n_rows: int
    n_cols: int
    schema_: list[dict]


def store_dataset(df: pl.DataFrame, dest_dir: Path) -> StoredDataset:
    dest_dir.mkdir(parents=True, exist_ok=True)
    df = normalize_frame(df)
    p = dest_dir / "data.parquet"
    df.write_parquet(p)
    sha = frame_sha256(df)
    schema = [{"name": c, "dtype": str(t)} for c, t in df.schema.items()]
    return StoredDataset(path=str(p), sha256=sha, n_rows=df.height, n_cols=df.width, schema_=schema)


def read_dataset(path: str | Path) -> pl.DataFrame:
    return pl.read_parquet(path)


def to_pandas(df: pl.DataFrame) -> pd.DataFrame:
    return df.to_pandas(use_pyarrow_extension_array=False)


SourceKind = Literal["file", "builtin", "url"]
