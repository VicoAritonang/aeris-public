"""Projects, datasets, tools, pipelines, splits, trials, studies (docs/11 §2-5)."""

from __future__ import annotations

import asyncio
import io
import json
from pathlib import Path
from typing import Any

import polars as pl
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel
from sqlmodel import select

from aeris.api.deps import app_ctx
from aeris.config import ProjectConfig
from aeris.core.types import AerisError, ErrorCode
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.services.context import AppContext
from aeris.storage.workspace import read_json

router = APIRouter(prefix="/api", tags=["projects"])


class ProjectCreate(BaseModel):
    name: str
    description: str | None = None
    seed: int = 42


class ProjectPatch(BaseModel):
    name: str | None = None
    description: str | None = None
    config: dict | None = None


def _project_out(app: AppContext, pj: dbm.Project) -> dict:
    with session_scope(app.db_path) as s:
        n_ds = len(s.exec(select(dbm.DatasetVersion).where(dbm.DatasetVersion.project_id == pj.id)).all())
        runs = s.exec(select(dbm.Run).where(dbm.Run.project_id == pj.id)).all()
        prod = s.exec(select(dbm.ModelVersion).where(dbm.ModelVersion.project_id == pj.id,
                                                     dbm.ModelVersion.stage == "production")).first()
    return {**pj.model_dump(mode="json"), "n_datasets": n_ds, "n_runs": len([r for r in runs if r.mode != "manual"]),
            "production_model_version_id": prod.id if prod else None}


@router.get("/projects")
def list_projects(app: AppContext = Depends(app_ctx)):
    return [_project_out(app, p) for p in app.list_projects()]


@router.post("/projects", status_code=201)
def create_project(body: ProjectCreate, app: AppContext = Depends(app_ctx)):
    return _project_out(app, app.create_project(body.name, body.description, body.seed))


@router.get("/projects/{pid}")
def get_project(pid: str, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    return {**_project_out(app, pc.project), "config": pc.config.model_dump(mode="json")}


@router.patch("/projects/{pid}")
def patch_project(pid: str, body: ProjectPatch, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Project, pc.id)
        assert row is not None
        if body.name:
            row.name = body.name
        if body.description is not None:
            row.description = body.description
        s.add(row)
    if body.config is not None:
        cfg = ProjectConfig.model_validate({**pc.config.model_dump(), **body.config})
        cfg.save(pc.paths.config_path)
    return get_project(pid, app)


@router.delete("/projects/{pid}", status_code=204)
def delete_project(pid: str, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Project, pc.id)
        assert row is not None
        row.deleted = True
        s.add(row)
    app.workspace.trash(pc.project.slug)


# ---------------------------------------------------------------- datasets
def _executor(app: AppContext, pid: str):
    from aeris.tools.executor import Executor

    pc = app.project(pid)
    st = pc.manual_run()
    return Executor(app, pc, st, llm=_manual_llm(app, pc)), pc, st


def _manual_llm(app: AppContext, pc):
    from aeris.llm.adapter import LLMClient
    from aeris.llm.providers import resolve_preset

    preset = resolve_preset(pc.config.llm.preset or app.settings.llm_preset)
    if preset == "offline":
        return None
    return LLMClient(routes={k: v.model_dump() for k, v in pc.config.llm.roles.items()}, preset=preset,
                     cache_dir=app.workspace.llm_cache_dir)


def _ds_out(row: dbm.DatasetVersion) -> dict:
    return row.model_dump(mode="json")


@router.post("/projects/{pid}/datasets/upload", status_code=201)
async def upload_dataset(pid: str, file: UploadFile = File(...), name: str | None = Form(None),
                         format: str = Form("auto"), app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    safe = Path(file.filename or "upload.csv").name
    ext = Path(safe).suffix.lower()
    if ext not in (".csv", ".tsv", ".txt", ".parquet", ".pq", ".xlsx", ".xls", ".json", ".ndjson", ".jsonl", ".feather"):
        raise AerisError(ErrorCode.SCHEMA_INVALID, f"unsupported file type {ext}")
    from aeris.ids import new_id

    dest = pc.paths.uploads / f"{new_id('ar')}{ext}"
    limit = app.settings.max_upload_mb * 1024 * 1024
    size = 0
    with dest.open("wb") as f:
        while chunk := await file.read(1024 * 1024):
            size += len(chunk)
            if size > limit:
                f.close()
                dest.unlink(missing_ok=True)
                raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"file exceeds {app.settings.max_upload_mb} MB")
            f.write(chunk)
    if ext == ".parquet":
        if dest.read_bytes()[:4] != b"PAR1":
            dest.unlink(missing_ok=True)
            raise AerisError(ErrorCode.SCHEMA_INVALID, "not a parquet file")
    ex, _pc, _st = _executor(app, pid)
    r = await asyncio.to_thread(ex.execute, "load_dataset", {"source": "file", "path_or_name": str(dest), "format": format,
                                                             "name": name or Path(safe).stem}, "user", "upload")
    if not r.ok:
        raise AerisError(r.error.code, r.error.message, r.error.hint)  # type: ignore[union-attr]
    return _ds_out(pc.dataset_row(r.output["dataset_version_id"]))  # type: ignore[index]


class BuiltinBody(BaseModel):
    name: str


@router.post("/projects/{pid}/datasets/builtin", status_code=201)
async def builtin_dataset(pid: str, body: BuiltinBody, app: AppContext = Depends(app_ctx)):
    ex, pc, _st = _executor(app, pid)
    r = await asyncio.to_thread(ex.execute, "load_dataset", {"source": "builtin", "path_or_name": body.name}, "user", "builtin")
    if not r.ok:
        raise AerisError(r.error.code, r.error.message, r.error.hint)  # type: ignore[union-attr]
    return _ds_out(pc.dataset_row(r.output["dataset_version_id"]))  # type: ignore[index]


@router.get("/projects/{pid}/datasets")
def list_datasets(pid: str, app: AppContext = Depends(app_ctx)):
    return [_ds_out(d) for d in app.project(pid).list_datasets()]


@router.get("/projects/{pid}/datasets/{dsid}")
def get_dataset(pid: str, dsid: str, app: AppContext = Depends(app_ctx)):
    return _ds_out(app.project(pid).dataset_row(dsid))


@router.get("/projects/{pid}/datasets/{dsid}/rows")
def dataset_rows(pid: str, dsid: str, offset: int = 0, limit: int = 100, columns: str | None = None,
                 sort: str | None = None, desc: bool = False, app: AppContext = Depends(app_ctx)):
    df = app.project(pid).frame(dsid)
    if columns:
        df = df.select([c for c in columns.split(",") if c in df.columns])
    if sort and sort in df.columns:
        df = df.sort(sort, descending=desc, nulls_last=True)
    total = df.height
    page = df.slice(offset, min(limit, 1000))
    return {"total": total, "offset": offset, "columns": [{"name": c, "dtype": str(t)} for c, t in page.schema.items()],
            "rows": json.loads(page.write_json())}


@router.get("/projects/{pid}/datasets/{dsid}/profile")
def dataset_profile(pid: str, dsid: str, target: str | None = None, app: AppContext = Depends(app_ctx)):
    prof, aid = app.project(pid).profile(dsid, target)
    return {"artifact_id": aid, "profile": prof.model_dump(mode="json")}


@router.get("/projects/{pid}/datasets/{dsid}/download")
def dataset_download(pid: str, dsid: str, format: str = "csv", app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    row = pc.dataset_row(dsid)
    if format == "parquet":
        return FileResponse(row.path, filename=f"{row.name}_{dsid[-6:]}.parquet")
    buf = io.BytesIO()
    pc.frame(dsid).write_csv(buf)
    buf.seek(0)
    return StreamingResponse(buf, media_type="text/csv",
                             headers={"Content-Disposition": f'attachment; filename="{row.name}_{dsid[-6:]}.csv"'})


# ---------------------------------------------------------------- tools (manual / copilot edits)
@router.post("/projects/{pid}/tools/{tool_name}")
async def call_tool(pid: str, tool_name: str, body: dict[str, Any], run_id: str | None = None,
                    prefer: str | None = Header(None), app: AppContext = Depends(app_ctx)):
    """Manual tool call. With ?run_id= the tool runs in that (finished/paused) run's context, phases not enforced."""
    if run_id and not run_id.startswith("rn_manual"):
        from aeris.tools.executor import Executor

        r = app.agent_tasks.get(run_id)
        if r and r.thread and r.thread.is_alive():
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "run is active; use the agent chat or wait until it finishes")
        pc = app.project(pid)
        st = pc.load_state(run_id)
        mode = st.mode
        st.mode = "manual"
        ex = Executor(app, pc, st, llm=_manual_llm(app, pc))
        try:
            res = await asyncio.to_thread(ex.execute, tool_name, body, "user", body.get("rationale"))
        finally:
            st.mode = mode
            pc.save_state(st)
        if not res.ok:
            raise HTTPException(status_code=_status(res.error.code), detail={"error": res.error.model_dump(mode="json")})  # type: ignore[union-attr]
        return {"call_id": res.call_id, "summary": res.summary, "output": res.output, "run_id": run_id}
    ex, _pc, st = _executor(app, pid)
    if body.get("dataset_version_id") and not st.dataset_version_id:
        st.dataset_version_id = body["dataset_version_id"]
    r = await asyncio.to_thread(ex.execute, tool_name, body, "user", body.get("rationale"))
    if not r.ok:
        e = r.error
        raise HTTPException(status_code=_status(e.code), detail={"error": e.model_dump(mode="json")})  # type: ignore[union-attr]
    return {"call_id": r.call_id, "summary": r.summary, "output": r.output, "run_id": st.run_id,
            "duration_s": round(r.duration_s, 3)}


def _status(code) -> int:
    from aeris.api.deps import STATUS

    return STATUS.get(code, 400)


@router.get("/projects/{pid}/manual-session")
def manual_session(pid: str, app: AppContext = Depends(app_ctx)):
    st = app.project(pid).manual_run()
    return st.model_dump(mode="json")


# ---------------------------------------------------------------- pipelines / splits / trials / studies
@router.get("/projects/{pid}/pipelines")
def list_pipelines(pid: str, app: AppContext = Depends(app_ctx)):
    with session_scope(app.db_path) as s:
        rows = s.exec(select(dbm.Pipeline).where(dbm.Pipeline.project_id == app.project(pid).id)).all()
    return [r.model_dump(mode="json") for r in rows]


@router.get("/projects/{pid}/pipelines/{plid}")
def get_pipeline(pid: str, plid: str, version: int | None = None, app: AppContext = Depends(app_ctx)):
    return app.project(pid).pipeline(plid, version).model_dump(mode="json")


@router.get("/projects/{pid}/splits")
def list_splits(pid: str, app: AppContext = Depends(app_ctx)):
    with session_scope(app.db_path) as s:
        rows = s.exec(select(dbm.Split).where(dbm.Split.project_id == app.project(pid).id)).all()
    return [r.model_dump(mode="json") for r in rows]


@router.get("/projects/{pid}/splits/{spid}")
def get_split(pid: str, spid: str, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    row = pc.split_row(spid)
    meta = read_json(pc.paths.splits / spid / "meta.json")
    tr, folds = pc.split_train(spid)
    return {**row.model_dump(mode="json"), "warnings": meta.get("warnings"), "n_train": len(tr),
            "fold_sizes": [len(f[1]) for f in folds]}


@router.get("/projects/{pid}/trials")
def list_trials(pid: str, run_id: str | None = None, status: str | None = None, family: str | None = None,
                sort: str = "cv_desc", limit: int = 500, app: AppContext = Depends(app_ctx)):
    from aeris.core.types import metric_direction

    pc = app.project(pid)
    with session_scope(app.db_path) as s:
        q = select(dbm.Trial).where(dbm.Trial.project_id == pc.id)
        if run_id:
            q = q.where(dbm.Trial.run_id == run_id)
        if status:
            q = q.where(dbm.Trial.status == status)
        if family:
            q = q.where(dbm.Trial.family == family)
        rows = list(s.exec(q).all())
    if sort == "cv_desc":
        rows.sort(key=lambda r: (r.cv_mean is None, -(metric_direction(r.primary_metric or "accuracy") * (r.cv_mean or 0))))
    else:
        rows.sort(key=lambda r: r.created_at, reverse=True)
    return [r.model_dump(mode="json") for r in rows[:limit]]


@router.get("/projects/{pid}/trials/{trid}")
def get_trial(pid: str, trid: str, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    row = pc.trial(trid)
    spec = read_json(pc.paths.trials / trid / "spec.json") if (pc.paths.trials / trid / "spec.json").exists() else {}
    with session_scope(app.db_path) as s:
        arts = s.exec(select(dbm.Artifact).where(dbm.Artifact.project_id == pc.id, dbm.Artifact.kind == "plot")).all()
    plots = [a.model_dump(mode="json") for a in arts if (a.meta_json or {}).get("trial_id") == trid]
    pipeline_steps = []
    if row.pipeline_id:
        from aeris.prep.steps import PrepStep, step_summary

        pipeline_steps = [step_summary(PrepStep.model_validate(x)) for x in
                          pc.pipeline(row.pipeline_id, row.pipeline_version).steps_json or []]
    return {**row.model_dump(mode="json"), "spec": spec, "plots": plots, "pipeline_steps": pipeline_steps}


@router.get("/projects/{pid}/trials/{trid}/oof")
def trial_oof(pid: str, trid: str, app: AppContext = Depends(app_ctx)):
    p = app.project(pid).paths.trials / trid / "oof.parquet"
    if not p.exists():
        raise AerisError(ErrorCode.UNKNOWN_ID, "no OOF predictions")
    return json.loads(pl.read_parquet(p).head(5000).write_json())


class CompareBody(BaseModel):
    trial_ids: list[str]
    metric: str | None = None


@router.post("/projects/{pid}/trials/compare")
async def compare(pid: str, body: CompareBody, app: AppContext = Depends(app_ctx)):
    ex, _pc, st = _executor(app, pid)
    t0 = app.project(pid).trial(body.trial_ids[0])
    if t0.run_id and t0.run_id != st.run_id:
        from aeris.tools.executor import Executor

        pc = app.project(pid)
        st2 = pc.load_state(t0.run_id)
        ex = Executor(app, pc, st2)
    r = await asyncio.to_thread(ex.execute, "compare_trials", body.model_dump(exclude_none=True), "user", None)
    if not r.ok:
        raise AerisError(r.error.code, r.error.message, r.error.hint)  # type: ignore[union-attr]
    return r.output


@router.get("/projects/{pid}/studies/{stid}")
def get_study(pid: str, stid: str, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Study, stid)
    if row is None:
        raise AerisError(ErrorCode.UNKNOWN_ID, "study not found")
    summ = read_json(pc.paths.studies / stid / "summary.json") if (pc.paths.studies / stid / "summary.json").exists() else {}
    return {**row.model_dump(mode="json"), **summ}
