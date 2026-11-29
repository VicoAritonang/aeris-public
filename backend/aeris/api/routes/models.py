"""Models, deployments, jobs, artifacts (docs/11 §7-8)."""

from __future__ import annotations

import asyncio
import io
import json
import zipfile
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from sqlmodel import select

from aeris.api.deps import app_ctx
from aeris.core.types import AerisError, ErrorCode
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.services.context import AppContext
from aeris.storage.workspace import read_json

router = APIRouter(prefix="/api", tags=["models"])


def _mv(app: AppContext, mvid: str) -> dbm.ModelVersion:
    with session_scope(app.db_path) as s:
        row = s.get(dbm.ModelVersion, mvid)
    if row is None:
        raise AerisError(ErrorCode.UNKNOWN_ID, f"model version {mvid} not found")
    return row


def _mv_out(app: AppContext, row: dbm.ModelVersion) -> dict:
    out = row.model_dump(mode="json")
    mdir = Path((row.paths_json or {}).get("joblib", "")).parent
    if (mdir / "meta.json").exists():
        out["meta"] = read_json(mdir / "meta.json")
    if (mdir / "model_card.md").exists():
        out["model_card"] = (mdir / "model_card.md").read_text(encoding="utf-8")
    with session_scope(app.db_path) as s:
        t = s.get(dbm.Trial, row.trial_id)
    if t:
        out["trial"] = {"family": t.family, "params": t.params_json, "cv_mean": t.cv_mean, "cv_std": t.cv_std,
                        "primary_metric": t.primary_metric}
    return out


@router.get("/projects/{pid}/models")
def list_models(pid: str, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    with session_scope(app.db_path) as s:
        rows = s.exec(select(dbm.ModelVersion).where(dbm.ModelVersion.project_id == pc.id)
                      .order_by(dbm.ModelVersion.created_at.desc())).all()  # type: ignore[attr-defined]
    return [_mv_out(app, r) for r in rows]


@router.get("/models/{mvid}")
def get_model(mvid: str, app: AppContext = Depends(app_ctx)):
    return _mv_out(app, _mv(app, mvid))


class PromoteBody(BaseModel):
    stage: Literal["candidate", "production", "archived"]


@router.post("/models/{mvid}/promote")
def promote(mvid: str, body: PromoteBody, app: AppContext = Depends(app_ctx)):
    row = _mv(app, mvid)
    with session_scope(app.db_path) as s:
        if body.stage == "production":
            for other in s.exec(select(dbm.ModelVersion).where(dbm.ModelVersion.project_id == row.project_id,
                                                               dbm.ModelVersion.stage == "production")).all():
                other.stage = "archived"
                s.add(other)
        r = s.get(dbm.ModelVersion, mvid)
        assert r is not None
        r.stage = body.stage
        s.add(r)
    return {"ok": True, "stage": body.stage}


class PredictBody(BaseModel):
    instances: list[dict]
    return_proba: bool = True


_model_cache: dict[str, object] = {}


@router.post("/models/{mvid}/predict")
async def predict(mvid: str, body: PredictBody, app: AppContext = Depends(app_ctx)):
    row = _mv(app, mvid)
    if mvid not in _model_cache:
        _model_cache[mvid] = await asyncio.to_thread(joblib.load, (row.paths_json or {})["joblib"])
    model = _model_cache[mvid]
    sig = row.signature_json or {}
    feats = [f["name"] for f in sig.get("features", [])]
    df = pd.DataFrame(body.instances)
    for f in sig.get("features", []):
        if f["name"] not in df.columns:
            df[f["name"]] = np.nan
        elif f["dtype"] == "number":
            df[f["name"]] = pd.to_numeric(df[f["name"]], errors="coerce")
    df = df[feats]
    from aeris.eval.metrics import predict_outputs

    task = sig.get("task_type")
    classes: list = sig.get("classes") or []
    pred, proba = predict_outputs(model, df, str(task), len(classes) if classes else None)
    if task in ("binary", "multiclass"):
        thr = sig.get("threshold")
        if thr is not None and proba is not None and task == "binary":
            pos = classes.index(sig.get("positive_class")) if sig.get("positive_class") in classes else 1
            pred = np.where(proba[:, pos] >= thr, pos, 1 - pos)
        out = {"predictions": [classes[int(i)] for i in pred]}
        if body.return_proba and proba is not None:
            out["probabilities"] = np.round(proba, 6).tolist()
            out["classes"] = classes
        return out
    return {"predictions": [float(x) if task == "regression" else int(x) for x in np.asarray(pred).ravel()]}


@router.get("/models/{mvid}/download")
def download(mvid: str, format: str = "joblib", app: AppContext = Depends(app_ctx)):
    row = _mv(app, mvid)
    paths = row.paths_json or {}
    if format in ("joblib", "onnx", "model_card", "signature"):
        key = format
        if key not in paths:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"no {format} export", hint="run export_model")
        return FileResponse(paths[key], filename=Path(paths[key]).name)
    mdir = Path(paths["joblib"]).parent
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for p in mdir.rglob("*"):
            if p.is_file() and "member_" not in str(p):
                z.write(p, p.relative_to(mdir))
    buf.seek(0)
    return StreamingResponse(buf, media_type="application/zip",
                             headers={"Content-Disposition": f'attachment; filename="{mvid}.zip"'})


class DeployBody(BaseModel):
    target: Literal["local_process", "docker_build", "bundle_zip"] = "local_process"
    port: int | None = None
    runtime: Literal["auto", "onnx", "joblib"] = "auto"


@router.post("/models/{mvid}/deployments", status_code=201)
async def deploy(mvid: str, body: DeployBody, app: AppContext = Depends(app_ctx)):
    from aeris.tools.base import ToolContext
    from aeris.tools.finalize import DeployModelInput
    from aeris.tools.finalize import deploy as do_deploy

    row = _mv(app, mvid)
    pc = app.project(row.project_id)
    st = pc.load_state(row.run_id) if row.run_id else pc.manual_run()
    if body.target == "docker_build":
        from aeris.deploy.service import docker_available

        if not await asyncio.to_thread(docker_available):
            raise AerisError(ErrorCode.TOOL_DISABLED, "docker is not available", hint="start Docker Desktop or use bundle_zip")
    ctx = ToolContext(app=app, project=pc, state=st, actor="user")
    out = await asyncio.to_thread(do_deploy, ctx, DeployModelInput(model_version_id=mvid, **body.model_dump()))
    return out.model_dump()


def _dep(app: AppContext, did: str) -> dbm.Deployment:
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Deployment, did)
    if row is None:
        raise AerisError(ErrorCode.UNKNOWN_ID, f"deployment {did} not found")
    return row


def _dep_out(row: dbm.Deployment, logs: bool = False, drift: bool = False) -> dict:
    out = row.model_dump(mode="json")
    d = Path(row.path or "")
    if row.status == "running" and row.pid:
        import psutil

        if not psutil.pid_exists(row.pid):
            out["status"] = "stopped"
    if logs and (d / "server.log").exists():
        out["log_tail"] = (d / "server.log").read_text(encoding="utf-8", errors="replace")[-4000:]
    plog = d / "prediction_log.jsonl"
    out["n_logged_predictions"] = sum(1 for _ in plog.open(encoding="utf-8")) if plog.exists() else 0
    if drift and out["n_logged_predictions"] >= 20:
        out["drift"] = drift_for(row)
    return out


def drift_for(row: dbm.Deployment) -> dict:
    from aeris.deploy.drift import drift_report

    d = Path(row.path or "")
    base = json.loads((d / "app" / "model" / "drift_baseline.json").read_text(encoding="utf-8"))
    recs = [json.loads(line) for line in (d / "prediction_log.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    X = pd.DataFrame([r["features"] for r in recs])
    preds = np.asarray([r["prediction"] for r in recs])
    return drift_report(base, X, preds)


@router.get("/deployments")
def list_deployments(project_id: str | None = None, app: AppContext = Depends(app_ctx)):
    with session_scope(app.db_path) as s:
        q = select(dbm.Deployment)
        if project_id:
            q = q.where(dbm.Deployment.project_id == app.project(project_id).id)
        rows = s.exec(q.order_by(dbm.Deployment.created_at.desc())).all()  # type: ignore[attr-defined]
    return [_dep_out(r) for r in rows]


@router.get("/deployments/{did}")
def get_deployment(did: str, app: AppContext = Depends(app_ctx)):
    return _dep_out(_dep(app, did), logs=True, drift=True)


@router.post("/deployments/{did}/stop")
def stop_deployment(did: str, app: AppContext = Depends(app_ctx)):
    from aeris.deploy.service import stop_pid

    row = _dep(app, did)
    if row.pid:
        stop_pid(row.pid)
    with session_scope(app.db_path) as s:
        r = s.get(dbm.Deployment, did)
        assert r is not None
        r.status = "stopped"
        s.add(r)
    return {"ok": True}


@router.get("/jobs/{jid}")
def job_status(jid: str, app: AppContext = Depends(app_ctx)):
    return app.runner.status(jid)


@router.post("/jobs/{jid}/cancel")
def job_cancel(jid: str, app: AppContext = Depends(app_ctx)):
    return {"ok": app.runner.cancel(jid)}


@router.get("/artifacts/{arid}")
def artifact(arid: str, format: str | None = None, app: AppContext = Depends(app_ctx)):
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Artifact, arid)
    if row is None:
        raise AerisError(ErrorCode.UNKNOWN_ID, f"artifact {arid} not found")
    path = Path(row.path)
    app.workspace.ensure_inside(path)
    if format == "plotly":
        pj = (row.meta_json or {}).get("plotly_json_path")
        if not pj or not Path(pj).exists():
            raise AerisError(ErrorCode.UNKNOWN_ID, "no plotly spec for this artifact")
        return JSONResponse(json.loads(Path(pj).read_text(encoding="utf-8")))
    if format == "meta":
        return row.model_dump(mode="json")
    return FileResponse(path, media_type=row.mime)


@router.get("/projects/{pid}/artifacts")
def list_artifacts(pid: str, kind: str | None = None, run_id: str | None = None, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    with session_scope(app.db_path) as s:
        q = select(dbm.Artifact).where(dbm.Artifact.project_id == pc.id)
        if kind:
            q = q.where(dbm.Artifact.kind == kind)
        if run_id:
            q = q.where(dbm.Artifact.run_id == run_id)
        rows = s.exec(q.order_by(dbm.Artifact.created_at)).all()  # type: ignore[arg-type]
    return [r.model_dump(mode="json") for r in rows]
