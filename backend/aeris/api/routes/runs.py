"""Agent runs, approvals, messages, journal, search tree, reports (docs/11 §6)."""

from __future__ import annotations

import asyncio
from typing import Literal

from fastapi import APIRouter, Depends
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse
from pydantic import BaseModel
from sqlmodel import select

from aeris.api.deps import app_ctx
from aeris.core.journal import Journal
from aeris.core.types import AerisError, ErrorCode
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.services import runs as R
from aeris.services.context import AppContext
from aeris.tools.meta import BROKER

router = APIRouter(prefix="/api", tags=["runs"])


class RunCreate(BaseModel):
    dataset_version_id: str | None = None
    builtin: str | None = None
    goal: str
    mode: Literal["auto", "assisted", "copilot", "manual"] = "auto"
    task: dict | None = None
    budgets: dict | None = None
    target_score: float | None = None
    allow: dict | None = None
    llm_preset: Literal["auto", "default", "openai", "free", "jev", "mini", "offline"] | None = None


def _run_out(app: AppContext, row: dbm.Run) -> dict:
    out = row.model_dump(mode="json")
    try:
        pc = app.project(row.project_id)
        r = app.agent_tasks.get(row.id)
        st = r.st if r else pc.load_state(row.id)
        out.update({"phase": str(st.phase), "status": st.status, "used": st.used.model_dump(),
                    "budgets": st.budgets.model_dump(), "best_trial_id": st.best_trial_id,
                    "final_model_version_id": st.final_model_version_id, "task": st.task.model_dump(mode="json") if st.task else None,
                    "goal": st.goal, "mode": st.mode, "llm_preset": st.llm_preset, "holdout": st.holdout_report, "error": st.error,
                    "report_artifact_id": st.report_artifact_id, "alive": bool(r and r.thread and r.thread.is_alive()),
                    "pending_questions": BROKER.pending(row.id), "clustering": st.clustering_result,
                    "dataset_version_id": st.dataset_version_id, "split_id": st.split_id,
                    "current_pipeline_id": st.current_pipeline_id, "findings": [f.model_dump() for f in st.findings],
                    "phase_history": st.phase_history})
    except AerisError:
        pass
    return out


@router.post("/projects/{pid}/runs", status_code=201)
async def create_run(pid: str, body: RunCreate, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    runner = await asyncio.to_thread(R.create_run, app, pc, body.dataset_version_id, body.goal, body.mode, body.task,
                                     body.budgets, body.target_score, body.allow, body.builtin, None, True, body.llm_preset)
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Run, runner.st.run_id)
    return _run_out(app, row)  # type: ignore[arg-type]


@router.get("/projects/{pid}/runs")
def list_runs(pid: str, include_manual: bool = False, app: AppContext = Depends(app_ctx)):
    pc = app.project(pid)
    with session_scope(app.db_path) as s:
        rows = list(s.exec(select(dbm.Run).where(dbm.Run.project_id == pc.id).order_by(dbm.Run.started_at.desc())).all())  # type: ignore[attr-defined]
    return [_run_out(app, r) for r in rows if include_manual or r.mode != "manual"]


@router.get("/runs/{rid}")
def get_run(rid: str, app: AppContext = Depends(app_ctx)):
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Run, rid)
    if row is None:
        raise AerisError(ErrorCode.UNKNOWN_ID, f"run {rid} not found")
    return _run_out(app, row)


@router.get("/runs/{rid}/journal")
def get_journal(rid: str, after_seq: int = 0, app: AppContext = Depends(app_ctx)):
    pc, st = R.find_run(app, rid)
    j = Journal(pc.run_dir(rid), rid, pc.db_path)
    return [e.model_dump(mode="json") for e in j.entries(after_seq)]


@router.get("/runs/{rid}/state")
def get_state(rid: str, app: AppContext = Depends(app_ctx)):
    _pc, st = R.find_run(app, rid)
    return st.model_dump(mode="json")


@router.get("/runs/{rid}/tree")
def get_tree(rid: str, app: AppContext = Depends(app_ctx)):
    _pc, st = R.find_run(app, rid)
    nodes = [n.model_dump() for n in st.search_tree]
    edges = [{"source": n.parent_trial_id, "target": n.trial_id, "operator": n.operator}
             for n in st.search_tree if n.parent_trial_id]
    return {"nodes": nodes, "edges": edges, "best_trial_id": st.best_trial_id,
            "metric": st.task.primary_metric if st.task else None}


@router.post("/runs/{rid}/pause")
def pause(rid: str, app: AppContext = Depends(app_ctx)):
    r = R.get_runner(app, rid)
    if not r:
        raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "run is not active")
    r.pause()
    return {"status": "paused"}


@router.post("/runs/{rid}/resume")
def resume(rid: str, app: AppContext = Depends(app_ctx)):
    r = R.resume_run(app, rid)
    return {"status": r.st.status}


@router.post("/runs/{rid}/cancel")
def cancel(rid: str, app: AppContext = Depends(app_ctx)):
    R.cancel_run(app, rid)
    return {"status": "cancelling"}


class MessageBody(BaseModel):
    text: str


@router.post("/runs/{rid}/messages")
async def message(rid: str, body: MessageBody, app: AppContext = Depends(app_ctx)):
    return await asyncio.to_thread(R.post_message, app, rid, body.text)


@router.get("/runs/{rid}/approvals")
def approvals(rid: str, app: AppContext = Depends(app_ctx)):
    return [a.model_dump(mode="json") for a in R.pending_approvals(app, rid)]


class ApprovalBody(BaseModel):
    decision: Literal["approve", "reject", "edit"]
    edited_input: dict | None = None
    comment: str | None = None


@router.post("/runs/{rid}/approvals/{aid}")
def decide(rid: str, aid: str, body: ApprovalBody, app: AppContext = Depends(app_ctx)):
    if body.decision == "edit" and body.edited_input is not None:
        from aeris.tools.executor import clean_nulls
        from aeris.tools.registry import get_tool

        with session_scope(app.db_path) as s:
            row = s.get(dbm.Approval, aid)
        if row is None:
            raise AerisError(ErrorCode.UNKNOWN_ID, "approval not found")
        t = get_tool(row.tool)
        t.Input.model_validate(clean_nulls(t.Input, body.edited_input))  # re-validate edited input
    ok = R.decide_approval(app, aid, body.decision, body.edited_input, body.comment)
    if not ok:
        raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "approval not pending")
    return {"ok": True}


@router.get("/runs/{rid}/report")
def report(rid: str, format: str = "html", app: AppContext = Depends(app_ctx)):
    pc, _st = R.find_run(app, rid)
    p = pc.run_dir(rid) / ("report.html" if format == "html" else "report.md")
    if not p.exists():
        raise AerisError(ErrorCode.UNKNOWN_ID, "report not generated yet")
    if format == "html":
        return HTMLResponse(p.read_text(encoding="utf-8"))
    return PlainTextResponse(p.read_text(encoding="utf-8"), media_type="text/markdown")


@router.get("/runs/{rid}/report/download")
def report_download(rid: str, format: str = "html", app: AppContext = Depends(app_ctx)):
    pc, _st = R.find_run(app, rid)
    p = pc.run_dir(rid) / ("report.html" if format == "html" else "report.md")
    return FileResponse(p, filename=f"aeris_report_{rid}.{'html' if format == 'html' else 'md'}")


# ---------------------------------------------------------------- notebook (docs/21)
@router.get("/runs/{rid}/notebook")
def notebook(rid: str, app: AppContext = Depends(app_ctx)):
    from aeris import notebook as nb
    from aeris import standards

    pc, st = R.find_run(app, rid)
    entries = Journal(pc.run_dir(rid), rid, pc.db_path).entries()
    checks = standards.for_run(pc, st, entries)
    return {**nb.build(pc, st, entries), "standards": [c.model_dump() for c in checks],
            "standards_summary": standards.summary(checks), "gates": pc.config.agent.gates,
            "gates_passed": st.gates_passed}


@router.get("/runs/{rid}/standards")
def run_standards(rid: str, app: AppContext = Depends(app_ctx)):
    from aeris import standards

    pc, st = R.find_run(app, rid)
    checks = standards.for_run(pc, st)
    return {"checks": [c.model_dump() for c in checks], "summary": standards.summary(checks)}


@router.get("/runs/{rid}/cells/{call_id}/output")
def cell_output(rid: str, call_id: str, app: AppContext = Depends(app_ctx)):
    from aeris import notebook as nb

    pc, _st = R.find_run(app, rid)
    out = nb.full_output(pc, rid, call_id)
    if out is None:
        raise AerisError(ErrorCode.UNKNOWN_ID, f"no stored output for {call_id}")
    return out


class CellBody(BaseModel):
    tool: str
    input: dict = {}
    rationale: str | None = None


@router.post("/runs/{rid}/cells")
async def run_cell(rid: str, body: CellBody, app: AppContext = Depends(app_ctx)):
    from fastapi import HTTPException

    from aeris.api.deps import STATUS
    from aeris.api.routes.projects import _manual_llm

    pc, _st = R.find_run(app, rid)
    res = await asyncio.to_thread(R.run_cell, app, rid, body.tool, body.input, body.rationale or "run by a person",
                                  _manual_llm(app, pc))
    if not res.ok:
        raise HTTPException(status_code=STATUS.get(res.error.code, 400),  # type: ignore[union-attr]
                            detail={"error": res.error.model_dump(mode="json")})  # type: ignore[union-attr]
    return {"call_id": res.call_id, "summary": res.summary, "duration_s": round(res.duration_s, 3)}


class NoteBody(BaseModel):
    text: str


@router.post("/runs/{rid}/notes")
async def add_note(rid: str, body: NoteBody, app: AppContext = Depends(app_ctx)):
    if not body.text.strip():
        raise AerisError(ErrorCode.SCHEMA_INVALID, "empty note")
    return await asyncio.to_thread(R.add_note, app, rid, body.text.strip())


@router.get("/runs/{rid}/notebook.ipynb")
def notebook_ipynb(rid: str, app: AppContext = Depends(app_ctx)):
    from fastapi.responses import Response

    from aeris import notebook as nb

    pc, st = R.find_run(app, rid)
    data = nb.to_ipynb(pc, st, nb.build(pc, st))
    import json

    return Response(json.dumps(data, indent=1, default=str), media_type="application/x-ipynb+json",
                    headers={"Content-Disposition": f'attachment; filename="aeris_{rid}.ipynb"'})


@router.get("/runs/{rid}/llm-calls")
def llm_calls(rid: str, app: AppContext = Depends(app_ctx)):
    with session_scope(app.db_path) as s:
        rows = s.exec(select(dbm.LLMCall).where(dbm.LLMCall.run_id == rid)).all()
    return [r.model_dump(mode="json") for r in rows]
