"""Run service: create/start/pause/resume/cancel agent runs; used by API and CLI (docs/02 §2)."""

from __future__ import annotations

from typing import Any

from sqlmodel import select

from aeris.agent.loop import APPROVALS, AgentRunner
from aeris.core.journal import Journal
from aeris.core.state import Budgets, RunState
from aeris.core.types import AerisError, ErrorCode, Phase
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.ids import new_id
from aeris.services.context import AppContext, ProjectCtx
from aeris.tools.meta import BROKER


def create_run(app: AppContext, project: ProjectCtx, dataset_version_id: str | None, goal: str, mode: str = "auto",
               task: dict | None = None, budgets: dict | None = None, target_score: float | None = None,
               allow: dict | None = None, builtin: str | None = None, llm=None, start: bool = True,
               llm_preset: str | None = None) -> AgentRunner:
    cfg = project.config
    b = Budgets(**{**cfg.budgets.model_dump(), **(budgets or {})})
    al = {**cfg.allow.model_dump(), **(allow or {})}
    rid = new_id("rn")
    st = RunState(run_id=rid, project_id=project.id, mode=mode, goal=goal, budgets=b, target_score=target_score,  # type: ignore[arg-type]
                  allow=al, dataset_version_id=dataset_version_id, llm_preset=llm_preset)
    with session_scope(app.db_path) as s:
        s.add(dbm.Run(id=rid, project_id=project.id, mode=mode, status="created", phase=str(st.phase), goal_text=goal,
                      dataset_version_id=dataset_version_id or "", budgets_json=b.model_dump()))
    project.save_state(st)
    runner = AgentRunner(app, project, st, task_hint=task, llm=llm)
    app.agent_tasks[rid] = runner
    # UNDERSTAND bootstrap: dataset given by the user is loaded/attached by the system
    if builtin and not dataset_version_id:
        r = runner.executor.execute("load_dataset", {"source": "builtin", "path_or_name": builtin}, "system",
                                    "dataset provided by the user")
        if not r.ok:
            raise AerisError(r.error.code, r.error.message, r.error.hint)  # type: ignore[union-attr]
    elif dataset_version_id:
        project.dataset_row(dataset_version_id)
        st.original_dataset_version_id = dataset_version_id
    else:
        raise AerisError(ErrorCode.SCHEMA_INVALID, "a dataset is required", hint="pass dataset_version_id or builtin")
    if task and task.get("task_type") and (task.get("target") or task.get("task_type") == "clustering"):
        inp = {k: v for k, v in task.items() if v is not None}
        inp.setdefault("rationale", "task specified by the user")
        if inp.get("task_type") == "clustering":
            inp["target"] = None
            inp.setdefault("primary_metric", "silhouette")
        r = runner.executor.execute("set_task", inp, "user", "task specified by the user")
        if not r.ok:
            raise AerisError(r.error.code, r.error.message, r.error.hint)  # type: ignore[union-attr]
    project.save_state(st)
    if start:
        runner.start()
    return runner


def get_runner(app: AppContext, run_id: str) -> AgentRunner | None:
    return app.agent_tasks.get(run_id)


def find_run(app: AppContext, run_id: str) -> tuple[ProjectCtx, RunState]:
    with session_scope(app.db_path) as s:
        row = s.get(dbm.Run, run_id)
    if row is None:
        raise AerisError(ErrorCode.UNKNOWN_ID, f"run {run_id!r} not found")
    pc = app.project(row.project_id)
    r = app.agent_tasks.get(run_id)
    return pc, (r.st if r else pc.load_state(run_id))


def resume_run(app: AppContext, run_id: str, llm=None) -> AgentRunner:
    r = app.agent_tasks.get(run_id)
    if r and r.thread and r.thread.is_alive():
        r.resume()
        return r
    pc, st = find_run(app, run_id)
    if st.phase in (Phase.DONE, Phase.FAILED, Phase.CANCELLED):
        raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, f"run is {st.phase}")
    st.status = "running"
    runner = AgentRunner(app, pc, st, llm=llm)
    app.agent_tasks[run_id] = runner
    runner.start()
    return runner


def cancel_run(app: AppContext, run_id: str) -> None:
    r = app.agent_tasks.get(run_id)
    if r:
        r.cancel()
        return
    pc, st = find_run(app, run_id)
    if st.phase not in (Phase.DONE, Phase.FAILED):
        st.phase, st.status = Phase.CANCELLED, "cancelled"
        pc.save_state(st)


def post_message(app: AppContext, run_id: str, text: str) -> dict[str, Any]:
    """User directive / answer / question (docs/06 §11)."""
    r = app.agent_tasks.get(run_id)
    if BROKER.answer(run_id, None, text):
        return {"handled_as": "answer"}
    pc, st = find_run(app, run_id)
    if r:
        r.add_directive(text)
    else:
        st.user_directives.append(text)
        pc.save_state(st)
    reply = None
    if text.strip().endswith("?"):
        reply = answer_question(app, pc, st, text, r.llm if r else None)
        app.bus.emit(run_id, "agent_message", {"text": reply, "kind": "answer"})
    return {"handled_as": "directive", "reply": reply}


def answer_question(app: AppContext, pc: ProjectCtx, st: RunState, question: str, llm=None) -> str:
    j = Journal(pc.run_dir(st.run_id), st.run_id, pc.db_path)
    words = {w.lower().strip("?.,") for w in question.split() if len(w) > 3}
    rel = [e for e in j.entries() if any(w in (str(e.input) + str(e.rationale) + str(e.output_summary) + str(e.text)).lower()
                                         for w in words)][-15:]
    ctx = "\n".join(f"#{e.seq} [{e.phase}] {e.actor} {e.kind} {e.tool or ''}: {e.rationale or ''} "
                    f"{e.output_summary or e.text or ''}" for e in rel)
    if llm is not None and llm.available("summarizer"):
        try:
            from aeris.llm.prompts import data_block

            res = llm.call("summarizer", [
                {"role": "system", "content": "Answer the user's question about this AutoML run using only the journal "
                                              "excerpts. Be concise; cite step numbers (#n)."},
                {"role": "user", "content": f"Question: {question}\nJournal excerpts:\n{data_block(ctx)}"}],
                run_id=st.run_id, purpose="chat")
            if res.content:
                return res.content
        except Exception:
            pass
    return "Relevant journal entries:\n" + (ctx or "none found")


def decide_approval(app: AppContext, approval_id: str, decision: str, edited: dict | None, comment: str | None) -> bool:
    return APPROVALS.decide(app, approval_id, decision, edited, comment)


def pending_approvals(app: AppContext, run_id: str) -> list[dbm.Approval]:
    with session_scope(app.db_path) as s:
        return list(s.exec(select(dbm.Approval).where(dbm.Approval.run_id == run_id,
                                                      dbm.Approval.status == "pending")).all())
