"""`aeris` command line interface (docs/13). Calls services in-process, or a server with --remote."""

from __future__ import annotations

import io
import json
import os
import sys
import time
import webbrowser
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

app = typer.Typer(help="Aeris - Autonomous Experimentation, Research, Inference & Science", no_args_is_help=True, pretty_exceptions_show_locals=False)
project_app = typer.Typer(help="Projects", no_args_is_help=True)
data_app = typer.Typer(help="Datasets", no_args_is_help=True)
run_app = typer.Typer(help="Manage agent runs (status/journal/cancel/resume/approve/chat)", no_args_is_help=True)
tool_app = typer.Typer(help="Call tools directly (manual mode)", no_args_is_help=True)
trials_app = typer.Typer(help="Trials", no_args_is_help=True)
model_app = typer.Typer(help="Model versions", no_args_is_help=True)
deploy_app = typer.Typer(help="Deployments", no_args_is_help=False, invoke_without_command=True)
export_app = typer.Typer(help="Exports", no_args_is_help=True)
app.add_typer(project_app, name="project")
app.add_typer(data_app, name="data")
app.add_typer(run_app, name="runs")
app.add_typer(tool_app, name="tool")
app.add_typer(trials_app, name="trials")
app.add_typer(model_app, name="model")
app.add_typer(deploy_app, name="deploy")
app.add_typer(export_app, name="export")

from aeris.cli.knowledge import knowledge_app  # noqa: E402

app.add_typer(knowledge_app, name="knowledge")

console = Console(highlight=False)
EXIT_USER, EXIT_FAILED, EXIT_BUDGET, EXIT_CANCEL = 1, 2, 3, 130
STATE: dict[str, Any] = {"json": False, "remote": None}


def _app():
    from aeris.services.context import get_app

    return get_app()


def out(obj: Any, human: str | None = None) -> None:
    if STATE["json"]:
        print(json.dumps(obj, default=str, indent=1))
    elif human is not None:
        console.print(human)
    else:
        console.print_json(json.dumps(obj, default=str))


def fail(msg: str, code: int = EXIT_USER, hint: str | None = None) -> None:
    console.print(f"[red]error:[/red] {msg}" + (f"\n[yellow]hint:[/yellow] {hint}" if hint else ""))
    raise typer.Exit(code)


def _remote(method: str, path: str, **kw) -> Any:
    import httpx

    base = STATE["remote"].rstrip("/")
    headers = {}
    if os.environ.get("AERIS_API_TOKEN"):
        headers["Authorization"] = f"Bearer {os.environ['AERIS_API_TOKEN']}"
    r = httpx.request(method, base + path, headers=headers, timeout=600, **kw)
    if r.status_code >= 400:
        try:
            e = r.json().get("error") or r.json().get("detail", {}).get("error") or r.json()
        except Exception:
            e = {"message": r.text}
        fail(str(e.get("message", e)), hint=e.get("hint") if isinstance(e, dict) else None)
    return r.json() if r.headers.get("content-type", "").startswith("application/json") else r.text


@app.callback()
def main(json_out: bool = typer.Option(False, "--json", help="machine-readable output"),
         remote: str | None = typer.Option(None, "--remote", help="use a running server, e.g. http://127.0.0.1:8765"),
         workspace: Path | None = typer.Option(None, "--workspace", envvar="AERIS_WORKSPACE")):
    STATE["json"] = json_out
    STATE["remote"] = remote
    if workspace:
        os.environ["AERIS_WORKSPACE"] = str(workspace)
        from aeris.config import reset_settings

        reset_settings()
    from aeris.logging import configure_logging

    configure_logging("WARNING")


# ------------------------------------------------------------------ init / serve / doctor
@app.command()
def init(directory: Path = typer.Argument(Path.home() / "aeris-workspace")):
    """Create a workspace (.aeris/, projects/)."""
    from aeris.storage.workspace import Workspace

    ws = Workspace(directory)
    ws.init()
    out({"workspace": str(ws.root)}, f"workspace initialized at [bold]{ws.root}[/bold]\n"
                                     f"set AERIS_WORKSPACE={ws.root} (or pass --workspace) to use it")


@app.command()
def serve(host: str = typer.Option("127.0.0.1"), port: int = typer.Option(8765), open_browser: bool = typer.Option(False, "--open"),
          reload: bool = typer.Option(False, "--reload")):
    """Start the API + web UI."""
    import uvicorn

    os.environ["AERIS_HOST"] = host
    os.environ["AERIS_PORT"] = str(port)
    if open_browser:
        import threading

        threading.Timer(1.5, lambda: webbrowser.open(f"http://{host}:{port}")).start()
    uvicorn.run("aeris.api.app:app", host=host, port=port, reload=reload, log_level="info", ws_ping_interval=20)


@app.command("serve-model", hidden=True)
def serve_model(service_dir: Path, port: int = typer.Option(8800), host: str = typer.Option("127.0.0.1")):
    """Run a generated model service (used by deploy_model in the desktop build, where `python -m` is unavailable)."""
    import uvicorn

    d = service_dir.resolve()
    sys.path.insert(0, str(d))
    os.chdir(d)
    uvicorn.run("app.main:app", host=host, port=port, log_level="info")


@app.command()
def doctor():
    """Check libraries, GPU, docker and LLM provider keys (pings providers; never prints keys)."""
    from importlib.metadata import version

    from aeris.deploy.service import docker_available
    from aeris.llm.adapter import LLMClient
    from aeris.llm.providers import PROVIDERS

    t = Table(title="Aeris doctor")
    t.add_column("check")
    t.add_column("status")
    t.add_column("detail")
    for p in ("scikit-learn", "lightgbm", "xgboost", "catboost", "torch", "optuna", "shap", "onnxruntime", "polars",
              "fastapi", "openai"):
        try:
            t.add_row(p, "[green]ok[/green]", version(p))
        except Exception:
            t.add_row(p, "[yellow]missing[/yellow]", "")
    from aeris.core import device

    dev = device.detect()
    fams = ", ".join(sorted(device.gpu_families(dev))) or "none"
    t.add_row("gpu", f"[green]{dev.backend}[/green]" if dev.gpu else "cpu",
              (f"{dev.name} ({dev.memory_gb} GB); " if dev.gpu else "") + f"AERIS_DEVICE={dev.setting}; GPU families: {fams}")
    try:
        from aeris.knowledge.store import get_kb

        ks = get_kb(_app().workspace.root).stats()
        t.add_row("knowledge", "[green]ok[/green]" if ks["cards"] else "[yellow]empty[/yellow]",
                  f"{ks['cards']} cards, {ks['concepts']} concepts, {ks['chunks']} passages, dense={ks['dense']}")
    except Exception as e:
        t.add_row("knowledge", "[yellow]error[/yellow]", str(e)[:80])
    t.add_row("docker", "[green]ok[/green]" if docker_available() else "[yellow]unavailable[/yellow]", "")
    from aeris.core import accel

    nat = accel.info()
    t.add_row("rust kernels", "[green]ok[/green]" if nat["available"] else "[yellow]numpy fallback[/yellow]",
              f"aeris_native {nat['version']}, {nat['threads']} threads" if nat["available"]
              else "uv sync --extra native (optional, ADR-0009)")
    cli = LLMClient()
    results = {}
    for k, p in PROVIDERS.items():
        if k in ("mock", "local"):
            continue
        if not p.configured:
            t.add_row(f"llm:{k}", "[yellow]no key[/yellow]", p.env_key or "")
            results[k] = False
            continue
        t0 = time.time()
        try:
            n = len(cli._client(k).models.list().data)
            t.add_row(f"llm:{k}", "[green]ok[/green]", f"{n} models, {int((time.time() - t0) * 1000)} ms")
            results[k] = True
        except Exception as e:
            t.add_row(f"llm:{k}", "[red]error[/red]", f"{type(e).__name__}: {str(e)[:80]}")
            results[k] = False
    t.add_row("workspace", "", str(_app().workspace.root))
    if STATE["json"]:
        out({"llm": results})
    else:
        console.print(t)


# ------------------------------------------------------------------ projects
@project_app.command("create")
def project_create(name: str, seed: int = typer.Option(42), description: str | None = None):
    if STATE["remote"]:
        return out(_remote("POST", "/api/projects", json={"name": name, "seed": seed, "description": description}))
    pj = _app().create_project(name, description, seed)
    out(pj.model_dump(mode="json"), f"created project [bold]{pj.slug}[/bold] ({pj.id})")


@project_app.command("list")
def project_list():
    rows = _remote("GET", "/api/projects") if STATE["remote"] else [p.model_dump(mode="json") for p in _app().list_projects()]
    if STATE["json"]:
        return out(rows)
    t = Table("slug", "id", "name", "created")
    for r in rows:
        t.add_row(r["slug"], r["id"], r["name"], str(r["created_at"])[:19])
    console.print(t)


@project_app.command("show")
def project_show(name: str):
    pc = _app().project(name)
    out({**pc.project.model_dump(mode="json"), "config": pc.config.model_dump(mode="json"), "path": str(pc.paths.root)})


# ------------------------------------------------------------------ data
def _manual_executor(project: str):
    from aeris.tools.executor import Executor

    pc = _app().project(project)
    st = pc.manual_run()
    from aeris.api.routes.projects import _manual_llm

    return Executor(_app(), pc, st, llm=_manual_llm(_app(), pc)), pc, st


def _exec(ex, tool: str, inp: dict) -> dict:
    r = ex.execute(tool, inp, "user", inp.get("rationale"))
    if not r.ok:
        fail(f"{r.error.code}: {r.error.message}", hint=r.error.hint)
    return r.output | {"_summary": r.summary}


@data_app.command("add")
def data_add(project: str, path: Path | None = typer.Argument(None), builtin: str | None = typer.Option(None, "--builtin"),
             name: str | None = typer.Option(None, "--name")):
    ex, pc, _ = _manual_executor(project)
    if builtin:
        res = _exec(ex, "load_dataset", {"source": "builtin", "path_or_name": builtin, "name": name})
    elif path:
        import shutil

        dest = pc.paths.uploads / Path(path).name
        shutil.copy2(path, dest)
        res = _exec(ex, "load_dataset", {"source": "file", "path_or_name": str(dest), "name": name or Path(path).stem})
    else:
        fail("give a PATH or --builtin NAME")
        return
    out(res, f"[green]{res['_summary']}[/green]")


@data_app.command("list")
def data_list(project: str):
    rows = _app().project(project).list_datasets()
    if STATE["json"]:
        return out([r.model_dump(mode="json") for r in rows])
    t = Table("id", "name", "rows", "cols", "parent", "created")
    for r in rows:
        t.add_row(r.id, r.name, str(r.n_rows), str(r.n_cols), r.parent_id or "", str(r.created_at)[:19])
    console.print(t)


@data_app.command("profile")
def data_profile(project: str, dsid: str, target: str | None = typer.Option(None, "--target"),
                 open_html: bool = typer.Option(False, "--open")):
    from aeris.data.profile import compact_profile

    pc = _app().project(project)
    prof, aid = pc.profile(dsid, target)
    cp = compact_profile(prof)
    if STATE["json"]:
        return out({"artifact_id": aid, "profile": prof.model_dump(mode="json")})
    t = Table("column", "type", "missing %", "unique", "stats")
    for c in cp["columns"]:
        stats = f"mean={c.get('mean')} std={c.get('std')} skew={c.get('skew')}" if "mean" in c else str(c.get("top", ""))[:60]
        t.add_row(c["name"], c["type"], str(c["missing_pct"]), str(c["unique"]), stats)
    console.print(t)
    console.print(f"rows={cp['n_rows']} duplicates={cp['duplicate_rows']} ordered={cp['ordering']['ordered']} "
                  f"suspected_ids={cp['suspected_ids']}")
    for w in cp["warnings"]:
        console.print(f"[yellow]warning:[/yellow] {w}")
    if open_html:
        webbrowser.open(str(Path(pc.artifact(aid).path)))


@data_app.command("plots")
def data_plots(project: str, dsid: str, kinds: str | None = typer.Option(None, "--kinds"),
               target: str | None = typer.Option(None, "--target")):
    ex, pc, st = _manual_executor(project)
    st.dataset_version_id = dsid
    res = _exec(ex, "render_plots", {"dataset_version_id": dsid, "kinds": kinds.split(",") if kinds else None,
                                     "target": target})
    out(res, "\n".join(f"{p['kind']}: {p['png_path']}" for p in res["plots"]))


# ------------------------------------------------------------------ runs
JOURNAL_STYLE = {"tool_call": "cyan", "review": "magenta", "phase_change": "bold blue", "decision": "yellow",
                 "error": "red", "approval": "green", "message": "white", "note": "white"}


def _print_entry(e) -> None:
    if e.kind == "tool_call":
        console.print(f"[dim]#{e.seq}[/dim] [{e.phase}] [cyan]{e.actor} → {e.tool}[/cyan]"
                      + (f" [dim]{(e.rationale or '')[:150]}[/dim]" if e.rationale else ""))
    elif e.kind == "tool_result":
        if e.ok:
            console.print(f"      [green]✓[/green] {(e.output_summary or '')[:260]}")
        else:
            er = e.error or {}
            console.print(f"      [red]✗ {er.get('code')}[/red] {str(er.get('message'))[:180]} [yellow]{str(er.get('hint') or '')[:160]}[/yellow]")
    else:
        style = JOURNAL_STYLE.get(e.kind, "white")
        console.print(f"[dim]#{e.seq}[/dim] [{e.phase}] [{style}]{e.actor} {e.kind}[/{style}]: {(e.text or '')[:400]}")


def _follow(runner) -> None:
    from aeris.core.types import Phase
    from aeris.services import runs as R
    from aeris.tools.meta import BROKER

    seen = 0
    j = runner.executor.journal
    while True:
        for e in j.entries(seen):
            _print_entry(e)
            seen = e.seq
        st = runner.st
        if runner.st.mode == "copilot":
            for a in R.pending_approvals(_app(), st.run_id):
                _interactive_approval(a)
        for q in BROKER.pending(st.run_id):
            ans = typer.prompt(f"agent asks: {q['question']} {q['options'] or ''}", default=(q["options"] or [""])[0])
            BROKER.answer(st.run_id, q["question_id"], ans)
        if not (runner.thread and runner.thread.is_alive()) and st.phase in (Phase.DONE, Phase.FAILED, Phase.CANCELLED):
            for e in j.entries(seen):
                _print_entry(e)
            break
        time.sleep(0.4)


def _interactive_approval(a) -> None:
    from aeris.services import runs as R

    console.print(f"\n[bold]Proposed:[/bold] {a.tool}\n[dim]{a.rationale}[/dim]")
    console.print_json(json.dumps(a.input_json))
    choice = typer.prompt("approve [a] / reject [r] / edit [e]", default="a")
    if choice.startswith("r"):
        R.decide_approval(_app(), a.id, "reject", None, typer.prompt("reason", default=""))
    elif choice.startswith("e"):
        import click

        edited = click.edit(json.dumps(a.input_json, indent=2), extension=".json")
        R.decide_approval(_app(), a.id, "edit", json.loads(edited) if edited else a.input_json, None)
    else:
        R.decide_approval(_app(), a.id, "approve", None, None)


def _summary(st) -> None:
    console.rule(f"run {st.run_id}: {st.phase} ({st.status})")
    console.print(f"trials={st.used.trials} llm=${st.used.llm_usd:.4f} wall={st.used.wall_minutes:.1f} min")
    if st.task:
        console.print(f"task: {st.task.task_type} target={st.task.target} metric={st.task.primary_metric}")
    if st.final_model_version_id:
        console.print(f"final model: [bold]{st.final_model_version_id}[/bold]")
    if st.holdout_report:
        h = st.holdout_report
        pm = st.task.primary_metric
        console.print(f"holdout {pm}: [bold]{h['scores'].get(pm)}[/bold] CI95={h['ci95'].get(pm)} gap_ok={h.get('gap_ok')}")
    if st.clustering_result:
        console.print(f"clustering: {st.clustering_result.get('reason')}")
    if st.report_artifact_id:
        console.print(f"report: {_app().project(st.project_id).run_dir(st.run_id) / 'report.html'}")
    if st.error:
        console.print(f"[red]{st.error}[/red]")


@app.command("run")
def run(project: str | None = typer.Argument(None), data: str | None = typer.Option(None, "--data"),
        builtin: str | None = typer.Option(None, "--builtin"), goal: str = typer.Option("", "--goal"),
        target: str | None = typer.Option(None, "--target"), task: str | None = typer.Option(None, "--task"),
        metric: str | None = typer.Option(None, "--metric"), n_clusters: int | None = typer.Option(None, "--n-clusters"),
        eval_label: str | None = typer.Option(None, "--eval-label"), mode: str = typer.Option("auto", "--mode"),
        max_usd: float | None = typer.Option(None, "--max-usd"), max_minutes: float | None = typer.Option(None, "--max-minutes"),
        max_trials: int | None = typer.Option(None, "--max-trials"), no_dl: bool = typer.Option(False, "--no-dl"),
        allow_tabpfn: bool = typer.Option(False, "--allow-tabpfn"), allow_python: bool = typer.Option(False, "--allow-python"),
        allow_jev: bool = typer.Option(False, "--allow-jev", help="Jev System-1 tools (send row values to OpenRouter)"),
        target_score: float | None = typer.Option(None, "--target-score"), config: Path | None = typer.Option(None, "--config"),
        follow: bool = typer.Option(True, "--follow/--no-follow"), preset: str | None = typer.Option(None, "--preset",
                                                                                                   help="auto|openai|jev|free|offline")):
    """Start an agent run: aeris run PROJECT --builtin iris --goal "predict the species"."""
    if not project:
        fail("PROJECT is required")
    from aeris.config import ProjectConfig
    from aeris.core.types import AerisError
    from aeris.services import runs as R

    a = _app()
    try:
        pc = a.project(project)
    except AerisError:
        pj = a.create_project(project)
        pc = a.project(pj.id)
        console.print(f"created project [bold]{pj.slug}[/bold]")
    if config:
        pc.config = ProjectConfig.load(config)
    if preset:
        pc.config.llm.preset = preset  # type: ignore[assignment]
    task_d = {k: v for k, v in {"target": target, "task_type": task, "primary_metric": metric, "n_clusters": n_clusters,
                                "evaluation_only_label": eval_label}.items() if v is not None} or None
    budgets = {k: v for k, v in {"max_llm_usd": max_usd, "max_wall_minutes": max_minutes,
                                 "max_trials": max_trials}.items() if v is not None}
    allow = {"deep_learning": not no_dl, "tabpfn": allow_tabpfn, "run_python": allow_python,
             "jev": allow_jev or pc.config.allow.jev}
    if STATE["remote"]:
        res = _remote("POST", f"/api/projects/{project}/runs", json={"dataset_version_id": data, "builtin": builtin,
                                                                     "goal": goal, "mode": mode, "task": task_d,
                                                                     "budgets": budgets, "allow": allow,
                                                                     "target_score": target_score})
        return out(res, f"started run {res['id']}")
    try:
        runner = R.create_run(a, pc, data, goal or "build the best model", mode, task_d, budgets, target_score, allow,
                              builtin, start=True, llm_preset=preset)
    except AerisError as e:
        fail(f"{e.code}: {e.message}", hint=e.hint)
        return
    console.print(f"run [bold]{runner.st.run_id}[/bold] started (mode={mode})")
    if not follow:
        runner.thread.join()  # type: ignore[union-attr]
    else:
        try:
            _follow(runner)
        except KeyboardInterrupt:
            runner.cancel()
            runner.thread.join(30)  # type: ignore[union-attr]
            raise typer.Exit(EXIT_CANCEL) from None
    st = runner.st
    if STATE["json"]:
        out(st.model_dump(mode="json"))
    else:
        _summary(st)
    a.shutdown()
    if st.status == "failed":
        raise typer.Exit(EXIT_BUDGET if "budget" in (st.error or "") else EXIT_FAILED)
    if st.status == "cancelled":
        raise typer.Exit(EXIT_CANCEL)


@run_app.command("status")
def run_status(run_id: str):
    if STATE["remote"]:
        return out(_remote("GET", f"/api/runs/{run_id}"))
    from aeris.services import runs as R

    _pc, st = R.find_run(_app(), run_id)
    if STATE["json"]:
        return out(st.model_dump(mode="json"))
    _summary(st)


@run_app.command("journal")
def run_journal(run_id: str, follow: bool = typer.Option(False, "--follow")):
    from aeris.core.journal import Journal
    from aeris.services import runs as R

    pc, st = R.find_run(_app(), run_id)
    j = Journal(pc.run_dir(run_id), run_id, pc.db_path)
    seen = 0
    while True:
        for e in j.entries(seen):
            if STATE["json"]:
                print(e.model_dump_json())
            else:
                _print_entry(e)
            seen = e.seq
        if not follow:
            break
        st = pc.load_state(run_id)
        if st.status in ("done", "failed", "cancelled"):
            break
        time.sleep(1)


@run_app.command("cancel")
def run_cancel(run_id: str):
    if STATE["remote"]:
        return out(_remote("POST", f"/api/runs/{run_id}/cancel"))
    from aeris.services import runs as R

    R.cancel_run(_app(), run_id)
    out({"ok": True}, "cancel requested")


@run_app.command("resume")
def run_resume(run_id: str, follow: bool = typer.Option(True, "--follow/--no-follow")):
    from aeris.services import runs as R

    r = R.resume_run(_app(), run_id)
    if follow:
        _follow(r)
    else:
        r.thread.join()  # type: ignore[union-attr]
    _summary(r.st)


@run_app.command("approve")
def run_approve(run_id: str, approval_id: str | None = typer.Argument(None), all_: bool = typer.Option(False, "--all")):
    if STATE["remote"]:
        items = _remote("GET", f"/api/runs/{run_id}/approvals")
        for a in items:
            if all_ or a["id"] == approval_id:
                _remote("POST", f"/api/runs/{run_id}/approvals/{a['id']}", json={"decision": "approve"})
        return out({"approved": len(items)})
    from aeris.services import runs as R

    for a in R.pending_approvals(_app(), run_id):
        if all_ or a.id == approval_id:
            R.decide_approval(_app(), a.id, "approve", None, None)
        elif approval_id is None:
            _interactive_approval(a)


@run_app.command("chat")
def run_chat(run_id: str, message: str):
    if STATE["remote"]:
        return out(_remote("POST", f"/api/runs/{run_id}/messages", json={"text": message}))
    from aeris.services import runs as R

    res = R.post_message(_app(), run_id, message)
    out(res, res.get("reply") or f"sent ({res['handled_as']})")


@app.command()
def replay(run_id: str, with_llm_cache: bool = typer.Option(False, "--with-llm-cache")):
    """Re-execute a run's tool calls in order without the LLM, in a new pseudo-run (docs/09 §3)."""
    from aeris.core.journal import Journal
    from aeris.core.state import RunState
    from aeris.ids import new_id
    from aeris.services import runs as R
    from aeris.tools.executor import Executor

    a = _app()
    pc, st = R.find_run(a, run_id)
    j = Journal(pc.run_dir(run_id), run_id, pc.db_path)
    entries = j.entries()
    results = {e.call_id: e for e in entries if e.kind == "tool_result"}
    rid = new_id("rn")
    st2 = RunState(run_id=rid, project_id=pc.id, mode="manual", goal=f"replay of {run_id}", budgets=st.budgets,
                   allow=st.allow)
    from aeris.db import models as dbm
    from aeris.db.session import session_scope

    with session_scope(a.db_path) as s:
        s.add(dbm.Run(id=rid, project_id=pc.id, mode="manual", status="running", phase="UNDERSTAND",
                      goal_text=st2.goal, dataset_version_id=""))
    ex = Executor(a, pc, st2)
    idmap: dict[str, str] = {}
    n_ok = n_same = 0
    for e in entries:
        if e.kind != "tool_call" or not e.tool or e.tool in ("advance_phase", "ask_user", "finish", "analyze_plots"):
            continue
        orig = results.get(e.call_id)
        if orig is None or not orig.ok:
            continue
        inp = json.loads(_remap(json.dumps(e.input or {}), idmap))
        r = ex.execute(e.tool, inp, "user", "replay")
        status = "[green]ok[/green]" if r.ok else f"[red]{r.error.code if r.error else 'error'}[/red]"
        if r.ok:
            n_ok += 1
            for k in ("dataset_version_id", "split_id", "pipeline_id", "trial_id", "model_version_id", "study_id"):
                ov = (orig.output or {}).get(k)
                nv = (r.output or {}).get(k)
                if isinstance(ov, str) and isinstance(nv, str):
                    idmap[ov] = nv
            same = _same_scores(orig.output, r.output)
            n_same += int(same)
            status += " [dim](identical scores)[/dim]" if same else ""
        console.print(f"{e.tool}: {status} {r.summary[:150]}")
    out({"replay_run_id": rid, "ok": n_ok, "identical": n_same}, f"replayed into {rid}: {n_ok} ok, {n_same} identical scores")
    _ = with_llm_cache


def _remap(s: str, idmap: dict[str, str]) -> str:
    for k, v in idmap.items():
        s = s.replace(k, v)
    return s


def _same_scores(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    if "cv_mean" in a and "cv_mean" in b:
        return a["cv_mean"] is not None and b["cv_mean"] is not None and abs(a["cv_mean"] - b["cv_mean"]) < 1e-9
    return False


# ------------------------------------------------------------------ tools
@tool_app.command("list")
def tool_list():
    from aeris.tools.registry import catalog

    cat = catalog()
    if STATE["json"]:
        return out(cat)
    t = Table("tool", "group", "phases", "description")
    for c in cat:
        t.add_row(c["name"], c["group"], ",".join(p[:4] for p in c["allowed_phases"]), c["description"][:90])
    console.print(t)


@tool_app.command("schema")
def tool_schema(tool_name: str):
    from aeris.tools.registry import get_tool

    out(get_tool(tool_name).Input.model_json_schema())


@tool_app.command("call")
def tool_call(project: str, tool_name: str, json_file: Path | None = typer.Option(None, "--json-file", "--input"),
              inline: str | None = typer.Option(None, "--data")):
    inp = json.loads(json_file.read_text(encoding="utf-8")) if json_file else json.loads(inline or "{}")
    if STATE["remote"]:
        return out(_remote("POST", f"/api/projects/{project}/tools/{tool_name}", json=inp))
    ex, _pc, _st = _manual_executor(project)
    res = _exec(ex, tool_name, inp)
    out(res, f"[green]{res['_summary']}[/green]")


# ------------------------------------------------------------------ trials / models
@trials_app.command("list")
def trials_list(project: str, run: str | None = typer.Option(None, "--run"), top: int = typer.Option(20, "--top")):
    from aeris.api.routes.projects import list_trials

    rows = list_trials(project, run_id=run, app=_app())[:top]
    if STATE["json"]:
        return out(rows)
    t = Table("trial", "family", "status", "metric", "cv mean", "cv std", "fit s", "flags")
    for r in rows:
        t.add_row(r["id"], r["family"], r["status"], r["primary_metric"] or "",
                  f"{r['cv_mean']:.4f}" if r["cv_mean"] is not None else "", f"{(r['cv_std'] or 0):.4f}",
                  f"{(r['fit_time_s'] or 0):.1f}", ",".join(r["flags_json"] or []))
    console.print(t)


@trials_app.command("compare")
def trials_compare(project: str, trial_ids: list[str]):
    from aeris.services.context import get_app
    from aeris.tools.executor import Executor

    a = get_app()
    pc = a.project(project)
    t0 = pc.trial(trial_ids[0])
    st = pc.load_state(t0.run_id) if t0.run_id else pc.manual_run()
    st_mode = st.mode
    st.mode = "manual"
    r = Executor(a, pc, st).execute("compare_trials", {"trial_ids": trial_ids}, "user")
    st.mode = st_mode
    if not r.ok:
        fail(r.error.message if r.error else "tool failed", hint=r.error.hint if r.error else None)
    out(r.output, r.summary)


@model_app.command("list")
def model_list(project: str):
    from aeris.api.routes.models import list_models

    rows = list_models(project, app=_app())
    if STATE["json"]:
        return out(rows)
    t = Table("model version", "trial", "family", "stage", "holdout", "created")
    for r in rows:
        h = (r.get("holdout_json") or {}).get("scores") or {}
        pm = (r.get("trial") or {}).get("primary_metric")
        t.add_row(r["id"], r["trial_id"], (r.get("trial") or {}).get("family", ""), r["stage"], str(h.get(pm, "")),
                  str(r["created_at"])[:19])
    console.print(t)


@model_app.command("show")
def model_show(mvid: str):
    from aeris.api.routes.models import get_model

    m = get_model(mvid, app=_app())
    if STATE["json"]:
        return out(m)
    console.print(m.get("model_card") or m)


@model_app.command("promote")
def model_promote(mvid: str, stage: str = typer.Option("production", "--stage")):
    from aeris.api.routes.models import PromoteBody, promote

    out(promote(mvid, PromoteBody(stage=stage), app=_app()))  # type: ignore[arg-type]


@model_app.command("export")
def model_export(mvid: str, fmt: str = typer.Option("onnx,joblib", "--format"), out_dir: Path = typer.Option(Path("."), "--out")):
    import shutil

    from aeris.api.routes.models import _mv

    row = _mv(_app(), mvid)
    out_dir.mkdir(parents=True, exist_ok=True)
    copied = []
    for f in fmt.split(","):
        p = (row.paths_json or {}).get(f.strip())
        if p:
            shutil.copy2(p, out_dir / Path(p).name)
            copied.append(str(out_dir / Path(p).name))
        else:
            console.print(f"[yellow]no {f} export for {mvid}[/yellow]")
    out({"files": copied}, "\n".join(copied))


@model_app.command("predict")
def model_predict(mvid: str, input_file: Path = typer.Option(..., "--input"), out_file: Path | None = typer.Option(None, "--out")):
    import pandas as pd

    from aeris.api.routes.models import PredictBody, predict

    df = pd.read_parquet(input_file) if input_file.suffix == ".parquet" else pd.read_csv(input_file)
    import asyncio

    res = asyncio.run(predict(mvid, PredictBody(instances=json.loads(df.to_json(orient="records")), return_proba=True),
                              app=_app()))
    df["prediction"] = res["predictions"]
    if out_file:
        df.to_csv(out_file, index=False)
        out({"rows": len(df), "out": str(out_file)}, f"wrote {len(df)} predictions to {out_file}")
    else:
        out(res)


# ------------------------------------------------------------------ deploy / monitor / report / export
@deploy_app.callback(invoke_without_command=True)
def deploy(ctx: typer.Context, mvid: str | None = typer.Argument(None),
           target: str = typer.Option("local_process", "--target"), port: int | None = typer.Option(None, "--port"),
           runtime: str = typer.Option("auto", "--runtime")):
    """aeris deploy MVID --target local_process|docker_build|bundle_zip"""
    if ctx.invoked_subcommand is not None:
        return
    if not mvid:
        fail("MVID required")
    import asyncio

    from aeris.api.routes.models import DeployBody
    from aeris.api.routes.models import deploy as do

    res = asyncio.run(do(mvid, DeployBody(target=target, port=port, runtime=runtime), app=_app()))  # type: ignore[arg-type]
    out(res, f"[green]{res['deployment_id']}[/green] {res['status']} {res.get('url') or res.get('image_tag') or res['path']}"
             + (f"\n{res['notes']}" if res.get("notes") else "")
             + ("\n(local process keeps running; stop with: aeris deploy stop " + res["deployment_id"] + ")"
                if target == "local_process" else ""))


@deploy_app.command("list")
def deploy_list():
    from aeris.api.routes.models import list_deployments

    rows = list_deployments(app=_app())
    if STATE["json"]:
        return out(rows)
    t = Table("deployment", "model", "target", "status", "url/tag", "predictions")
    for r in rows:
        t.add_row(r["id"], r["model_version_id"], r["target"], r["status"], r.get("url") or r.get("image_tag") or "",
                  str(r.get("n_logged_predictions", 0)))
    console.print(t)


@deploy_app.command("stop")
def deploy_stop(did: str):
    from aeris.api.routes.models import stop_deployment

    out(stop_deployment(did, app=_app()), "stopped")


@deploy_app.command("logs")
def deploy_logs(did: str):
    from aeris.api.routes.models import get_deployment

    d = get_deployment(did, app=_app())
    console.print(d.get("log_tail", ""))


@app.command()
def monitor(did: str):
    """Drift report for a deployment (PSI/KS/chi2 on logged predictions)."""
    from aeris.api.routes.models import _dep, drift_for

    row = _dep(_app(), did)
    try:
        rep = drift_for(row)
    except FileNotFoundError:
        fail("no predictions logged yet")
        return
    if STATE["json"]:
        return out(rep)
    t = Table("feature", "type", "PSI", "status", "missing rate (now/base)")
    for r in rep["features"]:
        color = {"ok": "green", "warn": "yellow", "alert": "red"}[r["status"]]
        t.add_row(r["feature"], r["type"], f"{r['psi']:.4f}", f"[{color}]{r['status']}[/{color}]",
                  f"{r['missing_rate']:.3f}/{r['missing_rate_baseline']:.3f}")
    console.print(t)
    console.print(f"n={rep['n_rows']} alerts={rep['alerts']} warnings={rep['warnings']} "
                  f"prediction_psi={rep.get('prediction_psi')}")


@app.command()
def report(run_id: str, fmt: str = typer.Option("html", "--format"), open_report: bool = typer.Option(False, "--open")):
    from aeris.services import runs as R

    pc, _st = R.find_run(_app(), run_id)
    p = pc.run_dir(run_id) / ("report.html" if fmt == "html" else "report.md")
    if not p.exists():
        fail("report not generated")
    if open_report:
        webbrowser.open(p.as_uri())
    out({"path": str(p)}, str(p))


@export_app.command("mlflow")
def export_mlflow(run_id: str, tracking_uri: str = typer.Option(..., "--tracking-uri")):
    try:
        import mlflow
    except ImportError:
        fail("mlflow is not installed", hint="uv sync --extra mlflow")
        return
    from aeris.services import runs as R

    pc, st = R.find_run(_app(), run_id)
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(f"aeris-{pc.project.slug}")
    n = 0
    for node in st.search_tree:
        tr = pc.trial(node.trial_id)
        with mlflow.start_run(run_name=f"{tr.family}-{tr.id[-6:]}"):
            mlflow.log_params({"family": tr.family, **{k: str(v)[:250] for k, v in (tr.params_json or {}).items()}})
            for m, v in (tr.cv_json or {}).items():
                if isinstance(v, dict) and v.get("mean") is not None:
                    mlflow.log_metric(f"cv_{m}", v["mean"])
            mlflow.set_tags({"aeris_run": run_id, "operator": tr.operator, "status": tr.status})
            n += 1
    out({"exported_trials": n}, f"exported {n} trials to {tracking_uri}")


@app.command()
def bench(datasets: str = typer.Option("iris,wine,breast_cancer,penguins,diabetes", "--datasets"),
          preset: str = typer.Option("offline", "--preset"), max_minutes: float = typer.Option(10, "--max-minutes")):
    """Agent quality benchmark over builtin datasets (docs/17 M5.5)."""
    from aeris.services import runs as R

    a = _app()
    goals = {"iris": "predict the species", "wine": "predict the cultivar", "breast_cancer": "predict the diagnosis",
             "penguins": "predict the species", "diabetes": "predict disease progression",
             "california_housing": "predict the median house value", "titanic": "predict survived"}
    rows = []
    for ds in datasets.split(","):
        pj = a.create_project(f"bench-{ds}")
        pc = a.project(pj.id)
        pc.config.llm.preset = preset  # type: ignore[assignment]
        t0 = time.time()
        r = R.create_run(a, pc, None, goals.get(ds, "build the best model"), builtin=ds,
                         budgets={"max_wall_minutes": max_minutes}, start=False)
        st = r.run()
        h = (st.holdout_report or {}).get("scores", {})
        pm = st.task.primary_metric if st.task else None
        rows.append({"dataset": ds, "status": st.status, "metric": pm, "holdout": h.get(pm),
                     "cv_best": getattr(st.node(st.best_trial_id) if st.best_trial_id else None, "cv_mean", None),
                     "trials": st.used.trials, "minutes": round((time.time() - t0) / 60, 2), "llm_usd": round(st.used.llm_usd, 4)})
        console.print(rows[-1])
    if STATE["json"]:
        out(rows)
    else:
        t = Table(*rows[0].keys())
        for r in rows:
            t.add_row(*[str(v) for v in r.values()])
        console.print(t)
    a.shutdown()


def run_cli() -> None:
    if sys.platform == "win32":
        import multiprocessing

        multiprocessing.freeze_support()
        # piped or redirected output falls back to the ANSI code page, which can't encode the arrows and ticks we print
        for stream in (sys.stdout, sys.stderr):
            if isinstance(stream, io.TextIOWrapper) and (stream.encoding or "").lower() != "utf-8":
                stream.reconfigure(encoding="utf-8", errors="replace")
    app()


if __name__ == "__main__":
    run_cli()
