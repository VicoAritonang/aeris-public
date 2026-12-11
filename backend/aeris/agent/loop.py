"""Agent run loop (docs/06 §2-3, ADR-0005)."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from typing import Any

from aeris.agent.context import ContextBuilder
from aeris.agent.critic import Critic
from aeris.agent.heuristic import Call, HeuristicPlanner
from aeris.agent.planner import LLMPlanner
from aeris.agent.search_tree import update_patience
from aeris.core.phases import missing_criteria
from aeris.core.state import RunState
from aeris.core.types import PHASE_ORDER, Phase, metric_direction
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.ids import new_id
from aeris.llm.adapter import BudgetExhausted, LLMClient, LLMUnavailable
from aeris.logging import get_logger
from aeris.services.context import AppContext, ProjectCtx
from aeris.tools.executor import Executor, ToolResult

log = get_logger("aeris.agent")

TERMINAL = {Phase.DONE, Phase.FAILED, Phase.CANCELLED}
PARALLEL_SAFE = {"train_candidate"}
# workspace panel the notebook opens when one of these tools finishes (the agent "driving" the UI, docs/21 §3)
TOOL_PANEL = {"profile_dataset": "data", "render_plots": "plots", "analyze_plots": "findings",
              "check_leakage": "findings", "create_pipeline": "pipeline", "preview_pipeline": "pipeline",
              "train_candidate": "leaderboard", "tune_candidate": "leaderboard", "build_ensemble": "leaderboard",
              "evaluate_holdout": "quality", "explain_model": "plots", "generate_report": "report"}
# leaving this phase (via advance_phase) passes through this assisted-mode gate; `selection` guards FINALIZE
GATE_ON_LEAVE = {Phase.UNDERSTAND: "framing", Phase.EDA: "data"}


class ApprovalBroker:
    def __init__(self):
        self._lock = threading.Lock()
        self._events: dict[str, threading.Event] = {}

    def create(self, app: AppContext, run_id: str, tool: str, inp: dict, rationale: str) -> str:
        aid = new_id("ap")
        with session_scope(app.db_path) as s:
            s.add(dbm.Approval(id=aid, run_id=run_id, tool=tool, input_json=inp, rationale=rationale))
        with self._lock:
            self._events[aid] = threading.Event()
        return aid

    def decide(self, app: AppContext, aid: str, decision: str, edited: dict | None, comment: str | None) -> bool:
        with session_scope(app.db_path) as s:
            row = s.get(dbm.Approval, aid)
            if row is None or row.status != "pending":
                return False
            row.status = {"approve": "approved", "reject": "rejected", "edit": "edited"}[decision]
            row.edited_input_json = edited
            row.comment = comment
            s.add(row)
        with self._lock:
            ev = self._events.get(aid)
        if ev:
            ev.set()
        return True

    def wait(self, app: AppContext, aid: str, stop: threading.Event) -> dbm.Approval:
        with self._lock:
            ev = self._events.get(aid) or threading.Event()
        while not ev.wait(0.3):
            if stop.is_set():
                break
            with session_scope(app.db_path) as s:  # also accept decisions written by another process (CLI --remote)
                row = s.get(dbm.Approval, aid)
                if row and row.status != "pending":
                    return row
        with session_scope(app.db_path) as s:
            return s.get(dbm.Approval, aid)  # type: ignore[return-value]


APPROVALS = ApprovalBroker()


class AgentRunner:
    def __init__(self, app: AppContext, project: ProjectCtx, state: RunState, task_hint: dict | None = None,
                 llm: LLMClient | None = None):
        self.app = app
        self.project = project
        self.st = state
        self.task_hint = task_hint or {}
        self.cancel_event = threading.Event()
        self.pause_event = threading.Event()
        self.thread: threading.Thread | None = None
        cfg = project.config
        self.cfg = cfg
        self.llm = llm if llm is not None else self._make_llm()
        self.executor = Executor(app, project, state, llm=self.llm, cancel_event=self.cancel_event)
        self.heuristic = HeuristicPlanner(project, state, self.task_hint, cfg.agent.max_parallel_calls)
        self.planner = LLMPlanner(self.llm, cfg.agent.max_parallel_calls) if self.llm else None
        self.critic = Critic(self.llm) if self.llm else None
        self.consecutive_planner_errors = 0
        self.t_start = time.time() - state.used.wall_minutes * 60
        self._panel: str | None = None

    # ------------------------------------------------------------------ llm wiring
    def _make_llm(self) -> LLMClient | None:
        from aeris.llm.providers import resolve_preset

        preset = resolve_preset(self.st.llm_preset or self.cfg.llm.preset or self.app.settings.llm_preset)
        if preset == "offline":
            return None
        routes = {k: v.model_dump() for k, v in self.cfg.llm.roles.items()}
        return LLMClient(routes=routes, preset=preset, cache_dir=self.app.workspace.llm_cache_dir,
                         cache_enabled=self.app.settings.llm_cache == "on", budget_check=self._budget_check,
                         on_call=self._on_llm_call, log_dir=self.project.run_dir(self.st.run_id) / "llm")

    def _budget_check(self, est_cost: float) -> None:
        if self.st.used.llm_usd + est_cost > self.st.budgets.max_llm_usd:
            raise BudgetExhausted(f"LLM budget ${self.st.budgets.max_llm_usd} would be exceeded")

    def _on_llm_call(self, info: dict) -> None:
        self.st.used.llm_usd += info["cost_usd"]
        self.st.prompt_versions[info["model"]] = info.get("prompt_version") or ""
        with session_scope(self.app.db_path) as s:
            s.add(dbm.LLMCall(id=new_id("lc"), run_id=self.st.run_id, role=info["role"], provider=info["provider"],
                              model=info["model"], tokens_in=info["tokens_in"], tokens_out=info["tokens_out"],
                              cost_usd=info["cost_usd"], latency_ms=info["latency_ms"], cache_hit=info["cache_hit"],
                              prompt_version=info.get("prompt_version")))
        self.app.bus.emit(self.st.run_id, "llm_call", {k: info[k] for k in ("role", "model", "tokens_in", "tokens_out",
                                                                           "cost_usd", "latency_ms", "cache_hit")})

    def emit(self, t: str, p: dict) -> None:
        self.app.bus.emit(self.st.run_id, t, p)

    def note(self, kind: str, text: str, actor: str = "system") -> None:
        self.executor.journal.append(self.st, actor=actor, kind=kind, text=text)  # type: ignore[arg-type]
        self.emit("agent_message", {"text": text, "kind": "thought_summary"})

    # ------------------------------------------------------------------ control
    def start(self) -> threading.Thread:
        self.thread = threading.Thread(target=self.run, daemon=True, name=f"agent-{self.st.run_id}")
        self.thread.start()
        return self.thread

    def cancel(self) -> None:
        self.cancel_event.set()

    def pause(self) -> None:
        self.pause_event.set()
        self.st.status = "paused"
        self.project.save_state(self.st)

    def resume(self) -> None:
        self.pause_event.clear()
        self.st.status = "running"
        self.project.save_state(self.st)

    def add_directive(self, text: str) -> None:
        self.st.user_directives.append(text)
        self.executor.journal.append(self.st, actor="user", kind="message", text=text)

    # ------------------------------------------------------------------ main loop
    def run(self) -> RunState:
        st = self.st
        st.status = "running"
        self.project.save_state(st)
        self.emit("budget", {"used": st.used.model_dump(), "limits": st.budgets.model_dump()})
        try:
            while st.phase not in TERMINAL:
                if self.cancel_event.is_set():
                    st.phase, st.status = Phase.CANCELLED, "cancelled"
                    break
                while self.pause_event.is_set() and not self.cancel_event.is_set():
                    time.sleep(0.3)
                st.used.wall_minutes = (time.time() - self.t_start) / 60
                self._check_budgets()
                if st.phase in (Phase.FINALIZE, Phase.REPORT):
                    self._autopilot()
                    continue
                st.step_count += 1
                if st.step_count > self.cfg.agent.max_steps:
                    self._force_finalize("max_steps reached")
                    continue
                calls, source = self._decide()
                if not calls:
                    self.note("decision", "planner returned no action; using heuristic step")
                    calls, source = self.heuristic.decide(), "heuristic"
                    if not calls:
                        self._force_finalize("no further actions")
                        continue
                best_node = st.node(st.best_trial_id) if st.best_trial_id else None
                prev_best = best_node.cv_mean if best_node else None
                phase_before = st.phase
                results = self._execute_calls(calls, source)
                self._drive_ui(results)
                if phase_before in (Phase.SEARCH, Phase.REFINE) and st.phase == phase_before and any(
                        r.tool in ("train_candidate", "tune_candidate", "build_ensemble") for r in results):
                    if update_patience(st, prev_best):
                        self._force_finalize(f"stopping rule: no improvement > min_delta for {st.budgets.patience} rounds"
                                             if st.target_score is None or st.used.rounds_without_improvement >= st.budgets.patience
                                             else "target score reached")
                failures = [r for r in results if not r.ok]
                self.consecutive_planner_errors = self.consecutive_planner_errors + 1 if failures and len(failures) == len(results) else 0
                if st.step_count % 10 == 0:
                    self._compact()
                self.project.save_state(st)
                self.emit("budget", {"used": st.used.model_dump(), "limits": st.budgets.model_dump()})
        except Exception as e:
            log.exception("agent loop crashed")
            st.phase, st.status, st.error = Phase.FAILED, "failed", f"{type(e).__name__}: {e}"
            self.note("error", f"run failed: {st.error}")
        finally:
            st.used.wall_minutes = (time.time() - self.t_start) / 60
            if st.phase == Phase.DONE:
                st.status = "done"
            self.project.save_state(st)
            with session_scope(self.app.db_path) as s:
                row = s.get(dbm.Run, st.run_id)
                if row:
                    row.ended_at = datetime.now(UTC)
                    row.error = st.error
                    s.add(row)
            self.emit("run_finished", {"status": st.status, "best_model_version_id": st.final_model_version_id})
        return st

    # ------------------------------------------------------------------ decisions
    def _decide(self) -> tuple[list[Call], str]:
        st = self.st
        use_llm = self.planner is not None and self.llm is not None and self.llm.available("planner") \
            and self.consecutive_planner_errors < 3
        if use_llm:
            ctx = ContextBuilder(self.project, st, self.executor.journal, self.cfg.agent.max_context_tokens)
            try:
                calls, meta = self.planner.decide(ctx, st)  # type: ignore[union-attr]
                if meta.get("text"):
                    self.emit("agent_message", {"text": str(meta["text"])[:800], "kind": "thought_summary"})
                return calls, "planner"
            except BudgetExhausted as e:
                self.note("decision", f"LLM budget exhausted ({e}); continuing with heuristic planner")
                if st.phase in (Phase.SEARCH, Phase.REFINE):
                    self._force_finalize("LLM budget exhausted")
                    return [], "heuristic"
                return self.heuristic.decide(), "heuristic"
            except (LLMUnavailable, Exception) as e:
                self.note("decision", f"LLM planner failed ({type(e).__name__}: {str(e)[:200]}); heuristic fallback")
                return self.heuristic.decide(), "heuristic"
        if self.consecutive_planner_errors >= 3:
            self.consecutive_planner_errors = 0
        return self.heuristic.decide(), "heuristic"

    def _execute_calls(self, calls: list[Call], source: str) -> list[ToolResult]:
        st = self.st
        actor = "planner" if source == "planner" else "system"
        out: list[ToolResult] = []
        # advance_phase goes last, alone, and through the critic
        adv = [c for c in calls if c.tool == "advance_phase"]
        rest = [c for c in calls if c.tool != "advance_phase"]
        approved: list[Call] = []
        for c in rest:
            c2 = self._approve(c) if st.mode == "copilot" else c
            if c2 is not None:
                approved.append(c2)
        if len(approved) > 1 and all(c.tool in PARALLEL_SAFE for c in approved):
            with ThreadPoolExecutor(max_workers=min(len(approved), self.cfg.agent.max_parallel_calls)) as pool:
                futs = [pool.submit(self.executor.execute, c.tool, c.input, actor, c.rationale) for c in approved]
                out = [f.result() for f in futs]
        else:
            for c in approved:
                if self.cancel_event.is_set():
                    break
                out.append(self.executor.execute(c.tool, c.input, actor, c.rationale))
        self._update_critic_requirements(approved, out)
        if (adv and not rest) or (adv and all(r.ok for r in out)):
            c = adv[0]
            if self._critic_allows(c):
                gate = GATE_ON_LEAVE.get(st.phase)
                if self._gated(gate) and not missing_criteria(st):
                    c2 = self._gate(gate, c)  # type: ignore[arg-type]
                else:
                    c2 = self._approve(c) if st.mode == "copilot" else c
                if c2 is not None:
                    out.append(self.executor.execute(c2.tool, c2.input, actor, c2.rationale))
        return out

    # ------------------------------------------------------------------ human review gates (assisted mode)
    def _gated(self, gate: str | None) -> bool:
        st = self.st
        return bool(gate) and st.mode == "assisted" and gate in self.cfg.agent.gates and gate not in st.gates_passed

    def _gate(self, gate: str, c: Call) -> Call | None:
        """Stop for a person's sign-off with the evidence a reviewer needs; returns the (possibly edited) call or
        None when the reviewer asks for changes (their comment becomes a directive)."""
        from aeris import standards

        st = self.st
        title, stage = standards.GATES[gate]
        checks = [ch.model_dump() for ch in standards.for_run(self.project, st)
                  if PHASE_ORDER.index(Phase(ch.stage)) <= PHASE_ORDER.index(Phase(stage))]
        aid = APPROVALS.create(self.app, st.run_id, c.tool, c.input, f"[gate:{gate}] {title}")
        st.status = "awaiting_approval"
        self.project.save_state(st)
        payload = {"approval_id": aid, "gate": gate, "title": title, "tool": c.tool, "input": c.input,
                   "rationale": c.rationale, "checks": checks, "phase": str(st.phase)}
        if gate == "selection":
            payload["candidates"] = self._top_candidates()
        self.emit("gate_opened", payload)
        self.emit("ui", {"action": "focus_gate", "gate": gate, "approval_id": aid})
        self.executor.journal.append(st, actor="system", kind="decision", text=f"Waiting for reviewer: {title}")
        row = APPROVALS.wait(self.app, aid, self.cancel_event)
        st.status = "running"
        if row is None or row.status == "pending":
            return None
        self.executor.journal.append(st, actor="user", kind="approval", tool=c.tool,
                                     text=f"{title}: {row.status}. {row.comment or ''}".strip())
        self.emit("gate_closed", {"approval_id": aid, "gate": gate, "decision": row.status, "comment": row.comment})
        if row.status == "rejected":
            st.user_directives.append(f"Reviewer did not sign off '{title}': {row.comment or 'no reason given'}. "
                                      "Address this before moving on.")
            return None
        st.gates_passed.append(gate)
        self.project.save_state(st)
        if row.status == "edited" and row.edited_input_json is not None:
            return Call(c.tool, row.edited_input_json, c.rationale + " (edited by reviewer)")
        return c

    def _top_candidates(self, n: int = 6) -> list[dict]:
        st = self.st
        d = metric_direction(st.task.primary_metric) if st.task else 1
        nodes = sorted(st.ok_nodes(), key=lambda x: -d * (x.cv_mean or 0))
        return [{"trial_id": x.trial_id, "family": x.family, "cv_mean": x.cv_mean, "cv_std": x.cv_std,
                 "operator": x.operator, "flags": x.flags, "is_best": x.trial_id == st.best_trial_id}
                for x in nodes[:n]]

    # ------------------------------------------------------------------ workspace
    def _drive_ui(self, results: list[ToolResult]) -> None:
        """Open the panel that shows what the agent just produced, so a person following along sees it."""
        for r in reversed(results):
            panel = TOOL_PANEL.get(r.tool)
            if r.ok and panel:
                if panel != self._panel:
                    self._panel = panel
                    self.emit("ui", {"action": "open_panel", "panel": panel, "call_id": r.call_id})
                return

    def _update_critic_requirements(self, calls: list[Call], results: list[ToolResult]) -> None:
        """A critic requirement is satisfied by a successful call of its tool; it expires on a phase change or after two
        failed attempts (e.g. the column it wants dropped is already gone), so it can never trap the planner in a loop."""
        st = self.st
        keep = []
        for req in st.critic_requirements:
            if req.get("phase") != str(st.phase):
                continue
            outcome = [r.ok for c, r in zip(calls, results, strict=False) if c.tool == req["tool"]]
            if any(outcome):
                continue
            if outcome:
                req["attempts"] = int(req.get("attempts", 0)) + 1
                if req["attempts"] >= 2:
                    self.note("review", f"critic requirement {req['tool']} dropped after 2 failed attempts "
                                        "(likely already satisfied)")
                    continue
            keep.append(req)
        st.critic_requirements = keep

    def _approve(self, c: Call) -> Call | None:
        st = self.st
        aid = APPROVALS.create(self.app, st.run_id, c.tool, c.input, c.rationale)
        st.status = "awaiting_approval"
        self.project.save_state(st)
        self.emit("tool_call_proposed", {"approval_id": aid, "tool": c.tool, "input": c.input, "rationale": c.rationale})
        row = APPROVALS.wait(self.app, aid, self.cancel_event)
        st.status = "running"
        if row is None or row.status in ("pending",):
            return None
        self.executor.journal.append(st, actor="user", kind="approval", tool=c.tool,
                                     text=f"{row.status}: {row.comment or ''}")
        if row.status == "rejected":
            st.user_directives.append(f"User rejected {c.tool}({json.dumps(c.input)[:200]}): {row.comment or 'no reason'}")
            return None
        if row.status == "edited" and row.edited_input_json is not None:
            return Call(c.tool, row.edited_input_json, c.rationale)
        return c

    def _critic_allows(self, c: Call) -> bool:
        st = self.st
        to = str(c.input.get("to", ""))
        if missing_criteria(st) and not (to == "FINALIZE" and st.ok_nodes()):
            return True  # executor will reject with the missing criteria hint
        if self.critic is None or not self.critic.available() or st.mode == "manual":
            return True
        if st.critic_blocks >= 2:
            self.note("review", f"critic blocked twice in {st.phase}; proceeding (recorded as a risk)")
            st.critic_blocks = 0
            return True
        ctx = ContextBuilder(self.project, st, self.executor.journal, self.cfg.agent.max_context_tokens)
        try:
            review, meta = self.critic.review(ctx, st, to, str(c.input.get("summary", "")))
        except Exception as e:
            self.note("review", f"critic unavailable ({type(e).__name__}); approving")
            return True
        txt = f"critic {review.verdict}: {review.summary} " + "; ".join(
            f"[{i.severity}] {i.description}" for i in review.issues)
        self.executor.journal.append(st, actor="critic", kind="review", text=txt[:2000])
        self.emit("critic_review", {"verdict": review.verdict, "issues": [i.model_dump() for i in review.issues],
                                    "summary": review.summary})
        actionable = [i for i in review.issues if i.required_action is not None and i.severity != "info"]
        if review.verdict == "approve" or not actionable:
            st.critic_blocks = 0
            if review.verdict != "approve":
                self.note("review", "critic objection without an actionable required_action: proceeding")
            return True
        st.critic_blocks += 1
        for i in review.issues:
            if i.severity in ("warn", "critical"):
                from aeris.core.state import Finding

                st.findings.append(Finding(id=f"critic_{st.journal_seq}_{len(st.findings)}", source="critic",
                                           statement=i.description, evidence=i.evidence, severity=i.severity))
                if i.required_action:
                    st.critic_requirements.append({"tool": i.required_action.tool, "phase": str(st.phase), "attempts": 0,
                                                   "input_json": i.required_action.input_json[:300],
                                                   "rationale": i.required_action.rationale[:300]})
        if review.verdict == "redirect" and st.phase in (Phase.SEARCH,):
            self.executor.execute("advance_phase", {"to": "REFINE", "summary": "critic redirect: " + review.summary[:200]},
                                  "critic", "critic redirect")
        return False

    # ------------------------------------------------------------------ budgets / finalize
    def _check_budgets(self) -> None:
        st = self.st
        b, u = st.budgets, st.used
        if st.phase in (Phase.FINALIZE, Phase.REPORT) or st.phase in TERMINAL:
            return
        reason = None
        if u.wall_minutes > b.max_wall_minutes:
            reason = f"wall time budget {b.max_wall_minutes} min exhausted"
        elif u.trials >= b.max_trials and st.phase in (Phase.BASELINE, Phase.SEARCH, Phase.REFINE):
            reason = f"trial budget {b.max_trials} exhausted"
        elif u.tool_errors >= b.max_tool_errors:
            reason = f"tool error budget {b.max_tool_errors} exhausted"
        elif u.llm_usd >= b.max_llm_usd and self.llm is not None:
            reason = f"LLM budget ${b.max_llm_usd} exhausted"
        if reason:
            if st.ok_nodes():
                self._force_finalize(reason)
            elif reason.startswith("LLM"):
                self.note("decision", reason + "; continuing with heuristic planner")
                self.llm = None
                self.planner = None
                self.critic = None
                self.executor.llm = None
            else:
                st.phase, st.status, st.error = Phase.FAILED, "failed", reason + " without any successful trial"

    def _force_finalize(self, reason: str) -> None:
        st = self.st
        if st.phase in (Phase.FINALIZE, Phase.REPORT) or st.phase in TERMINAL:
            return
        if not st.ok_nodes():
            st.phase, st.status, st.error = Phase.FAILED, "failed", f"{reason}; no successful trial"
            return
        prev = st.phase
        st.phase = Phase.FINALIZE
        st.phase_history.append({"from": str(prev), "to": "FINALIZE", "summary": reason})
        self.executor.journal.append(st, actor="system", kind="phase_change", text=f"{prev} -> FINALIZE: {reason}")
        self.emit("phase_changed", {"from": str(prev), "to": "FINALIZE", "summary": reason})

    def _sys(self, tool: str, inp: dict, why: str) -> ToolResult:
        return self.executor.execute(tool, inp, "system", why)

    def _autopilot(self) -> None:
        """FINALIZE/REPORT follow a fixed protocol (docs/08 §1)."""
        st = self.st
        task = st.task
        if st.phase == Phase.FINALIZE:
            if not st.final_model_version_id:
                c = Call("finalize_model", {"rationale": "selection rule: best stable CV, Occam among ties"}, "finalize")
                if self._gated("selection"):
                    c2 = self._gate("selection", c)
                    if c2 is None:
                        self._reopen_search()
                        return
                    c = c2
                r = self._sys(c.tool, c.input, c.rationale)
                if not r.ok:
                    st.phase, st.status, st.error = Phase.FAILED, "failed", f"finalize failed: {r.summary}"
                return
            supervised = task is not None and task.task_type != "clustering"
            if supervised and not st.holdout_opened:
                r = self._sys("evaluate_holdout", {}, "single-use holdout evaluation of the finalized model")
                if not r.ok:
                    st.holdout_opened = True
                else:
                    self.emit("ui", {"action": "open_panel", "panel": "quality", "call_id": r.call_id})
                return
            if supervised and not any(n.startswith("explained:") for n in st.notes):
                st.notes.append("explained:")
                mv = self.project.model_version(st.final_model_version_id)
                tr = self.project.trial(mv.trial_id)
                tid = tr.id
                if tr.family == "ensemble":
                    members = (tr.params_json or {}).get("members") or []
                    tid = max(members, key=lambda m: m.get("weight", 0))["trial_id"] if members else None
                if tid:
                    self._sys("explain_model", {"trial_id": tid, "method": "both"}, "global feature importance")
                    if task and task.task_type in ("binary", "multiclass"):
                        self._sys("diagnose_trial", {"trial_id": tid}, "diagnostics of the final model")
                return
            if not st.exported:
                r = self._sys("export_model", {}, "export joblib + ONNX (parity checked) + model card")
                if not r.ok:
                    st.exported = True
                return
            r = self._sys("advance_phase", {"to": "REPORT", "summary": "model finalized, evaluated and exported"},
                          "finalize protocol complete")
            if not r.ok:
                st.phase = Phase.REPORT
            return
        if st.phase == Phase.REPORT:
            if not st.report_artifact_id:
                r = self._sys("generate_report", {"format": "both"}, "final report")
                if not r.ok:
                    st.phase, st.status, st.error = Phase.FAILED, "failed", f"report failed: {r.summary}"
                else:
                    self.emit("ui", {"action": "open_panel", "panel": "report", "call_id": r.call_id})
                return
            self._sys("finish", {"summary": "run complete", "best_model_version_id": st.final_model_version_id},
                      "finish")
            if st.phase != Phase.DONE:
                st.phase, st.status = Phase.DONE, "done"

    def _reopen_search(self) -> None:
        """The reviewer rejected the model choice: go back to REFINE if budget is left, else ask again."""
        st = self.st
        b, u = st.budgets, st.used
        if u.trials < b.max_trials and u.wall_minutes < b.max_wall_minutes:
            st.phase = Phase.REFINE
            st.used.rounds_without_improvement = 0
            st.phase_history.append({"from": "FINALIZE", "to": "REFINE", "summary": "reviewer asked for more work"})
            self.executor.journal.append(st, actor="user", kind="phase_change",
                                         text="FINALIZE -> REFINE: reviewer asked for more work")
            self.emit("phase_changed", {"from": "FINALIZE", "to": "REFINE", "summary": "reviewer asked for more work"})
        else:
            self.note("decision", "no budget left for more search; pick a model in the selection gate")

    def _compact(self) -> None:
        if self.llm is None or not self.llm.available("summarizer"):
            return
        try:
            from aeris.llm.prompts import render

            txt, ver = render("summarizer_compact.md.j2", max_words=350)
            ctx = ContextBuilder(self.project, self.st, self.executor.journal)
            res = self.llm.call("summarizer", [{"role": "system", "content": txt},
                                               {"role": "user", "content": ctx.journal_tail(40)}],
                                run_id=self.st.run_id, purpose="compact", prompt_version=ver)
            if res.content:
                self.st.story_so_far = res.content[:3000]
        except Exception:
            pass


def runner_for(app: AppContext, run_id: str) -> AgentRunner | None:
    r: Any = app.agent_tasks.get(run_id)
    return r
