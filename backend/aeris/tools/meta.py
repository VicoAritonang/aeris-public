"""Meta tools (docs/07 §9): ask_user, write_note, advance_phase, finish, run_python."""

from __future__ import annotations

import threading
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aeris.core.phases import ALLOWED_TRANSITIONS, missing_criteria
from aeris.core.types import ALL_WORK_PHASES, PHASE_ORDER, AerisError, ErrorCode, Phase
from aeris.ids import new_id
from aeris.tools.base import Tool, ToolContext


class QuestionBroker:
    """Pending user questions per run; answered via API/CLI."""

    def __init__(self):
        self._lock = threading.Lock()
        self._pending: dict[str, dict] = {}

    def ask(self, run_id: str, question: str, options: list[str] | None, timeout_s: float,
            cancel: threading.Event | None = None) -> tuple[str | None, str]:
        qid = new_id("ev")
        ev = threading.Event()
        with self._lock:
            self._pending[qid] = {"run_id": run_id, "question": question, "options": options, "event": ev,
                                  "answer": None}
        waited = 0.0
        while waited < timeout_s:
            if ev.wait(0.25):
                break
            waited += 0.25
            if cancel is not None and cancel.is_set():
                break
        with self._lock:
            item = self._pending.pop(qid, {})
        return item.get("answer"), qid

    def pending(self, run_id: str) -> list[dict]:
        with self._lock:
            return [{"question_id": k, "question": v["question"], "options": v["options"]}
                    for k, v in self._pending.items() if v["run_id"] == run_id]

    def answer(self, run_id: str, qid: str | None, text: str) -> bool:
        with self._lock:
            items = [(k, v) for k, v in self._pending.items() if v["run_id"] == run_id and (qid is None or k == qid)]
            if not items:
                return False
            k, v = items[0]
            v["answer"] = text
            v["event"].set()
            return True


BROKER = QuestionBroker()


class AskUserInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    options: list[str] | None = None
    blocking: bool = False


class AskUserOutput(BaseModel):
    answer: str | None
    answered_by: Literal["user", "default", "timeout"]


class AskUser(Tool):
    name = "ask_user"
    group = "meta"
    description = ("Ask the user a question (ambiguous target/metric, PII, business costs, suspected leakage). In auto "
                   "mode a non-blocking question falls back to the first option after a timeout.")
    Input = AskUserInput
    Output = AskUserOutput

    def run(self, inp: AskUserInput, ctx: ToolContext) -> AskUserOutput:
        cfg = ctx.project.config.agent
        timeout = cfg.ask_timeout_s if (inp.blocking or ctx.state.mode != "auto") else min(cfg.ask_timeout_s, 30)
        if ctx.state.mode == "auto" and not inp.blocking and getattr(ctx.app, "non_interactive", False):
            timeout = 0
        ctx.emit("agent_message", {"text": inp.question, "kind": "question", "options": inp.options})
        ans, _ = (None, "") if timeout <= 0 else BROKER.ask(ctx.run_id, inp.question, inp.options, timeout,
                                                             ctx.cancel_event)
        if ans is not None:
            return AskUserOutput(answer=ans, answered_by="user")
        if inp.options:
            return AskUserOutput(answer=inp.options[0], answered_by="default")
        return AskUserOutput(answer=None, answered_by="timeout")

    def summarize(self, out: AskUserOutput) -> str:
        return f"{out.answered_by}: {out.answer}"


class WriteNoteInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str
    finding_id: str | None = Field(None, description="optionally mark a finding as addressed/dismissed")
    finding_status: Literal["addressed", "dismissed"] | None = None


class WriteNoteOutput(BaseModel):
    ok: bool


class WriteNote(Tool):
    name = "write_note"
    group = "meta"
    description = ("Record an insight in the journal/report; optionally mark a finding addressed/dismissed with the "
                   "reason (every critical finding must be addressed or justified before leaving PREPARE).")
    Input = WriteNoteInput
    Output = WriteNoteOutput

    def run(self, inp: WriteNoteInput, ctx: ToolContext) -> WriteNoteOutput:
        ctx.state.notes.append(inp.text)
        if inp.finding_id:
            f = next((f for f in ctx.state.findings if f.id == inp.finding_id), None)
            if f is None:
                raise AerisError(ErrorCode.UNKNOWN_ID, f"unknown finding {inp.finding_id}",
                               hint=f"open findings: {[x.id for x in ctx.state.findings if x.status == 'open'][:20]}")
            f.status = inp.finding_status or "addressed"
            f.note = inp.text
        return WriteNoteOutput(ok=True)

    def summarize(self, out: WriteNoteOutput) -> str:
        return "noted"


class AdvancePhaseInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    to: Phase
    summary: str
    evidence_trial_ids: list[str] = Field(default_factory=list)


class AdvancePhaseOutput(BaseModel):
    from_phase: str
    to_phase: str
    missing_criteria: list[str]


class AdvancePhase(Tool):
    name = "advance_phase"
    group = "meta"
    description = ("Move to another phase once the current phase's exit criteria are met (the critic reviews the "
                   "transition). Typical order: UNDERSTAND→EDA→PREPARE→BASELINE→SEARCH(→REFINE)→FINALIZE→REPORT.")
    Input = AdvancePhaseInput
    Output = AdvancePhaseOutput
    side_effects = "state"

    def validate(self, inp: AdvancePhaseInput, ctx: ToolContext) -> None:
        st = ctx.state
        if st.mode == "manual":
            return
        if inp.to not in ALLOWED_TRANSITIONS.get(st.phase, set()):
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, f"cannot go from {st.phase} to {inp.to}",
                           hint=f"allowed: {sorted(ALLOWED_TRANSITIONS.get(st.phase, set()))}")
        forward = PHASE_ORDER.index(inp.to) > PHASE_ORDER.index(st.phase)
        miss = missing_criteria(st)
        if forward and miss and not (st.phase in (Phase.BASELINE, Phase.SEARCH, Phase.REFINE) and inp.to == Phase.FINALIZE
                                     and st.ok_nodes()):
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, f"exit criteria for {st.phase} not met",
                           hint=f"still required: {miss}")

    def run(self, inp: AdvancePhaseInput, ctx: ToolContext) -> AdvancePhaseOutput:
        st = ctx.state
        prev = st.phase
        st.phase = inp.to
        st.phase_history.append({"from": str(prev), "to": str(inp.to), "summary": inp.summary})
        if inp.to in (Phase.SEARCH, Phase.REFINE):
            st.used.rounds_without_improvement = 0
        ctx.emit("phase_changed", {"from": str(prev), "to": str(inp.to), "summary": inp.summary})
        return AdvancePhaseOutput(from_phase=str(prev), to_phase=str(inp.to), missing_criteria=missing_criteria(st))

    def summarize(self, out: AdvancePhaseOutput) -> str:
        return f"{out.from_phase} -> {out.to_phase}"


class FinishInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    summary: str
    best_model_version_id: str | None = None


class FinishOutput(BaseModel):
    status: str


class Finish(Tool):
    name = "finish"
    group = "meta"
    description = "End the run after the report is generated."
    Input = FinishInput
    Output = FinishOutput
    allowed_phases = {Phase.FINALIZE, Phase.REPORT}
    side_effects = "state"

    def validate(self, inp: FinishInput, ctx: ToolContext) -> None:
        if ctx.state.mode != "manual" and not ctx.state.report_artifact_id:
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "report not generated", hint="call generate_report first")

    def run(self, inp: FinishInput, ctx: ToolContext) -> FinishOutput:
        ctx.state.notes.append(f"finish: {inp.summary}")
        ctx.state.phase = Phase.DONE
        ctx.state.status = "done"
        return FinishOutput(status="done")


class RunPythonInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: str = Field(description="Python code; `df`/`inputs` are pandas DataFrames; assign the result to `output`")
    inputs: list[str] = Field(default_factory=list, description="dataset version ids (default: current)")
    expected_outputs: Literal["dataset", "artifact"] = "dataset"
    rationale: str


class RunPythonOutput(BaseModel):
    ok: bool
    dataset_version_id: str | None
    stdout: str
    stderr: str
    schema_diff: dict | None


class RunPython(Tool):
    name = "run_python"
    group = "meta"
    description = ("ESCAPE HATCH (disabled by default): run Python in a sandboxed subprocess on dataset copies; "
                   "the result DataFrame `output` becomes a new dataset version. Network and subprocesses are blocked.")
    Input = RunPythonInput
    Output = RunPythonOutput
    allowed_phases = {Phase.EDA, Phase.PREPARE}
    disabled_flag = "run_python"
    side_effects = "new_dataset_version"

    def validate(self, inp: RunPythonInput, ctx: ToolContext) -> None:
        allow = ctx.project.config.allow
        if not (ctx.state.allow.get("run_python", allow.run_python)):
            raise AerisError(ErrorCode.TOOL_DISABLED, "run_python is disabled", hint="set allow.run_python: true",
                           retryable=False)
        if ctx.state.mode == "auto" and ctx.actor == "planner" and not allow.run_python_auto:
            raise AerisError(ErrorCode.TOOL_DISABLED, "run_python in auto mode requires allow.run_python_auto",
                           retryable=False)

    def run(self, inp: RunPythonInput, ctx: ToolContext) -> RunPythonOutput:
        from aeris.tools.sandbox import run_sandboxed

        ids = inp.inputs or [ctx.require_dataset()]
        frames = {f"ds{i}": ctx.project.pandas(d) for i, d in enumerate(ids)}
        res = run_sandboxed(inp.code, frames, timeout_s=60)
        dsid, diff = None, None
        if res.get("ok") and "output" in res and inp.expected_outputs == "dataset":
            import polars as pl

            out = res["output"]
            before = list(frames["ds0"].columns)
            diff = {"added": [c for c in out.columns if c not in before], "removed": [c for c in before if c not in out.columns],
                    "rows_before": len(frames["ds0"]), "rows_after": len(out)}
            row = ctx.project.add_dataset(pl.from_pandas(out), ctx.project.dataset_row(ids[0]).name, ids[0],
                                          [{"op": "run_python", "code": inp.code, "reason": inp.rationale}])
            dsid = row.id
            ctx.state.dataset_version_id = dsid
            if ctx.state.split_id:
                ctx.state.split_id = None
        return RunPythonOutput(ok=bool(res.get("ok")), dataset_version_id=dsid, stdout=res.get("stdout", ""),
                               stderr=res.get("stderr", "") or res.get("error", ""), schema_diff=diff)

    def summarize(self, out: RunPythonOutput) -> str:
        return f"ok={out.ok} new={out.dataset_version_id} diff={out.schema_diff} {out.stderr[-200:]}"


TOOLS = [AskUser(), WriteNote(), AdvancePhase(), Finish(), RunPython()]
_ = ALL_WORK_PHASES
