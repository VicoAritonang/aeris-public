"""Executor: validate → guardrails → run → journal + events (docs/06 §3, §8, §9)."""

from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ValidationError

from aeris.core.journal import Journal
from aeris.core.state import RunState
from aeris.core.types import AerisError, ErrorCode, ToolErrorModel
from aeris.ids import new_id
from aeris.logging import get_logger, redact_obj
from aeris.services.context import AppContext, ProjectCtx
from aeris.tools.base import ToolContext
from aeris.tools.registry import get_tool

log = get_logger("aeris.executor")


@dataclass
class ToolResult:
    call_id: str
    tool: str
    ok: bool
    output: dict | None
    output_model: BaseModel | None
    error: ToolErrorModel | None
    summary: str
    duration_s: float

    def for_llm(self, max_chars: int = 6000) -> str:
        """Compact result text returned to the LLM as the tool message."""
        if not self.ok:
            e = self.error
            return json.dumps({"is_error": True, "code": e.code, "message": e.message, "hint": e.hint,  # type: ignore[union-attr]
                               "retryable": e.retryable})  # type: ignore[union-attr]
        txt = json.dumps({"ok": True, "summary": self.summary, "output": _trim(self.output)}, default=str)
        return txt if len(txt) <= max_chars else txt[: max_chars - 20] + '..."}'


def _trim(o: Any, depth: int = 0) -> Any:
    if isinstance(o, dict):
        return {k: _trim(v, depth + 1) for k, v in list(o.items())[:40]
                if k not in ("sample_head", "labels", "per_fold", "png_path", "plotly_json_path", "traceback_tail")}
    if isinstance(o, list):
        return [_trim(v, depth + 1) for v in o[:25]]
    if isinstance(o, float):
        return round(o, 5)
    if isinstance(o, str) and len(o) > 600:
        return o[:600] + "..."
    return o


def clean_nulls(model: type[BaseModel], data: dict) -> dict:
    """Strict-mode LLMs send null for optional fields; drop nulls where the field has a non-null default."""
    if not isinstance(data, dict):
        return data
    out = {}
    for k, v in data.items():
        f = model.model_fields.get(k)
        if isinstance(v, str) and v.strip().lower() in ("null", "none") and f is not None and _nullable(f.annotation):
            v = None
        if v is None and f is not None and f.default is not None and not f.is_required():
            continue
        if isinstance(v, dict) and f is not None:
            ann = f.annotation
            sub = _model_of(ann)
            if sub is not None:
                v = clean_nulls(sub, v)
        if isinstance(v, list) and f is not None:
            sub = _model_of(f.annotation, inner=True)
            if sub is not None:
                v = [clean_nulls(sub, x) if isinstance(x, dict) else x for x in v]
        out[k] = v
    return out


def _nullable(ann: Any) -> bool:
    import types
    import typing

    return type(None) in typing.get_args(ann) or (isinstance(ann, types.UnionType) and type(None) in ann.__args__)


def _model_of(ann: Any, inner: bool = False) -> type[BaseModel] | None:
    import typing

    args = typing.get_args(ann)
    cands = [ann, *args] + [a for x in args for a in typing.get_args(x)]
    for c in cands:
        if isinstance(c, type) and issubclass(c, BaseModel):
            return c
    return None


MAX_SAVED_OUTPUT = 2_000_000


def save_output(run_dir, call_id: str, out: dict) -> None:
    """Full tool output for the notebook cell (the journal keeps a trimmed copy). Best effort, size-capped."""
    try:
        txt = json.dumps(out, default=str)
        if len(txt) <= MAX_SAVED_OUTPUT:
            d = run_dir / "outputs"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{call_id}.json").write_text(txt, encoding="utf-8")
    except Exception:
        pass


def call_hash(tool: str, inp: dict) -> str:
    raw = {k: v for k, v in inp.items() if k not in ("rationale", "reason")}
    return hashlib.sha256((tool + json.dumps(raw, sort_keys=True, default=str)).encode()).hexdigest()[:16]


class Executor:
    def __init__(self, app: AppContext, project: ProjectCtx, state: RunState, llm: Any = None,
                 cancel_event: threading.Event | None = None):
        self.app = app
        self.project = project
        self.state = state
        self.llm = llm
        self.cancel_event = cancel_event or threading.Event()
        self.journal = Journal(project.run_dir(state.run_id), state.run_id, project.db_path)
        self._lock = threading.RLock()

    def emit(self, type_: str, payload: dict) -> None:
        self.app.bus.emit(self.state.run_id, type_, payload)

    def execute(self, tool_name: str, raw_input: dict | None, actor: str = "user", rationale: str | None = None,
                call_id: str | None = None, dedupe: bool | None = None) -> ToolResult:
        call_id = call_id or new_id("ev")
        t0 = time.time()
        raw_input = dict(raw_input or {})
        rationale = rationale or raw_input.get("rationale") or raw_input.get("reason")
        st = self.state
        try:
            tool = get_tool(tool_name)
        except AerisError as e:
            return self._fail(call_id, tool_name, raw_input, actor, rationale, e, t0, journal_call=True)
        self.journal.append(st, actor=actor, kind="tool_call", tool=tool_name, call_id=call_id,  # type: ignore[arg-type]
                            input=redact_obj(raw_input), rationale=rationale)
        self.emit("tool_call_started", {"call_id": call_id, "tool": tool_name, "input": _trim(raw_input),
                                        "actor": actor, "rationale": rationale})
        try:
            # 1. phase check (manual mode: phases not enforced)
            if st.mode != "manual" and st.phase not in tool.allowed_phases:
                raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, f"{tool_name} not allowed in phase {st.phase}",
                               hint=f"allowed phases: {sorted(str(p) for p in tool.allowed_phases)}; use advance_phase")
            # 2. schema
            try:
                inp = tool.Input.model_validate(clean_nulls(tool.Input, raw_input))
            except ValidationError as ve:
                errs = "; ".join(f"{'.'.join(str(x) for x in er['loc'])}: {er['msg']}" for er in ve.errors()[:8])
                raise AerisError(ErrorCode.SCHEMA_INVALID, f"invalid input for {tool_name}", hint=errs) from ve
            # 3. duplicate detection for agent actors
            h = call_hash(tool_name, inp.model_dump(mode="json"))
            if actor == "planner" and st.repair_counters.get(f"fail:{h}", 0) >= 2:
                raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "this exact call already failed twice",
                               hint="it is probably already done or impossible; read the journal and choose another action")
            if (dedupe if dedupe is not None else actor == "planner") and tool.side_effects == "new_trial" \
                    and h in st.seen_call_hashes:
                raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, "duplicate call: identical input already executed",
                               hint="change something (params, pipeline, family) or choose another action")
            # 4. budget
            if st.mode != "manual" and st.used.tool_errors >= st.budgets.max_tool_errors and tool_name not in (
                    "advance_phase", "finalize_model", "evaluate_holdout", "export_model", "generate_report", "finish",
                    "write_note"):
                raise AerisError(ErrorCode.BUDGET_EXHAUSTED, "too many tool errors", retryable=False)
            ctx = ToolContext(app=self.app, project=self.project, state=st, actor=actor, call_id=call_id,
                              cancel_event=self.cancel_event, emit=self.emit, llm=self.llm)
            # 5. semantic validation + run
            tool.validate(inp, ctx)
            with self._lock:
                out = tool.run(inp, ctx)
            if tool.side_effects == "new_trial":
                st.seen_call_hashes.append(h)
            summary = tool.summarize(out)
            out_d = out.model_dump(mode="json")
            save_output(self.project.run_dir(st.run_id), call_id, out_d)
            res = ToolResult(call_id, tool_name, True, out_d, out, None, summary, time.time() - t0)
            self.journal.append(st, actor="executor", kind="tool_result", tool=tool_name, call_id=call_id, ok=True,  # type: ignore[arg-type]
                                output_summary=summary, output=_trim(out_d))
            self.emit("tool_call_finished", {"call_id": call_id, "tool": tool_name, "ok": True,
                                             "output_summary": summary, "duration_s": round(res.duration_s, 3)})
            self.project.save_state(st)
            return res
        except AerisError as e:
            return self._fail(call_id, tool_name, raw_input, actor, rationale, e, t0)
        except Exception as e:
            tb = traceback.format_exc()
            log.error("tool internal error", tool=tool_name, error=str(e), tb=tb[-2000:])
            err = AerisError(ErrorCode.INTERNAL, f"{type(e).__name__}: {str(e)[:300]}",
                           hint="internal error (logged); try a different action", retryable=False)
            return self._fail(call_id, tool_name, raw_input, actor, rationale, err, t0, tb=tb)

    def _fail(self, call_id, tool_name, raw_input, actor, rationale, e: AerisError, t0, journal_call=False,
              tb: str | None = None) -> ToolResult:
        st = self.state
        if journal_call:
            self.journal.append(st, actor=actor, kind="tool_call", tool=tool_name, call_id=call_id,
                                input=redact_obj(raw_input), rationale=rationale)
        em = e.to_model()
        if actor == "planner" and e.code != ErrorCode.GUARDRAIL_VIOLATION:
            try:
                tool = get_tool(tool_name)
                h = call_hash(tool_name, tool.Input.model_validate(clean_nulls(tool.Input, raw_input)).model_dump(mode="json"))
                st.repair_counters[f"fail:{h}"] = st.repair_counters.get(f"fail:{h}", 0) + 1
            except Exception:
                pass
        st.used.tool_errors += 1 if e.code not in (ErrorCode.CANCELLED,) else 0
        st.errors += 1
        self.journal.append(st, actor="executor", kind="tool_result", tool=tool_name, call_id=call_id, ok=False,  # type: ignore[arg-type]
                            error=em.model_dump(mode="json") | ({"traceback_tail": tb[-1500:]} if tb else {}))
        self.emit("tool_call_finished", {"call_id": call_id, "tool": tool_name, "ok": False,
                                         "error": em.model_dump(mode="json"), "output_summary": em.message})
        try:
            self.project.save_state(st)
        except Exception:
            pass
        return ToolResult(call_id, tool_name, False, None, None, em, f"{em.code}: {em.message}", time.time() - t0)
