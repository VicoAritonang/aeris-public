"""Tool protocol, context and helpers (docs/07 §0, ADR-0004)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, ClassVar, Literal

from pydantic import BaseModel

from aeris.core.state import RunState
from aeris.core.types import ALL_WORK_PHASES, AerisError, ErrorCode, Phase, closest_matches
from aeris.services.context import AppContext, ProjectCtx

Group = Literal["data", "eda", "task", "prep", "split", "model", "eval", "finalize", "meta", "jev"]
SideEffects = Literal["none", "new_dataset_version", "new_artifact", "new_trial", "state"]


@dataclass
class ToolContext:
    app: AppContext
    project: ProjectCtx
    state: RunState
    actor: str = "user"
    call_id: str = ""
    cancel_event: threading.Event = field(default_factory=threading.Event)
    emit: Callable[[str, dict], None] = lambda _t, _p: None
    llm: Any = None  # LLMClient (injected by agent/services; tools such as analyze_plots use it)

    @property
    def seed(self) -> int:
        return self.project.seed

    @property
    def run_id(self) -> str:
        return self.state.run_id

    def progress(self, frac: float, message: str = "") -> None:
        self.emit("tool_progress", {"call_id": self.call_id, "progress": round(frac, 4), "message": message})

    def cancelled(self) -> bool:
        return self.cancel_event.is_set()

    # ------------------------------------------------------------ common resolution helpers
    def require_task(self):
        if self.state.task is None:
            raise AerisError(ErrorCode.PHASE_NOT_ALLOWED, "no task defined", hint="call set_task first")
        return self.state.task

    def require_dataset(self, ds_id: str | None = None) -> str:
        ds = ds_id or self.state.dataset_version_id
        if not ds:
            raise AerisError(ErrorCode.UNKNOWN_ID, "no dataset version", hint="call load_dataset first")
        self.project.dataset_row(ds)
        return ds

    def check_columns(self, ds_id: str, cols: list[str] | None) -> None:
        if not cols:
            return
        names = self.project.frame(ds_id).columns
        for c in cols:
            if c not in names:
                raise AerisError(ErrorCode.UNKNOWN_COLUMN, f"unknown column {c!r}",
                               hint=f"closest: {closest_matches(c, names)}; columns: {names[:60]}")


class Tool:
    name: ClassVar[str]
    group: ClassVar[Group]
    description: ClassVar[str]
    Input: ClassVar[type[BaseModel]]
    Output: ClassVar[type[BaseModel]]
    allowed_phases: ClassVar[set[Phase]] = ALL_WORK_PHASES
    side_effects: ClassVar[SideEffects] = "none"
    execution: ClassVar[Literal["inline", "worker"]] = "inline"
    llm_visible: ClassVar[bool] = True
    disabled_flag: ClassVar[str | None] = None  # name of allow.* flag required

    def validate(self, inp: Any, ctx: ToolContext) -> None:  # semantic checks
        return None

    def run(self, inp: Any, ctx: ToolContext) -> BaseModel:
        raise NotImplementedError

    def summarize(self, out: Any) -> str:
        """Short one-line summary for timeline/journal/LLM context."""
        d = out.model_dump(mode="json")
        keys = list(d)[:6]
        return ", ".join(f"{k}={_short(d[k])}" for k in keys)


def run_job(ctx: ToolContext, fn: Callable[[Any, Any], Any], payload: Any, kind: str) -> Any:
    """Run a heavy job in the JobRunner and block until done, forwarding progress and cancellation."""
    import time

    from aeris.ids import new_id

    job_id = new_id("jb")

    def on_progress(frac: float, msg: str, _extra: dict) -> None:
        ctx.progress(frac, msg)

    def on_event(t: str, p: dict) -> None:
        ctx.emit(t, {"call_id": ctx.call_id, **p})

    h = ctx.app.runner.submit(job_id, fn, payload, on_progress=on_progress, on_event=on_event)
    while not h.future.done():
        if ctx.cancelled():
            ctx.app.runner.cancel(job_id)
            raise AerisError(ErrorCode.CANCELLED, f"{kind} cancelled", retryable=False)
        time.sleep(0.05)
    try:
        return h.future.result()
    except AerisError:
        raise
    except Exception as e:
        if "BrokenProcessPool" in type(e).__name__:
            raise AerisError(ErrorCode.OUT_OF_MEMORY, f"worker process died during {kind}",
                           hint="reduce data size / model size") from e
        raise AerisError(ErrorCode.TRAINING_FAILED, f"{kind} failed: {type(e).__name__}: {str(e)[:300]}") from e


def _short(v: Any, n: int = 80) -> str:
    s = str(v)
    return s if len(s) <= n else s[: n - 3] + "..."


P = Phase
PH_UNDERSTAND = {P.UNDERSTAND}
PH_EDA_UP = {P.UNDERSTAND, P.EDA, P.PREPARE, P.REFINE}
PH_PREP = {P.PREPARE, P.BASELINE, P.SEARCH, P.REFINE}
PH_TRAIN = {P.BASELINE, P.SEARCH, P.REFINE}
PH_SEARCH = {P.SEARCH, P.REFINE}
PH_EVAL = {P.BASELINE, P.SEARCH, P.REFINE, P.FINALIZE}
PH_FINAL = {P.FINALIZE}
