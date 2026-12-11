"""Workspace tools (docs/21 §3): the agent steers what the person sees in the run notebook."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import AerisError, ErrorCode
from aeris.tools.base import Tool, ToolContext

Panel = Literal["data", "plots", "findings", "pipeline", "leaderboard", "quality", "report"]
MAX_PER_PHASE = 3


class PresentInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    panel: Panel = Field(description="workspace panel to open beside the notebook")
    ref_id: str | None = Field(None, description="optional plot id, trial id or finding id to highlight in it")
    narration: str = Field(description="one or two sentences telling the person what to look at and why")


class PresentOutput(BaseModel):
    shown: bool
    panel: str


class Present(Tool):
    name = "present"
    group = "meta"
    description = ("Show the person something in the workspace: open a panel (data, plots, findings, pipeline, "
                   "leaderboard, quality, report), highlight a plot/trial/finding and narrate why it matters. Use it "
                   "at most a few times per phase, for results a reviewer should actually look at. It does not do "
                   "any analysis.")
    Input = PresentInput
    Output = PresentOutput

    def run(self, inp: PresentInput, ctx: ToolContext) -> PresentOutput:
        st = ctx.state
        ph = str(st.phase)
        if ctx.actor == "planner" and st.presents.get(ph, 0) >= MAX_PER_PHASE:
            raise AerisError(ErrorCode.GUARDRAIL_VIOLATION, f"already presented {MAX_PER_PHASE} times in {ph}",
                             hint="continue with the phase work instead", retryable=False)
        st.presents[ph] = st.presents.get(ph, 0) + 1
        ctx.emit("ui", {"action": "present", "panel": inp.panel, "ref_id": inp.ref_id, "narration": inp.narration,
                        "call_id": ctx.call_id, "actor": ctx.actor})
        return PresentOutput(shown=True, panel=inp.panel)

    def summarize(self, out: PresentOutput) -> str:
        return f"showed {out.panel}"


TOOLS: list[Tool] = [Present()]
