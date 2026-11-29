"""Critic: skeptical review at phase boundaries (docs/06 §1, §3)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from aeris.agent.context import ContextBuilder
from aeris.core.state import RunState
from aeris.llm.prompts import render


class RequiredAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    tool: str
    input_json: str
    rationale: str


class CriticIssue(BaseModel):
    model_config = ConfigDict(extra="forbid")
    severity: Literal["info", "warn", "critical"]
    description: str
    evidence: str
    required_action: RequiredAction | None


class CriticReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: Literal["approve", "block", "redirect"]
    issues: list[CriticIssue]
    summary: str


CRITIC_TOOLS = ["clean_dataset", "create_split", "add_prep_step", "replace_prep_step", "remove_prep_step",
                "train_candidate", "tune_candidate", "diagnose_trial", "compare_trials", "check_leakage", "set_task",
                "write_note", "optimize_threshold", "build_ensemble"]


class Critic:
    def __init__(self, llm):
        self.llm = llm

    def available(self) -> bool:
        return self.llm is not None and self.llm.available("critic")

    def review(self, ctx: ContextBuilder, state: RunState, to_phase: str, planner_summary: str) -> tuple[CriticReview, dict]:
        sys_txt, ver = render("critic_system.md.j2", from_phase=str(state.phase), to_phase=to_phase,
                              tool_names=CRITIC_TOOLS)
        state.prompt_versions["critic"] = ver
        user = (ctx.planner_user_message() + f"\n\nPLANNER WANTS TO ADVANCE {state.phase} -> {to_phase}. "
                f"Planner summary: {planner_summary}")
        res = self.llm.call("critic", [{"role": "system", "content": sys_txt}, {"role": "user", "content": user}],
                            response_model=CriticReview, run_id=state.run_id, purpose="critic", prompt_version=ver)
        return res.parsed, {"model": res.model_ref, "cost_usd": res.cost_usd}
