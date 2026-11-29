"""LLM planner: function calling over the phase's tools (docs/06 §3, §6)."""

from __future__ import annotations

from pathlib import Path

from aeris.agent.context import ContextBuilder
from aeris.agent.heuristic import Call
from aeris.core.phases import PHASE_GOALS
from aeris.core.state import RunState
from aeris.llm.prompts import render
from aeris.llm.structured import is_strict_compatible, strictify
from aeris.tools.registry import all_tools

RUBRIC = (Path(__file__).parent / "prompts" / "rubric.md").read_text(encoding="utf-8")


def tool_defs(state: RunState, allow: dict) -> list[dict]:
    defs = []
    for t in all_tools().values():
        if not t.llm_visible:
            continue
        if state.phase not in t.allowed_phases:
            continue
        if t.disabled_flag and not allow.get(t.disabled_flag):
            continue
        if t.name in ("finish",):
            continue
        schema = strictify(t.Input)
        strict = not is_strict_compatible(schema)
        defs.append({"type": "function", "function": {"name": t.name, "description": t.description,
                                                      "parameters": schema if strict else t.Input.model_json_schema(),
                                                      "strict": strict}})
    return defs


class LLMPlanner:
    def __init__(self, llm, max_parallel: int = 4):
        self.llm = llm
        self.max_parallel = max_parallel

    def decide(self, ctx: ContextBuilder, state: RunState) -> tuple[list[Call], dict]:
        tools = tool_defs(state, state.allow)
        sys_txt, ver = render("planner_system.md.j2", phase=str(state.phase), phase_goal=PHASE_GOALS.get(state.phase, ""),
                              tool_names=[d["function"]["name"] for d in tools], rubric=RUBRIC,
                              max_parallel=self.max_parallel)
        state.prompt_versions["planner"] = ver
        msgs = [{"role": "system", "content": sys_txt}, {"role": "user", "content": ctx.planner_user_message()}]
        res = self.llm.call("planner", msgs, tools=tools, tool_choice="required", run_id=state.run_id,
                            purpose="plan", prompt_version=ver)
        calls = []
        for tc in res.tool_calls[: self.max_parallel]:
            args = tc.args()
            calls.append(Call(tc.name, args, str(args.get("rationale") or args.get("summary") or args.get("reason") or "")))
        meta = {"model": res.model_ref, "tokens_in": res.tokens_in, "tokens_out": res.tokens_out,
                "cost_usd": res.cost_usd, "text": res.content}
        return calls, meta
