"""Regression tests: critic requirements expire and identical failing planner calls are refused (no loops)."""

from types import SimpleNamespace

from aeris.core.types import ErrorCode


def test_identical_failing_planner_call_is_refused_after_two_failures(executor):
    executor.execute("load_dataset", {"source": "builtin", "path_or_name": "iris"})
    bad = {"target": "no_such_column", "task_type": "multiclass", "rationale": "x"}
    for _ in range(2):
        r = executor.execute("set_task", bad, "planner")
        assert r.error.code == ErrorCode.UNKNOWN_COLUMN
    r = executor.execute("set_task", bad, "planner")
    assert r.error.code == ErrorCode.GUARDRAIL_VIOLATION and "failed twice" in r.error.message
    # users (manual mode) are never blocked, and a different input still runs
    assert executor.execute("set_task", bad, "user").error.code == ErrorCode.UNKNOWN_COLUMN
    assert executor.execute("set_task", {**bad, "target": "species"}, "planner").ok


def test_critic_requirements_clear_on_success_failure_and_phase_change():
    from aeris.agent.loop import AgentRunner
    from aeris.core.state import RunState

    st = RunState(run_id="r", project_id="p", phase="PREPARE")
    notes: list[str] = []
    fake = SimpleNamespace(st=st, note=lambda kind, text: notes.append(text))

    def req(tool, phase="PREPARE"):
        return {"tool": tool, "phase": phase, "attempts": 0, "input_json": "{}", "rationale": "r"}

    call = lambda tool: SimpleNamespace(tool=tool)  # noqa: E731
    res = lambda ok: SimpleNamespace(ok=ok)  # noqa: E731
    st.critic_requirements = [req("clean_dataset"), req("create_split"), req("render_plots", phase="EDA")]
    AgentRunner._update_critic_requirements(fake, [call("create_split"), call("clean_dataset")], [res(True), res(False)])
    assert [r["tool"] for r in st.critic_requirements] == ["clean_dataset"]  # done + stale phase removed
    AgentRunner._update_critic_requirements(fake, [call("clean_dataset")], [res(False)])
    assert st.critic_requirements == [] and "dropped after 2 failed attempts" in notes[0]


def test_critic_requirements_shown_in_context_not_as_user_directives(executor):
    from aeris.agent.context import ContextBuilder

    st = executor.state
    st.phase = "PREPARE"
    st.critic_requirements = [{"tool": "clean_dataset", "phase": "PREPARE", "attempts": 0,
                               "input_json": '{"ops": []}', "rationale": "drop leaky column"}]
    card = ContextBuilder(executor.project, st, executor.journal).task_card()
    assert "CRITIC REQUIRES" in card and "USER DIRECTIVES" not in card
    st.phase = "BASELINE"
    assert "CRITIC REQUIRES" not in ContextBuilder(executor.project, st, executor.journal).task_card()
