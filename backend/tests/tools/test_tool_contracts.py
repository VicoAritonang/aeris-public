"""Tool contract tests (docs/16 §1): errors carry codes + hints; guardrails hold."""

from aeris.core.types import ErrorCode, Phase


def _ok(ex, tool, inp):
    r = ex.execute(tool, inp)
    assert r.ok, (tool, r.error)
    return r.output


def _setup(ex):
    _ok(ex, "load_dataset", {"source": "builtin", "path_or_name": "iris"})
    _ok(ex, "set_task", {"target": "species", "task_type": "multiclass", "rationale": "t"})


def test_unknown_tool_and_schema_errors(executor):
    r = executor.execute("no_such_tool", {})
    assert not r.ok and r.error.code == ErrorCode.SCHEMA_INVALID
    _setup(executor)
    r = executor.execute("set_task", {"target": "specie", "task_type": "multiclass", "rationale": "x"})
    assert r.error.code == ErrorCode.UNKNOWN_COLUMN and "species" in r.error.hint
    r = executor.execute("set_task", {"target": "species", "task_type": "binary", "rationale": "x"})
    assert r.error.code == ErrorCode.TASK_MISMATCH
    r = executor.execute("set_task", {"target": "species", "task_type": "multiclass", "primary_metric": "rmse", "rationale": "x"})
    assert r.error.code == ErrorCode.TASK_MISMATCH


def test_holdout_isolation_and_single_use(executor):
    _setup(executor)
    st = executor.state
    r = executor.execute("create_split", {"shuffle": False})
    assert r.error.code == ErrorCode.GUARDRAIL_VIOLATION
    _ok(executor, "create_split", {})
    _ok(executor, "create_pipeline", {})
    t = _ok(executor, "train_candidate", {"model": {"family": "logistic_regression"}, "rationale": "x"})
    assert t["cv_mean"] > 0.9
    # evaluate_holdout needs a finalized model
    r = executor.execute("evaluate_holdout", {})
    assert r.error.code == ErrorCode.PHASE_NOT_ALLOWED
    st.phase = Phase.FINALIZE
    _ok(executor, "finalize_model", {"trial_id": t["trial_id"], "rationale": "x"})
    h1 = _ok(executor, "evaluate_holdout", {})
    h2 = _ok(executor, "evaluate_holdout", {})
    assert not h1["already_evaluated"] and h2["already_evaluated"]
    assert h1["scores"]["f1_macro"] >= 0.9


def test_phase_enforced_in_agent_mode(executor):
    _setup(executor)
    executor.state.mode = "auto"
    executor.state.phase = Phase.EDA
    r = executor.execute("train_candidate", {"model": {"family": "dummy"}, "rationale": "x"})
    assert r.error.code == ErrorCode.PHASE_NOT_ALLOWED and "advance_phase" in r.error.hint


def test_eval_only_label_never_feature(executor):
    _ok(executor, "load_dataset", {"source": "builtin", "path_or_name": "iris"})
    r = executor.execute("set_task", {"target": None, "task_type": "clustering", "evaluation_only_label": "species",
                                      "feature_columns": ["species", "petal_length_cm"], "rationale": "x"})
    assert r.error.code == ErrorCode.GUARDRAIL_VIOLATION
    _ok(executor, "set_task", {"target": None, "task_type": "clustering", "evaluation_only_label": "species",
                               "n_clusters": 3, "rationale": "x"})
    from aeris.tools.taskdata import feature_columns

    assert "species" not in feature_columns(executor.state.task, ["species", "petal_length_cm"])


def test_duplicate_planner_call_rejected(executor):
    _setup(executor)
    _ok(executor, "create_split", {})
    _ok(executor, "create_pipeline", {})
    inp = {"model": {"family": "dummy"}, "rationale": "x"}
    assert executor.execute("train_candidate", inp, actor="planner").ok
    r = executor.execute("train_candidate", inp, actor="planner")
    assert r.error.code == ErrorCode.GUARDRAIL_VIOLATION


def test_run_python_disabled(executor):
    _setup(executor)
    r = executor.execute("run_python", {"code": "output = df", "rationale": "x"})
    assert r.error.code == ErrorCode.TOOL_DISABLED and not r.error.retryable
