"""Tool contracts of the Jev System-1 tools (docs/07 §12): opt-in, guardrails, fold-safe augmentation."""

import json

import pytest

from aeris.core.types import ErrorCode, Phase
from aeris.llm.mock import json_response


def iris_rule(record: dict, keys: list[str]) -> str:
    pl = float(record.get("petal_length_cm") or 0)
    return keys[0] if pl < 2.5 else keys[1] if pl < 4.9 else keys[2]


def fake_jev(model, state, questions):
    out = {}
    text = json.dumps(state).lower()
    for k, q in questions.items():
        if q["type"] == "noul":
            leak = state.get("column") == "alive" and "after" in q["instructions"].lower()
            out[k] = {"type": "noul", "noul": 0.95 if leak or k == "plausible" else 0.05}
        elif q["type"] == "score":
            out[k] = {"type": "score", "score": 7.0 if "southampton" in text else 2.0, "probabilities": {}}
        else:
            keys = list(q["criteria"])
            rec = state.get("record") or {}
            win = iris_rule(rec, keys) if "petal_length_cm" in rec and len(keys) == 3 else keys[0]
            out[k] = {"type": "choice", "choice": win, "confidence": 0.9,
                      "probabilities": {x: (0.9 if x == win else 0.1 / (len(keys) - 1)) for x in keys}}
    return out


def fake_generator(role, messages, tools, response_model):
    """Writes perturbed copies of the seed examples it is shown (plus one out-of-range row to be rejected)."""
    user = json.loads(messages[-1]["content"])
    rows = []
    for i, ex in enumerate(user["examples_of_this_class"]):
        rows.append([round(v + 0.01 * (i + 1), 3) if isinstance(v, float) else v for v in ex])
    rows.append([999.0] * len(user["columns"]))
    return json_response({"rows": rows})


@pytest.fixture()
def jex(app, executor):
    app.jev_mock = fake_jev
    app.llm_mock = fake_generator
    executor.state.allow["jev"] = True
    return executor


def _ok(ex, tool, inp):
    r = ex.execute(tool, inp)
    assert r.ok, (tool, r.error)
    return r.output


def _iris(ex):
    _ok(ex, "load_dataset", {"source": "builtin", "path_or_name": "iris"})
    _ok(ex, "set_task", {"target": "species", "task_type": "multiclass", "rationale": "t"})


def test_jev_tools_are_opt_in(app, executor):
    from aeris.agent.planner import tool_defs

    app.jev_mock = fake_jev
    _iris(executor)
    r = executor.execute("jev_audit_columns", {})
    assert r.error.code == ErrorCode.TOOL_DISABLED and not r.error.retryable
    st = executor.state
    st.phase = Phase.EDA
    names = {d["function"]["name"] for d in tool_defs(st, {})}
    assert "jev_features" not in names and "clean_dataset" in names
    names = {d["function"]["name"] for d in tool_defs(st, {"jev": True})}
    assert {"jev_audit_columns", "jev_features", "jev_zero_shot"} <= names


def test_audit_columns_flags_post_outcome_column_as_finding(jex):
    _ok(jex, "load_dataset", {"source": "builtin", "path_or_name": "titanic"})
    _ok(jex, "set_task", {"target": "survived", "task_type": "binary", "rationale": "t"})
    out = _ok(jex, "jev_audit_columns", {})
    assert out["post_outcome_risk"] == ["alive"]
    f = next(f for f in jex.state.findings if f.id == "jevleak_alive")
    assert f.status == "open" and f.source == "jev_audit_columns"
    _ok(jex, "clean_dataset", {"ops": [{"kind": "drop_columns", "columns": ["alive"]}], "reason": "leak"})
    assert f.status == "addressed"


def test_features_guard_target_and_add_columns(jex):
    _ok(jex, "load_dataset", {"source": "builtin", "path_or_name": "titanic"})
    _ok(jex, "set_task", {"target": "survived", "task_type": "binary", "rationale": "t"})
    q = {"name": "port_vibe", "type": "score", "instructions": "how busy is this port?"}
    r = jex.execute("jev_features", {"columns": ["survived"], "questions": [q], "reason": "x"})
    assert r.error.code == ErrorCode.GUARDRAIL_VIOLATION
    r = jex.execute("jev_features", {"columns": ["embark_town"], "questions": [{**q, "name": "fare"}], "reason": "x"})
    assert r.error.code == ErrorCode.SCHEMA_INVALID  # output column clash
    before = jex.state.dataset_version_id
    out = _ok(jex, "jev_features", {"columns": ["embark_town"], "questions": [q], "reason": "x"})
    assert out["new_columns"] == ["port_vibe"] and out["parent_id"] == before and out["n_states"] == 3
    df = jex.project.frame(out["dataset_version_id"])
    assert set(df.get_column("port_vibe").drop_nulls().unique().to_list()) == {3.0, 8.0}
    ops = jex.project.dataset_row(out["dataset_version_id"]).ops_json
    assert ops[0]["op"] == "jev_features" and ops[0]["recipe"]["questions"][0]["name"] == "port_vibe"


def test_zero_shot_scores_train_rows_and_adds_prior(jex):
    _iris(jex)
    _ok(jex, "create_split", {})
    out = _ok(jex, "jev_zero_shot", {"rationale": "baseline"})
    agr = out["agreement"]
    assert agr["verdict"] == "strong" and agr["n_rows"] == 120  # train split only, holdout untouched
    assert any(f.id == "jev_zero_shot" for f in jex.state.findings)
    out = _ok(jex, "jev_zero_shot", {"add_prior_feature": True, "rationale": "teacher"})
    assert len(out["prior_columns"]) == 3 and jex.state.split_id is None  # new version: split must be redone
    _ok(jex, "create_split", {})
    _ok(jex, "create_pipeline", {})
    t = _ok(jex, "train_candidate", {"model": {"family": "logistic_regression"}, "rationale": "x"})
    assert t["status"] == "ok"


def test_zero_shot_rejects_regression(jex):
    _ok(jex, "load_dataset", {"source": "builtin", "path_or_name": "iris"})
    _ok(jex, "set_task", {"target": "petal_width_cm", "task_type": "regression", "rationale": "t"})
    assert jex.execute("jev_zero_shot", {"rationale": "x"}).error.code == ErrorCode.TASK_MISMATCH


def test_augment_is_fold_safe_and_trains(jex):
    _iris(jex)
    assert jex.execute("jev_augment", {"rationale": "x"}).error.code == ErrorCode.PHASE_NOT_ALLOWED
    _ok(jex, "create_split", {})
    out = _ok(jex, "jev_augment", {"target_class": "setosa", "n_rows": 12, "seeds_per_call": 2, "rows_per_call": 2, "rationale": "x"})
    assert out["n_accepted"] == 12 and out["n_schema_valid"] < out["n_generated"]  # the 999 rows were rejected
    assert len(out["usable_per_fold"]) == 15 and min(out["usable_per_fold"]) < 12  # seed rule excludes some
    from aeris.jev.augment import SEEDS_COL, load_rows

    meta = jex.project.artifact(out["augment_id"]).meta_json
    rows = load_rows(meta["rows_path"])
    tr, folds = jex.project.split_train(jex.state.split_id)
    assert all(0 <= s < len(tr) for ss in rows[SEEDS_COL] for s in ss)  # seeds are train positions
    _ok(jex, "create_pipeline", {})
    _ok(jex, "add_prep_step", {"step": out["suggested_step"], "rationale": "augment"})
    steps = jex.project.pipeline(jex.state.current_pipeline_id).steps_json
    assert {p["name"] for p in steps[-1]["params"]} == {"augment_id", "rows_path"}
    prev = _ok(jex, "preview_pipeline", {})
    assert prev["class_counts_after_resample"]["setosa"] > prev["class_counts_after_resample"]["virginica"]
    t = _ok(jex, "train_candidate", {"model": {"family": "logistic_regression"}, "rationale": "x"})
    assert t["status"] == "ok"
    # the set only holds for its own split
    pl_id = jex.state.current_pipeline_id
    _ok(jex, "create_split", {"seed": 7})
    r = jex.execute("train_candidate", {"pipeline_id": pl_id, "model": {"family": "dummy"}, "rationale": "x"})
    assert r.error.code == ErrorCode.GUARDRAIL_VIOLATION


def test_jev_cost_counts_against_budget(jex):
    _iris(jex)
    jex.state.mode = "auto"
    jex.state.phase = Phase.EDA
    jex.state.budgets.max_llm_usd = 0.0
    r = jex.execute("jev_zero_shot", {"rationale": "x"})
    assert r.error.code == ErrorCode.BUDGET_EXHAUSTED
