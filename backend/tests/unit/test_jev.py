"""Jev System-1 engine pieces (ADR-0012, docs/20): client, answer mapping, zero-shot metrics, fold-safe augmentation."""

import json

import httpx
import numpy as np
import pandas as pd
import polars as pl
import pytest

from aeris.jev.augment import ColumnConstraint, augment_resample, coerce_row, usable_mask
from aeris.jev.client import JevClient, JevError, Question, parse_answer
from aeris.jev.features import FeatureRecipe, apply_recipe
from aeris.jev.questions import JevOption, JevQuestionSpec, answer_columns
from aeris.jev.zero_shot import agreement, class_keys, prior_columns, suspects

SENT = {"type": "score", "instructions": "how positive", "criteria": [str(i) for i in range(1, 11)]}


def fake(model, state, questions):
    text = json.dumps(state).lower()
    out = {}
    for k, q in questions.items():
        pos = "love" in text or "great" in text
        if q["type"] == "noul":
            out[k] = {"type": "noul", "noul": 0.9 if pos else 0.1}
        elif q["type"] == "score":
            out[k] = {"type": "score", "score": 8.5 if pos else 1.0, "probabilities": {}, "confidence": 0.9}
        else:
            keys = list(q["criteria"])
            win = keys[0] if pos else keys[-1]
            out[k] = {"type": "choice", "choice": win, "confidence": 0.8,
                      "probabilities": {kk: (0.8 if kk == win else 0.2 / (len(keys) - 1)) for kk in keys}}
    return out


def test_parse_answer_shapes_and_refusal():
    a = parse_answer({"type": "noul", "noul": 0.25})
    assert a.value == 0.25 and a.probabilities["true"] == 0.25 and a.confidence == 0.75
    c = parse_answer({"type": "choice", "choice": "b", "probabilities": {"a": 0.1, "b": 0.9}, "confidence": 0.9})
    assert c.value == "b" and c.probabilities["b"] == 0.9
    s = parse_answer({"type": "score", "score": 2.74, "probabilities": {"3": 0.47}})
    assert s.value == pytest.approx(2.74)
    assert parse_answer({"type": "refusal"}) is None
    assert parse_answer(None) is None


def test_answer_columns_maps_score_to_user_scale_and_refusal_to_null():
    q = JevQuestionSpec(name="sent", type="score", instructions="x", scale_min=1, scale_max=10, with_confidence=True)
    cols = answer_columns(q, parse_answer({"type": "score", "score": 0.06, "confidence": 0.99}))
    assert cols == {"sent": 1.06, "sent_conf": 0.99}  # 0-indexed API score -> rating on 1..10
    assert answer_columns(q, None) == {"sent": None, "sent_conf": None}
    ch = JevQuestionSpec(name="topic", type="choice", instructions="x",
                         options=[JevOption(key="food", description="f"), JevOption(key="service", description="s")])
    cols = answer_columns(ch, parse_answer({"type": "choice", "choice": "service",
                                            "probabilities": {"food": 0.08, "service": 0.92}}))
    assert cols == {"topic": "service", "topic__food": 0.08, "topic__service": 0.92}


def test_question_spec_validation():
    from aeris.core.types import AerisError

    with pytest.raises(AerisError):
        JevQuestionSpec(name="Bad Name", type="noul", instructions="x").validate_spec()
    with pytest.raises(AerisError):
        JevQuestionSpec(name="t", type="choice", instructions="x", options=[JevOption(key="a", description="")]).validate_spec()
    with pytest.raises(AerisError):
        JevQuestionSpec(name="s", type="score", instructions="x", scale_min=0, scale_max=100).validate_spec()


def test_client_dedupes_states_and_caches_across_clients(tmp_path):
    calls = []

    def counting(model, state, qs):
        calls.append(state)
        return fake(model, state, qs)

    qs = {"sent": Question.model_validate(SENT)}
    states = [{"t": "I love it"}, {"t": "awful"}, {"t": "I love it"}]
    cli = JevClient(cache_path=tmp_path / "c.sqlite", mock=counting)
    out = cli.decide_many(states, qs)
    assert len(calls) == 2 and out[0].answers["sent"].value == out[2].answers["sent"].value == 8.5
    cli2 = JevClient(cache_path=tmp_path / "c.sqlite", mock=counting)
    out2 = cli2.decide_many(states, qs)
    assert len(calls) == 2 and cli2.cache_hits == 2 and all(d.cache_hit for d in out2)


def test_client_budget_check_stops_before_spending(tmp_path):
    def over(_est):
        raise RuntimeError("budget")

    cli = JevClient(mock=fake, budget_check=over)
    with pytest.raises(RuntimeError):
        cli.decide({"t": "x"}, {"q": Question(type="noul", instructions="?")})


def test_client_http_fallback_and_retry(monkeypatch):
    monkeypatch.setattr("aeris.jev.client.time.sleep", lambda _s: None)
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content)
        seen.append(body["model"])
        if body["model"] == "typesafe/jev-1.14":
            return httpx.Response(400, json={"error": {"message": "decisions model unavailable"}})
        if seen.count("typesafe/jev-1.13") == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, json={})
        return httpx.Response(200, json={"model": "typesafe/jev-1.13", "answers": {"q": {"type": "noul", "noul": 0.7}},
                                         "usage": {"input_tokens": 300, "cost": 1.3e-05}})

    cli = JevClient(api_key="test")
    cli._http = httpx.Client(transport=httpx.MockTransport(handler))
    d = cli.decide({"t": "x"}, {"q": Question(type="noul", instructions="?")})
    assert d.answers["q"].value == 0.7 and d.model == "typesafe/jev-1.13"
    assert seen == ["typesafe/jev-1.14", "typesafe/jev-1.13", "typesafe/jev-1.13"]
    assert cli.usage()["cost_usd"] == pytest.approx(1.3e-05)


def test_client_raises_when_all_models_fail(monkeypatch):
    cli = JevClient(api_key="test")
    cli._http = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404, json={})))
    with pytest.raises(JevError):
        cli.decide({"t": "x"}, {"q": Question(type="noul", instructions="?")})


def test_apply_recipe_per_value_skips_missing_and_adds_columns():
    df = pl.DataFrame({"review": ["I love it", None, "terrible", "I love it"], "x": [1, 2, 3, 4]})
    recipe = FeatureRecipe(columns=["review"], mode="per_value", questions=[
        JevQuestionSpec(name="sent", type="score", instructions="how positive"),
        JevQuestionSpec(name="praise", type="noul", instructions="is it praise?")])
    out, rep = apply_recipe(df, recipe, JevClient(mock=fake))
    assert out.get_column("sent").to_list() == [9.5, None, 2.0, 9.5]
    assert out.get_column("praise").to_list() == [0.9, None, 0.1, 0.9]
    assert rep.n_skipped_missing == 1 and rep.n_states == 2 and rep.new_columns == ["sent", "praise"]


def test_agreement_verdicts_and_suspects():
    classes = ["a", "b"]
    y = ["a"] * 50 + ["b"] * 50
    P = np.array([[0.9, 0.1]] * 50 + [[0.2, 0.8]] * 50)
    P[0] = [0.05, 0.95]  # confident disagreement -> label-noise suspect
    agr = agreement(P, y, classes, pos_index=1)
    assert agr.verdict == "strong" and agr.roc_auc > 0.95
    sus = suspects(P, y, list(range(100, 200)), classes)
    assert [s.row for s in sus] == [100] and sus[0].jev_label == "b"
    flat = agreement(np.full((100, 2), 0.5), y, classes, pos_index=1)
    assert flat.verdict == "chance"
    assert list(prior_columns(P, classes, 1)) == ["jev_prior"]
    assert list(prior_columns(np.ones((2, 3)) / 3, ["Iris-setosa", "x y", "x_y"], 1)) == [
        "jev_prior__iris_setosa", "jev_prior__x_y", "jev_prior__x_y_2"]
    assert class_keys(["0", "1"]) == {"0": "c_0", "1": "c_1"}


def test_coerce_row_rejects_out_of_schema_values():
    cons = [ColumnConstraint(name="age", kind="integer", min=18, max=90),
            ColumnConstraint(name="job", kind="category", allowed=["admin", "Technician"]),
            ColumnConstraint(name="note", kind="text", nullable=True)]
    assert coerce_row([30.4, "technician", None], cons) == {"age": 30, "job": "Technician", "note": None}
    assert coerce_row([130, "admin", "x"], cons) is None  # outside the observed range
    assert coerce_row([30, "pilot", "x"], cons) is None  # unseen category
    assert coerce_row([30, "admin"], cons) is None  # wrong arity


def test_usable_mask_is_the_fold_safety_rule():
    seeds = [[1, 2], [3], [8, 9]]
    assert usable_mask(seeds, {0, 1, 2, 3, 4}).tolist() == [True, True, False]
    assert usable_mask(seeds, set(range(10))).tolist() == [True, True, True]


def test_augment_resample_only_adds_rows_whose_seeds_are_in_the_fold(tmp_path):
    rows = pd.DataFrame({"a": [1.5, 2.5, 3.5], "c": ["x", "y", "x"], "__seeds": [[1, 2], [3], [8, 9]],
                         "__label": "pos", "__y": 1})
    p = tmp_path / "rows.parquet"
    rows.to_parquet(p)
    X = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 4.0], "c": ["x"] * 5}, index=[0, 1, 2, 3, 4])
    Xo, yo = augment_resample(X, np.zeros(5, dtype=int), str(p))
    assert len(Xo) == 7 and yo.tolist() == [0, 0, 0, 0, 0, 1, 1]
    assert Xo["a"].tolist()[-2:] == [1.5, 2.5] and not set(Xo.index[-2:]) & set(range(10))
    Xv, _ = augment_resample(X.iloc[[0, 3, 4]], np.zeros(3, dtype=int), str(p))  # seeds 1, 2 held out
    assert len(Xv) == 4  # only the row seeded by position 3


def test_pipeline_with_jev_augment_trains_and_strips_at_inference(tmp_path):
    from aeris.core.types import Param
    from aeris.prep.compiler import ColumnInfo, FamilyTraits, compile_pipeline, strip_samplers
    from aeris.prep.steps import ColumnSelector, PrepStep

    rows = pd.DataFrame({"a": [9.0, 9.5], "b": [1.0, 1.0], "__seeds": [[0], [1]], "__label": "1", "__y": 1})
    p = tmp_path / "rows.parquet"
    rows.to_parquet(p)
    step = PrepStep(kind="resample", method="jev_augment", columns=ColumnSelector(mode="all"),
                    params=[Param(name="augment_id", value="au_x"), Param(name="rows_path", value=str(p))])
    info = ColumnInfo(types={"a": "numeric", "b": "numeric"}, cardinality={"a": 10, "b": 2}, missing={"a": 0, "b": 0},
                      numeric_dtype={"a": True, "b": True})
    cp = compile_pipeline([step], info, FamilyTraits(), "binary")
    assert cp.pipeline.steps[0][0].startswith("jev_augment") and cp.has_samplers
    from sklearn.linear_model import LogisticRegression

    pipe = cp.pipeline
    pipe.steps.append(("model", LogisticRegression()))
    X = pd.DataFrame({"a": np.arange(10, dtype=float), "b": np.zeros(10)})
    pipe.fit(X, np.array([0] * 8 + [1] * 2))
    assert len(pipe.predict(X)) == 10
    assert not any(n.startswith("jev_augment") for n, _ in strip_samplers(pipe).steps)
