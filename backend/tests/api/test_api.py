import time

from fastapi.testclient import TestClient


def test_api_flow(app):
    from aeris.api.app import create_app

    c = TestClient(create_app())
    assert c.get("/api/health").json()["status"] == "ok"
    assert "available" in c.get("/api/system").json()["native_kernels"]
    assert any(t["name"] == "train_candidate" for t in c.get("/api/tools").json())
    pj = c.post("/api/projects", json={"name": "api test"}).json()
    pid = pj["id"]
    proj = app.project(pid)
    proj.config.llm.preset = "offline"
    proj.config.save(proj.paths.config_path)
    ds = c.post(f"/api/projects/{pid}/datasets/builtin", json={"name": "iris"}).json()
    rows = c.get(f"/api/projects/{pid}/datasets/{ds['id']}/rows?limit=5").json()
    assert rows["total"] == 150 and len(rows["rows"]) == 5
    prof = c.get(f"/api/projects/{pid}/datasets/{ds['id']}/profile?target=species").json()
    assert prof["profile"]["ordering"]["ordered"]
    r = c.post(f"/api/projects/{pid}/tools/set_task", json={"target": "speciez", "task_type": "multiclass", "rationale": "x"})
    assert r.status_code == 422 and "species" in r.json()["detail"]["error"]["hint"]
    # upload
    csv = b"a,b,y\n1,2,x\n3,4,y\n5,6,x\n7,8,y\n"
    up = c.post(f"/api/projects/{pid}/datasets/upload", files={"file": ("t.csv", csv, "text/csv")})
    assert up.status_code == 201 and up.json()["n_rows"] == 4
    run = c.post(f"/api/projects/{pid}/runs", json={"builtin": "iris", "goal": "predict the species"}).json()
    rid = run["id"]
    with c.websocket_connect(f"/ws/runs/{rid}") as ws:
        ws.send_json({"type": "subscribe", "after_seq": 0})
        types = set()
        t0 = time.time()
        while time.time() - t0 < 400:
            ev = ws.receive_json()
            types.add(ev["type"])
            if ev["type"] == "run_finished":
                break
    assert {"tool_call_started", "tool_call_finished", "trial_scored", "phase_changed", "run_finished"} <= types
    info = c.get(f"/api/runs/{rid}").json()
    assert info["status"] == "done"
    assert c.get(f"/api/runs/{rid}/tree").json()["nodes"]
    assert "Executive summary" in c.get(f"/api/runs/{rid}/report").text
    mv = info["final_model_version_id"]
    p = c.post(f"/api/models/{mv}/predict", json={"instances": [{"sepal_length_cm": 6.7, "sepal_width_cm": 3.0,
                                                                 "petal_length_cm": 5.2, "petal_width_cm": 2.3}]}).json()
    assert p["predictions"] == ["virginica"]
    assert c.post(f"/api/models/{mv}/promote", json={"stage": "production"}).json()["stage"] == "production"
    trials = c.get(f"/api/projects/{pid}/trials").json()
    assert trials[0]["cv_mean"] >= trials[-1]["cv_mean"] or trials[-1]["cv_mean"] is None
