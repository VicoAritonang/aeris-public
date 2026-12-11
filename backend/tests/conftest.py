from __future__ import annotations

import os
import warnings

import pytest

warnings.filterwarnings("ignore")
os.environ.setdefault("AERIS_JOB_MODE", "thread")
os.environ.setdefault("AERIS_LLM_PRESET", "offline")
# hermetic: a developer .env (API token, model allowlist) must not leak into the tests; empty = "not set"
os.environ["AERIS_API_TOKEN"] = ""
os.environ["AERIS_MODEL_ALLOWLIST"] = ""


@pytest.fixture()
def app(tmp_path):
    from aeris.config import reset_settings
    from aeris.services.context import AppContext, set_app

    reset_settings()
    a = AppContext(workspace=tmp_path / "ws", job_mode="thread")
    a.non_interactive = True
    set_app(a)
    yield a
    a.shutdown()
    set_app(None)


@pytest.fixture()
def project(app):
    pj = app.create_project("test project")
    pc = app.project(pj.id)
    pc.config.llm.preset = "offline"
    return pc


@pytest.fixture()
def executor(app, project):
    from aeris.tools.executor import Executor

    st = project.manual_run()
    return Executor(app, project, st)


@pytest.fixture(scope="session")
def iris_df():
    from aeris.data.io import load_builtin, sanitize_columns

    return sanitize_columns(load_builtin("iris"))[0]
