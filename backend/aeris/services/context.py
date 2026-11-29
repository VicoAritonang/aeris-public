"""Application + project context used by services, tools and agent."""

from __future__ import annotations

import json
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
from sqlmodel import select

from aeris.config import ProjectConfig, Settings, get_settings
from aeris.core.state import RunState
from aeris.core.types import AerisError, ErrorCode
from aeris.db import models as dbm
from aeris.db.session import session_scope
from aeris.ids import new_id
from aeris.jobs.events import EventBus
from aeris.jobs.runner import JobRunner
from aeris.storage.workspace import ProjectPaths, Workspace, read_json, slugify, write_json


class AppContext:
    def __init__(self, workspace: Path | None = None, settings: Settings | None = None, job_mode: str | None = None):
        self.settings = settings or get_settings()
        self.workspace = Workspace(workspace or self.settings.workspace)
        self.workspace.init()
        self.db_path = self.workspace.db_path
        self.bus = EventBus(self.db_path)
        self._runner: JobRunner | None = None
        self._job_mode = job_mode
        self._runner_lock = threading.Lock()
        self.agent_tasks: dict[str, Any] = {}

    @property
    def runner(self) -> JobRunner:
        with self._runner_lock:
            if self._runner is None:
                self._runner = JobRunner(self.settings.workers, mode=self._job_mode)
            return self._runner

    def shutdown(self) -> None:
        if self._runner:
            self._runner.shutdown()

    # ---------------------------------------------------------------- projects
    def create_project(self, name: str, description: str | None = None, seed: int = 42) -> dbm.Project:
        slug = slugify(name)
        with session_scope(self.db_path) as s:
            base, i = slug, 1
            while s.exec(select(dbm.Project).where(dbm.Project.slug == slug)).first():
                i += 1
                slug = f"{base}-{i}"
            pj = dbm.Project(id=new_id("pj"), slug=slug, name=name, description=description, seed=seed)
            s.add(pj)
        paths = ProjectPaths(self.workspace.project_dir(slug))
        paths.init()
        cfg = ProjectConfig(seed=seed)
        cfg.save(paths.config_path)
        return pj

    def find_project(self, key: str) -> dbm.Project:
        with session_scope(self.db_path) as s:
            pj = s.get(dbm.Project, key) or s.exec(select(dbm.Project).where(dbm.Project.slug == key)).first() \
                or s.exec(select(dbm.Project).where(dbm.Project.name == key)).first()
            if pj is None or pj.deleted:
                raise AerisError(ErrorCode.UNKNOWN_ID, f"project {key!r} not found")
            return pj

    def project(self, key: str) -> ProjectCtx:
        return ProjectCtx(self, self.find_project(key))

    def list_projects(self) -> list[dbm.Project]:
        with session_scope(self.db_path) as s:
            return list(s.exec(select(dbm.Project).where(dbm.Project.deleted == False)).all())  # noqa: E712


class ProjectCtx:
    def __init__(self, app: AppContext, project: dbm.Project):
        self.app = app
        self.project = project
        self.paths = ProjectPaths(app.workspace.project_dir(project.slug))
        self.paths.init()
        self.config = ProjectConfig.load(self.paths.config_path)
        self.seed = self.config.seed

    @property
    def id(self) -> str:
        return self.project.id

    @property
    def db_path(self) -> Path:
        return self.app.db_path

    # ---------------------------------------------------------------- datasets
    def dataset_row(self, ds_id: str) -> dbm.DatasetVersion:
        with session_scope(self.db_path) as s:
            row = s.get(dbm.DatasetVersion, ds_id)
        if row is None or row.project_id != self.id:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"dataset version {ds_id!r} not found in project",
                           hint=f"known: {[d.id for d in self.list_datasets()][-10:]}")
        return row

    def list_datasets(self) -> list[dbm.DatasetVersion]:
        with session_scope(self.db_path) as s:
            return list(s.exec(select(dbm.DatasetVersion).where(dbm.DatasetVersion.project_id == self.id)
                               .order_by(dbm.DatasetVersion.created_at)).all())  # type: ignore[arg-type]

    def frame(self, ds_id: str) -> pl.DataFrame:
        return _read_parquet_cached(self.dataset_row(ds_id).path)

    def pandas(self, ds_id: str) -> pd.DataFrame:
        from aeris.data.io import to_pandas

        return to_pandas(self.frame(ds_id))

    def add_dataset(self, df: pl.DataFrame, name: str, parent_id: str | None, ops: list) -> dbm.DatasetVersion:
        from aeris.data.io import store_dataset

        ds_id = new_id("ds")
        st = store_dataset(df, self.paths.datasets / ds_id)
        row = dbm.DatasetVersion(id=ds_id, project_id=self.id, parent_id=parent_id, name=name, path=st.path,
                                 sha256=st.sha256, n_rows=st.n_rows, n_cols=st.n_cols, columns_json=st.schema_,
                                 ops_json=ops)
        write_json(self.paths.datasets / ds_id / "meta.json", row.model_dump(mode="json"))
        with session_scope(self.db_path) as s:
            s.add(row)
        return row

    # ---------------------------------------------------------------- artifacts
    def add_artifact(self, kind: str, path: Path | str, mime: str = "application/json", meta: dict | None = None,
                     run_id: str | None = None, id_prefix: str = "ar", artifact_id: str | None = None) -> dbm.Artifact:
        aid = artifact_id or new_id(id_prefix)  # type: ignore[arg-type]
        row = dbm.Artifact(id=aid, project_id=self.id, run_id=run_id, kind=kind, path=str(path), mime=mime,
                           meta_json=meta or {})
        with session_scope(self.db_path) as s:
            s.add(row)
        return row

    def artifact(self, aid: str) -> dbm.Artifact:
        with session_scope(self.db_path) as s:
            row = s.get(dbm.Artifact, aid)
        if row is None or row.project_id != self.id:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"artifact {aid!r} not found")
        return row

    def save_json_artifact(self, kind: str, obj: Any, run_id: str | None = None, subdir: str = "artifacts",
                           meta: dict | None = None) -> dbm.Artifact:
        aid = new_id("ar")
        path = self.paths.root / subdir / f"{aid}.json"
        write_json(path, obj)
        return self.add_artifact(kind, path, meta=meta, run_id=run_id, artifact_id=aid)

    def load_json_artifact(self, aid: str) -> Any:
        return read_json(Path(self.artifact(aid).path))

    # ---------------------------------------------------------------- profile cache
    def profile(self, ds_id: str, target: str | None) -> tuple[Any, str]:
        """Return (DatasetProfile, artifact_id), cached per (dataset, target)."""
        from aeris.data.profile import DatasetProfile, profile_dataset

        key = f"{ds_id}:{target}"
        with session_scope(self.db_path) as s:
            rows = s.exec(select(dbm.Artifact).where(dbm.Artifact.project_id == self.id,
                                                     dbm.Artifact.kind == "profile")).all()
            for r in rows:
                if (r.meta_json or {}).get("key") == key and Path(r.path).exists():
                    return DatasetProfile.model_validate(read_json(Path(r.path))), r.id
        prof = profile_dataset(self.frame(ds_id), target, seed=self.seed)
        aid = new_id("ar")
        path = self.paths.profiles / f"{aid}.json"
        write_json(path, prof.model_dump(mode="json"))
        self.add_artifact("profile", path, meta={"key": key, "dataset_version_id": ds_id, "target": target},
                          artifact_id=aid)
        return prof, aid

    # ---------------------------------------------------------------- splits
    def save_split(self, ds_id: str, spec: dict, train_idx: list[int], holdout_idx: list[int],
                   folds: list, warnings: list[str]) -> dbm.Split:
        sp_id = new_id("sp")
        d = self.paths.splits / sp_id
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "train.npy", np.asarray(train_idx, dtype=np.int64))
        np.save(d / "holdout.npy", np.asarray(holdout_idx, dtype=np.int64))
        write_json(d / "folds.json", folds)
        write_json(d / "meta.json", {"spec": spec, "warnings": warnings, "dataset_version_id": ds_id})
        row = dbm.Split(id=sp_id, project_id=self.id, dataset_version_id=ds_id, spec_json=spec,
                        seed=spec.get("seed", self.seed))
        with session_scope(self.db_path) as s:
            s.add(row)
        return row

    def split_row(self, sp_id: str) -> dbm.Split:
        with session_scope(self.db_path) as s:
            row = s.get(dbm.Split, sp_id)
        if row is None or row.project_id != self.id:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"split {sp_id!r} not found")
        return row

    def split_train(self, sp_id: str) -> tuple[np.ndarray, list]:
        d = self.paths.splits / sp_id
        return np.load(d / "train.npy"), read_json(d / "folds.json")

    def _split_holdout(self, sp_id: str) -> np.ndarray:
        """Guarded: only evaluate_holdout / finalize after holdout evaluation may call this (guardrail 1)."""
        return np.load(self.paths.splits / sp_id / "holdout.npy")

    # ---------------------------------------------------------------- pipelines
    def save_pipeline(self, pl_id: str, version: int, ds_id: str, steps: list[dict], name: str | None) -> dbm.Pipeline:
        d = self.paths.pipelines / pl_id
        d.mkdir(parents=True, exist_ok=True)
        write_json(d / f"v{version}.json", {"id": pl_id, "version": version, "dataset_version_id": ds_id,
                                            "name": name, "steps": steps})
        row = dbm.Pipeline(id=pl_id, project_id=self.id, dataset_version_id=ds_id, version=version, name=name,
                           steps_json=steps)
        with session_scope(self.db_path) as s:
            s.add(row)
        return row

    def pipeline(self, pl_id: str, version: int | None = None) -> dbm.Pipeline:
        with session_scope(self.db_path) as s:
            q = select(dbm.Pipeline).where(dbm.Pipeline.id == pl_id, dbm.Pipeline.project_id == self.id)
            rows = list(s.exec(q).all())
        if not rows:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"pipeline {pl_id!r} not found")
        if version is None:
            return max(rows, key=lambda r: r.version)
        for r in rows:
            if r.version == version:
                return r
        raise AerisError(ErrorCode.UNKNOWN_ID, f"pipeline {pl_id} has no version {version}")

    # ---------------------------------------------------------------- trials / models
    def trial(self, tr_id: str) -> dbm.Trial:
        with session_scope(self.db_path) as s:
            row = s.get(dbm.Trial, tr_id)
        if row is None or row.project_id != self.id:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"trial {tr_id!r} not found")
        return row

    def save_trial(self, row: dbm.Trial) -> None:
        with session_scope(self.db_path) as s:
            s.merge(row)

    def model_version(self, mv_id: str) -> dbm.ModelVersion:
        with session_scope(self.db_path) as s:
            row = s.get(dbm.ModelVersion, mv_id)
        if row is None or row.project_id != self.id:
            raise AerisError(ErrorCode.UNKNOWN_ID, f"model version {mv_id!r} not found")
        return row

    # ---------------------------------------------------------------- run state
    def run_dir(self, run_id: str) -> Path:
        d = self.paths.runs / run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def load_state(self, run_id: str) -> RunState:
        p = self.run_dir(run_id) / "state.json"
        if not p.exists():
            raise AerisError(ErrorCode.UNKNOWN_ID, f"run {run_id!r} has no state")
        return RunState.load(p)

    def save_state(self, st: RunState) -> None:
        st.save(self.run_dir(st.run_id) / "state.json")
        with session_scope(self.db_path) as s:
            row = s.get(dbm.Run, st.run_id)
            if row:
                row.phase = str(st.phase)
                row.status = st.status
                row.task_json = st.task.model_dump(mode="json") if st.task else None
                row.cost_usd = st.used.llm_usd
                row.best_model_version_id = st.final_model_version_id
                row.dataset_version_id = st.dataset_version_id or row.dataset_version_id
                s.add(row)

    def manual_run(self, dataset_version_id: str | None = None) -> RunState:
        """Pseudo-run used for manual tool calls (docs/02 §2.3); one per project."""
        rid = f"rn_manual_{self.project.slug.replace('-', '_')}"
        p = self.run_dir(rid) / "state.json"
        if p.exists():
            st = RunState.load(p)
            if dataset_version_id and not st.dataset_version_id:
                st.dataset_version_id = dataset_version_id
            return st
        st = RunState(run_id=rid, project_id=self.id, mode="manual", goal="manual session",
                      dataset_version_id=dataset_version_id, status="running")
        with session_scope(self.db_path) as s:
            if not s.get(dbm.Run, rid):
                s.add(dbm.Run(id=rid, project_id=self.id, mode="manual", status="running", phase=str(st.phase),
                              goal_text="manual session", dataset_version_id=dataset_version_id or ""))
        self.save_state(st)
        return st


@lru_cache(maxsize=16)
def _read_parquet_cached(path: str) -> pl.DataFrame:
    return pl.read_parquet(path)


_APP: AppContext | None = None
_APP_LOCK = threading.Lock()


def get_app() -> AppContext:
    global _APP
    with _APP_LOCK:
        if _APP is None:
            _APP = AppContext()
        return _APP


def set_app(app: AppContext | None) -> None:
    global _APP
    with _APP_LOCK:
        _APP = app


def dumps(obj: Any) -> str:
    return json.dumps(obj, default=str)
