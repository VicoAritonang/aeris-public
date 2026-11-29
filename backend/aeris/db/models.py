"""SQLModel metadata tables (docs/09 §2)."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, Column
from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    return datetime.now(UTC)


def _json(default: Any = None) -> Any:
    return Field(default=default if default is not None else None, sa_column=Column(JSON))


class Project(SQLModel, table=True):
    id: str = Field(primary_key=True)
    slug: str = Field(index=True, unique=True)
    name: str
    description: str | None = None
    seed: int = 42
    config_json: dict | None = _json({})
    deleted: bool = False
    created_at: datetime = Field(default_factory=utcnow)


class DatasetVersion(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    parent_id: str | None = None
    name: str
    path: str
    sha256: str
    n_rows: int
    n_cols: int
    columns_json: list | None = _json([])
    ops_json: list | None = _json([])
    created_at: datetime = Field(default_factory=utcnow)


class Artifact(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    run_id: str | None = Field(default=None, index=True)
    kind: str
    path: str
    mime: str = "application/octet-stream"
    meta_json: dict | None = _json({})
    created_at: datetime = Field(default_factory=utcnow)


class Split(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    dataset_version_id: str
    spec_json: dict | None = _json({})
    seed: int = 42
    created_at: datetime = Field(default_factory=utcnow)


class Pipeline(SQLModel, table=True):
    pk: int | None = Field(default=None, primary_key=True)
    id: str = Field(index=True)
    project_id: str = Field(index=True)
    dataset_version_id: str
    version: int
    name: str | None = None
    steps_json: list | None = _json([])
    created_at: datetime = Field(default_factory=utcnow)


class Run(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    mode: str
    status: str
    phase: str
    goal_text: str
    dataset_version_id: str
    task_json: dict | None = _json(None)
    budgets_json: dict | None = _json({})
    cost_usd: float = 0.0
    best_model_version_id: str | None = None
    error: str | None = None
    started_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime | None = None


class Trial(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    run_id: str | None = Field(default=None, index=True)
    split_id: str | None = None
    pipeline_id: str | None = None
    pipeline_version: int | None = None
    family: str
    params_json: dict | None = _json({})
    operator: str = "manual"
    parent_trial_id: str | None = None
    status: str
    primary_metric: str | None = None
    cv_mean: float | None = None
    cv_std: float | None = None
    cv_json: dict | None = _json({})
    train_json: dict | None = _json({})
    flags_json: list | None = _json([])
    extra_json: dict | None = _json({})
    fit_time_s: float | None = None
    rationale: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class Study(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    run_id: str | None = None
    family: str
    space_json: list | None = _json([])
    trial_ids_json: list | None = _json([])
    best_trial_id: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class ModelVersion(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    trial_id: str
    run_id: str | None = None
    refit_on: str = "train"
    signature_json: dict | None = _json({})
    metrics_json: dict | None = _json({})
    holdout_json: dict | None = _json(None)
    paths_json: dict | None = _json({})
    stage: str = "candidate"
    created_at: datetime = Field(default_factory=utcnow)


class Deployment(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str = Field(index=True)
    model_version_id: str
    target: str
    status: str
    url: str | None = None
    image_tag: str | None = None
    path: str | None = None
    port: int | None = None
    pid: int | None = None
    created_at: datetime = Field(default_factory=utcnow)


class Event(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    channel: str = Field(index=True)  # run id or job id
    seq: int = Field(index=True)
    ts: datetime = Field(default_factory=utcnow)
    type: str
    payload_json: dict | None = _json({})


class JournalRow(SQLModel, table=True):
    id: int | None = Field(default=None, primary_key=True)
    run_id: str = Field(index=True)
    seq: int
    phase: str
    actor: str
    kind: str
    tool: str | None = None


class LLMCall(SQLModel, table=True):
    id: str = Field(primary_key=True)
    run_id: str | None = Field(default=None, index=True)
    role: str
    provider: str
    model: str
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    latency_ms: float = 0.0
    cache_hit: bool = False
    prompt_version: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class Approval(SQLModel, table=True):
    id: str = Field(primary_key=True)
    run_id: str = Field(index=True)
    tool: str
    input_json: dict | None = _json({})
    rationale: str | None = None
    status: str = "pending"  # pending|approved|rejected|edited
    edited_input_json: dict | None = _json(None)
    comment: str | None = None
    created_at: datetime = Field(default_factory=utcnow)


class Job(SQLModel, table=True):
    id: str = Field(primary_key=True)
    project_id: str | None = None
    run_id: str | None = None
    kind: str
    status: str  # queued|running|done|failed|cancelled
    progress: float = 0.0
    result_json: dict | None = _json(None)
    error_json: dict | None = _json(None)
    created_at: datetime = Field(default_factory=utcnow)
    ended_at: datetime | None = None
