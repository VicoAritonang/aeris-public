"""Run state shared by tools, executor and agent (docs/02 §4)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from aeris.core.types import Metric, Phase, TaskType

Mode = Literal["auto", "assisted", "copilot", "manual"]
RunStatus = Literal["created", "running", "paused", "awaiting_approval", "done", "failed", "cancelled"]


class TaskSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    target: str | None
    task_type: TaskType
    primary_metric: Metric
    secondary_metrics: list[Metric] = Field(default_factory=list)
    positive_class: str | None = None
    n_clusters: int | None = None
    time_column: str | None = None
    group_column: str | None = None
    feature_columns: list[str] | None = None
    evaluation_only_label: str | None = None
    classes: list[str] | None = None  # resolved at set_task (sorted string labels)


class Budgets(BaseModel):
    max_llm_usd: float = 1.0
    max_wall_minutes: float = 30
    max_trials: int = 60
    max_tool_errors: int = 15
    patience: int = 3
    min_delta: float = 0.002


class BudgetUsage(BaseModel):
    llm_usd: float = 0.0
    wall_minutes: float = 0.0
    trials: int = 0
    tool_errors: int = 0
    rounds_without_improvement: int = 0


class Finding(BaseModel):
    id: str
    source: str  # profile | analyze_plots | check_leakage | critic | diagnose
    statement: str
    evidence: str = ""
    severity: Literal["info", "warn", "critical"] = "info"
    confidence: float = 1.0
    status: Literal["open", "addressed", "dismissed"] = "open"
    note: str | None = None


class SearchNode(BaseModel):
    trial_id: str
    parent_trial_id: str | None
    operator: str
    family: str
    pipeline_id: str | None
    pipeline_version: int | None
    status: str
    cv_mean: float | None
    cv_std: float | None
    train_score: float | None = None
    fit_time_s: float | None = None
    flags: list[str] = Field(default_factory=list)
    children: int = 0
    params: dict = Field(default_factory=dict)
    is_ensemble: bool = False
    n_features: int | None = None
    predict_ms_per_1k: float | None = None


class RunState(BaseModel):
    run_id: str
    project_id: str
    mode: Mode = "auto"
    phase: Phase = Phase.UNDERSTAND
    status: RunStatus = "created"
    goal: str = ""
    task: TaskSpec | None = None
    dataset_version_id: str | None = None
    original_dataset_version_id: str | None = None
    profile_artifact_id: str | None = None
    split_id: str | None = None
    pipeline_ids: list[str] = Field(default_factory=list)
    current_pipeline_id: str | None = None
    budgets: Budgets = Field(default_factory=Budgets)
    used: BudgetUsage = Field(default_factory=BudgetUsage)
    search_tree: list[SearchNode] = Field(default_factory=list)
    findings: list[Finding] = Field(default_factory=list)
    plot_ids: list[str] = Field(default_factory=list)
    analyzed_plots: bool = False
    leakage_checked: bool = False
    leakage_verdict: str | None = None
    best_trial_id: str | None = None
    best_score_history: list[float] = Field(default_factory=list)
    final_model_version_id: str | None = None
    holdout_opened: bool = False
    holdout_report: dict | None = None
    exported: bool = False
    report_artifact_id: str | None = None
    errors: int = 0
    repair_counters: dict[str, int] = Field(default_factory=dict)
    seen_call_hashes: list[str] = Field(default_factory=list)
    user_directives: list[str] = Field(default_factory=list)
    story_so_far: str = ""
    journal_seq: int = 0
    step_count: int = 0
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    target_score: float | None = None
    allow: dict = Field(default_factory=dict)
    llm_preset: str | None = None  # default | free | jev | offline (None = project/global setting)
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    notes: list[str] = Field(default_factory=list)
    clustering_result: dict | None = None
    phase_history: list[dict] = Field(default_factory=list)
    dummy_score: float | None = None
    critic_blocks: int = 0
    # actions the critic required before the next phase change; cleared when done, on phase change or after 2 failures
    critic_requirements: list[dict] = Field(default_factory=list)
    # assisted mode: review gates a person has signed off (aeris.standards.GATES)
    gates_passed: list[str] = Field(default_factory=list)
    # `present` calls per phase (the agent steering the workspace view; capped per phase)
    presents: dict[str, int] = Field(default_factory=dict)
    error: str | None = None

    def ok_nodes(self) -> list[SearchNode]:
        return [n for n in self.search_tree if n.status == "ok" and n.cv_mean is not None]

    def node(self, trial_id: str) -> SearchNode | None:
        return next((n for n in self.search_tree if n.trial_id == trial_id), None)

    def save(self, path: Path) -> None:
        from aeris.storage.workspace import atomic_write_text

        atomic_write_text(path, self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: Path) -> RunState:
        return cls.model_validate_json(path.read_text(encoding="utf-8"))
