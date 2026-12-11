/**
 * View-model shapes of free-form JSON responses (run state, journal, profile, events).
 * Request/route typing comes from the generated `schema.d.ts`; these mirror backend Pydantic models
 * (aeris.core.state, aeris.core.journal, aeris.data.profile) for documents returned as plain dicts.
 */

export type Phase = 'UNDERSTAND' | 'EDA' | 'PREPARE' | 'BASELINE' | 'SEARCH' | 'REFINE' | 'FINALIZE' | 'REPORT' | 'DONE' | 'FAILED' | 'CANCELLED'

export interface Project {
  id: string
  slug: string
  name: string
  description?: string | null
  seed: number
  created_at: string
  n_datasets: number
  n_runs: number
  production_model_version_id?: string | null
  config?: Record<string, unknown>
}

export interface DatasetVersion {
  id: string
  project_id: string
  parent_id?: string | null
  name: string
  sha256: string
  n_rows: number
  n_cols: number
  columns_json: { name: string; dtype: string }[]
  ops_json: Record<string, unknown>[]
  created_at: string
}

export interface ColumnProfile {
  name: string
  inferred_type: string
  dtype: string
  missing: number
  missing_pct: number
  unique: number
  unique_pct: number
  numeric?: Record<string, number | null> | null
  categorical?: { top: [string, number][]; rare_levels_count: number; entropy: number } | null
}

export interface DatasetProfile {
  n_rows: number
  n_cols: number
  memory_mb: number
  duplicate_rows: number
  conflicting_duplicates: number
  columns: ColumnProfile[]
  target?: { name: string; kind: string; class_counts?: Record<string, number>; imbalance_ratio?: number; suggested_task: string } | null
  correlations: { top_pairs: { a: string; b: string; value: number; method: string }[]; mutual_info: { feature: string; score: number }[] }
  ordering: { ordered: boolean; detail: string }
  suspected_ids: string[]
  suspected_leakage: { column: string; reason: string }[]
  warnings: string[]
}

export interface TaskSpec {
  target: string | null
  task_type: 'binary' | 'multiclass' | 'regression' | 'clustering'
  primary_metric: string
  classes?: string[] | null
  n_clusters?: number | null
  evaluation_only_label?: string | null
  time_column?: string | null
  group_column?: string | null
}

export interface Budgets {
  max_llm_usd: number
  max_wall_minutes: number
  max_trials: number
  max_tool_errors: number
  patience: number
  min_delta: number
}

export interface Usage {
  llm_usd: number
  wall_minutes: number
  trials: number
  tool_errors: number
  rounds_without_improvement: number
}

export interface Finding {
  id: string
  source: string
  statement: string
  evidence: string
  severity: 'info' | 'warn' | 'critical'
  status: 'open' | 'addressed' | 'dismissed'
  note?: string | null
}

export type RunMode = 'auto' | 'assisted' | 'copilot' | 'manual'

export interface RunInfo {
  id: string
  project_id: string
  mode: RunMode
  status: string
  phase: Phase
  goal: string
  goal_text: string
  task?: TaskSpec | null
  used?: Usage
  budgets?: Budgets
  best_trial_id?: string | null
  final_model_version_id?: string | null
  holdout?: HoldoutReport | null
  error?: string | null
  report_artifact_id?: string | null
  alive?: boolean
  started_at: string
  ended_at?: string | null
  pending_questions?: { question_id: string; question: string; options?: string[] | null }[]
  clustering?: { recommended: Record<string, unknown>; reason: string } | null
  dataset_version_id?: string | null
  split_id?: string | null
  current_pipeline_id?: string | null
  findings?: Finding[]
  phase_history?: { from: string; to: string; summary: string }[]
}

export interface HoldoutReport {
  scores: Record<string, number | null>
  ci95: Record<string, (number | null)[]>
  cv_scores: Record<string, number | null>
  cv_vs_holdout_gap: Record<string, number | null>
  gap_tolerance?: number | null
  gap_ok?: boolean | null
  n_holdout: number
}

export interface JournalEntry {
  seq: number
  ts: string
  phase: string
  actor: string
  kind: string
  tool?: string | null
  call_id?: string | null
  input?: Record<string, unknown> | null
  output_summary?: string | null
  output?: Record<string, unknown> | null
  rationale?: string | null
  ok?: boolean | null
  error?: { code: string; message: string; hint?: string | null } | null
  text?: string | null
}

export interface SearchNode {
  trial_id: string
  parent_trial_id?: string | null
  operator: string
  family: string
  status: string
  cv_mean?: number | null
  cv_std?: number | null
  train_score?: number | null
  fit_time_s?: number | null
  flags: string[]
  params: Record<string, unknown>
  is_ensemble: boolean
}

export interface Trial {
  id: string
  run_id?: string | null
  family: string
  status: string
  primary_metric?: string | null
  cv_mean?: number | null
  cv_std?: number | null
  cv_json?: Record<string, { mean: number | null; std: number | null; per_fold: (number | null)[] }>
  train_json?: Record<string, number>
  flags_json?: string[]
  params_json?: Record<string, unknown>
  operator: string
  parent_trial_id?: string | null
  fit_time_s?: number | null
  rationale?: string | null
  extra_json?: Record<string, unknown>
  pipeline_id?: string | null
  pipeline_version?: number | null
  created_at: string
}

export interface ModelVersion {
  id: string
  project_id: string
  trial_id: string
  run_id?: string | null
  stage: string
  signature_json: {
    task_type: string
    target?: string | null
    features: { name: string; dtype: 'number' | 'string'; nullable: boolean; min?: number; max?: number; categories?: string[]; example?: unknown }[]
    classes?: string[] | null
    threshold?: number | null
  }
  metrics_json: Record<string, { mean: number | null; std: number | null }>
  holdout_json?: HoldoutReport | null
  paths_json: Record<string, string>
  model_card?: string
  meta?: { selection_reason?: string; onnx?: { ok: boolean; method?: string; parity?: Record<string, unknown>; reason?: string } }
  trial?: { family: string; params: Record<string, unknown>; cv_mean?: number; cv_std?: number; primary_metric?: string }
  created_at: string
}

export interface Deployment {
  id: string
  model_version_id: string
  target: string
  status: string
  url?: string | null
  image_tag?: string | null
  path?: string | null
  port?: number | null
  created_at: string
  n_logged_predictions?: number
  log_tail?: string
  drift?: {
    n_rows: number
    features: { feature: string; type: string; psi: number; status: 'ok' | 'warn' | 'alert'; missing_rate: number; missing_rate_baseline: number }[]
    alerts: string[]
    warnings: string[]
    prediction_psi?: number
  }
}

export interface Approval {
  id: string
  run_id: string
  tool: string
  input_json: Record<string, unknown>
  rationale?: string | null
  status: string
}

export interface Artifact {
  id: string
  kind: string
  path: string
  mime: string
  meta_json: { kind?: string; caption?: string; plotly_json_path?: string | null; trial_id?: string }
  run_id?: string | null
  created_at: string
}

export interface ToolInfo {
  name: string
  group: string
  description: string
  input_schema: Record<string, unknown>
  allowed_phases: string[]
}

export type RunEvent =
  | { type: 'phase_changed'; seq: number; from: string; to: string; summary: string }
  | { type: 'tool_call_proposed'; seq: number; approval_id?: string; tool: string; input: Record<string, unknown>; rationale: string }
  | { type: 'tool_call_started'; seq: number; call_id: string; tool: string; input: Record<string, unknown>; actor?: string; rationale?: string }
  | { type: 'tool_progress'; seq: number; call_id: string; progress: number; message?: string }
  | { type: 'tool_call_finished'; seq: number; call_id: string; tool: string; ok: boolean; output_summary: string; error?: { code: string; message: string; hint?: string } }
  | { type: 'trial_scored'; seq: number; trial: Record<string, unknown> }
  | { type: 'llm_call'; seq: number; role: string; model: string; tokens_in: number; tokens_out: number; cost_usd: number; latency_ms: number }
  | { type: 'critic_review'; seq: number; verdict: string; issues: { severity: string; description: string }[]; summary: string }
  | { type: 'agent_message'; seq: number; text: string; kind: string; options?: string[] }
  | { type: 'budget'; seq: number; used: Usage; limits: Budgets }
  | { type: 'run_finished'; seq: number; status: string; best_model_version_id?: string }
  | ({ type: 'gate_opened'; seq: number } & GateInfo)
  | { type: 'gate_closed'; seq: number; approval_id: string; gate: string; decision: string; comment?: string | null }
  | { type: 'ui'; seq: number; action: 'open_panel' | 'present' | 'focus_gate'; panel?: StagePanel; ref_id?: string | null; narration?: string; call_id?: string; gate?: string; approval_id?: string }
  | { type: 'note_added'; seq: number; text: string }
  | { type: 'heartbeat' | 'pong'; seq?: number }

export type StagePanel = 'data' | 'plots' | 'findings' | 'pipeline' | 'leaderboard' | 'quality' | 'report'

export type CheckStatus = 'pass' | 'warn' | 'fail' | 'pending' | 'manual' | 'na'

export interface QualityCheck {
  id: string
  stage: string
  title: string
  status: CheckStatus
  evidence: string
  refs: string[]
}

export interface GateCandidate {
  trial_id: string
  family: string
  cv_mean?: number | null
  cv_std?: number | null
  operator: string
  flags: string[]
  is_best: boolean
}

export interface GateInfo {
  approval_id: string
  gate: 'framing' | 'data' | 'selection'
  title: string
  tool: string
  input: Record<string, unknown>
  rationale?: string
  checks: QualityCheck[]
  phase: string
  candidates?: GateCandidate[]
}

export interface NotebookCell {
  id: string
  seq: number
  ts: string
  phase: string
  type: 'tool' | 'note' | 'message' | 'review' | 'decision' | 'approval'
  actor: string
  call_id?: string
  tool?: string
  rationale?: string | null
  input?: Record<string, unknown> | null
  status?: 'running' | 'ok' | 'error'
  summary?: string | null
  error?: { code: string; message: string; hint?: string | null } | null
  output?: Record<string, unknown> | null
  has_full_output?: boolean
  duration_s?: number | null
  text?: string | null
}

export interface NotebookSection {
  id: string
  phase: string
  title: string
  crisp_dm?: string | null
  goal?: string | null
  cells: NotebookCell[]
  summary?: string | null
  exit_to?: string
  n_tools: number
  n_errors: number
}

export interface NotebookDoc {
  run_id: string
  phase: string
  status: string
  mode: RunMode
  goal: string
  sections: NotebookSection[]
  last_seq: number
  standards: QualityCheck[]
  standards_summary: { counts: Record<string, number>; passed: number; applicable: number; score: number | null }
  gates: string[]
  gates_passed: string[]
}
