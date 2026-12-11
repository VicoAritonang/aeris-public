/** Which job animation (components/JobGlyph) plays for a tool (docs/07) or a phase (docs/06). */
export type Scene = 'scan' | 'plot' | 'leak' | 'split' | 'pipe' | 'train' | 'cluster' | 'eval' | 'explain' | 'ship' | 'report' | 'orbit'

/** Tool name → scene. Unknown tools get the orbit loader. */
export const TOOL_SCENE: Record<string, Scene> = {
  load_dataset: 'scan', clean_dataset: 'scan', profile_dataset: 'scan',
  render_plots: 'plot', analyze_plots: 'plot',
  check_leakage: 'leak',
  set_task: 'split', create_split: 'split',
  create_pipeline: 'pipe', add_prep_step: 'pipe', remove_prep_step: 'pipe', replace_prep_step: 'pipe', preview_pipeline: 'pipe',
  list_models: 'train', train_candidate: 'train', tune_candidate: 'train', build_ensemble: 'train',
  cluster_search: 'cluster',
  diagnose_trial: 'eval', compare_trials: 'eval', optimize_threshold: 'eval', evaluate_holdout: 'eval',
  explain_model: 'explain',
  finalize_model: 'ship', export_model: 'ship', deploy_model: 'ship',
  generate_report: 'report', write_note: 'report', present: 'report',
}

/** Phase → scene for the larger "now" panel. */
export const PHASE_SCENE: Record<string, Scene> = {
  UNDERSTAND: 'scan', EDA: 'plot', PREPARE: 'pipe', BASELINE: 'train', SEARCH: 'cluster', REFINE: 'eval', FINALIZE: 'eval', REPORT: 'report',
}

export function sceneFor(tool?: string, phase?: string): Scene {
  return (tool && TOOL_SCENE[tool]) || (phase && PHASE_SCENE[phase]) || 'orbit'
}
