/**
 * Plain-language explanations of the agent's phases and tools (from docs/06 §2 and docs/07).
 * Shown as tooltips so users learn how a run works while it happens.
 */

export const PHASE_INFO: Record<string, { title: string; what: string }> = {
  UNDERSTAND: { title: 'Understand', what: 'Reads your goal and the data, then defines the task: target column, problem type and metric.' },
  EDA: { title: 'Explore', what: 'Profiles every column, renders the standard plots, reads them, and checks for leakage.' },
  PREPARE: { title: 'Prepare', what: 'Cleans data, creates the train/holdout split and builds the preprocessing pipeline.' },
  BASELINE: { title: 'Baseline', what: 'Trains a dummy model plus diverse families (linear, tree ensembles, GBDT…) as a reference.' },
  SEARCH: { title: 'Search', what: 'Improves the best candidates with tree search, tuning and ensembles until the budget or patience runs out.' },
  REFINE: { title: 'Refine', what: 'Optional: fixes issues the critic flagged, such as overfitting or poor calibration.' },
  FINALIZE: { title: 'Finalize', what: 'Commits to one model, scores it once on the untouched holdout and exports it (joblib + ONNX).' },
  REPORT: { title: 'Report', what: 'Writes the report. Every number in it comes from the data, never from the LLM.' },
}

export const TOOL_INFO: Record<string, string> = {
  load_dataset: 'Loads a file into a new immutable dataset version.',
  clean_dataset: 'Applies deterministic cleaning (drop duplicates, cast types…) and saves a new version.',
  profile_dataset: 'Computes per-column stats: types, missing values, distributions, correlations.',
  render_plots: 'Draws the standard EDA plots (distributions, correlations, target relations…).',
  analyze_plots: 'A vision model reads the plots and turns what it sees into findings.',
  check_leakage: 'Looks for columns that leak the answer (IDs, post-outcome fields, near-perfect predictors).',
  set_task: 'Fixes the target column, task type and primary metric.',
  create_pipeline: 'Starts the preprocessing pipeline (imputation, encoding, scaling…).',
  add_prep_step: 'Adds a preprocessing step to the pipeline.',
  remove_prep_step: 'Removes a preprocessing step.',
  replace_prep_step: 'Swaps a preprocessing step for another one.',
  preview_pipeline: 'Runs the pipeline on a sample to check the output is finite and NaN-free.',
  create_split: 'Splits data into training folds and a holdout that stays locked until the end.',
  list_models: 'Lists the model families available for this task.',
  train_candidate: 'Trains one model with cross-validation and records its scores.',
  tune_candidate: 'Searches hyperparameters for a promising model family.',
  build_ensemble: 'Combines the best models into an ensemble.',
  cluster_search: 'Tries clustering algorithms and numbers of clusters.',
  diagnose_trial: 'Checks a model for overfitting, underfitting and calibration issues.',
  compare_trials: 'Tests whether one model is meaningfully better than another (same folds).',
  explain_model: 'Explains predictions with SHAP feature importance.',
  optimize_threshold: 'Tunes the decision threshold for binary classification.',
  evaluate_holdout: 'Scores the final model once on the holdout data it has never seen.',
  finalize_model: 'Refits the chosen model on the full training split.',
  export_model: 'Exports the model (joblib, ONNX with a parity check).',
  generate_report: 'Writes the run report.',
  deploy_model: 'Serves the model as an API, a Docker image or a zip bundle.',
  ask_user: 'Asks you a question when the goal is ambiguous.',
  write_note: 'Records an insight for the report.',
  advance_phase: 'Moves the run to the next phase once its exit criteria are met.',
  finish: 'Ends the run.',
  run_python: 'Runs sandboxed Python (disabled unless you allow it).',
  present: 'Opens a workspace panel and points you at a result worth a look.',
}

export const MODE_INFO = {
  auto: { label: 'Auto', what: 'The agent plans and runs every step. You follow along in the notebook.' },
  assisted: { label: 'Assisted', what: 'The agent does the routine work and stops for your sign-off at the standard checkpoints.' },
  copilot: { label: 'Copilot', what: 'The agent proposes each step. You approve, edit or reject it.' },
  manual: { label: 'Manual', what: 'You call the tools yourself. The agent only advises.' },
} as const
