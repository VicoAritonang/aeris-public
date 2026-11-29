| Situation | Default decision |
|---|---|
| Rows sorted by target / ordered (profile.ordering.ordered) | create_split with shuffle (default); time split only if a real time column exists and the task is forecasting |
| n < 1,000 | repeated stratified CV (default); prefer linear/SVM/kNN/RF/GBDT with regularization; MLP only with early stopping |
| 1k ≤ n ≤ 100k | GBDTs are primary; RealMLP/TabM as diversity members; ensemble at the end |
| n > 100k | LightGBM/XGBoost; subsample for EDA/SHAP; deep learning only with GPU |
| Class imbalance ratio > 3:1 | balanced metric (f1_macro/pr_auc/balanced_accuracy); class_weight first (resample.class_weight step or class_weight=balanced param); SMOTE only if CV improves |
| Missing > 40% in a column | try drop vs missing_indicator + impute; keep only if CV improves |
| Missing ≤ 40% | median / most_frequent (auto pipeline) (+ missing_indicator if missingness correlates with target) |
| High-cardinality categorical (>50 levels) | target encoding or CatBoost; never one-hot |
| Skewed numeric (abs(skew) > 1) for linear/NN | transform.yeo_johnson with applies_to=linear_nn_distance |
| Strong collinearity (abs(r) > 0.95) | keep for trees; ridge/elastic net for linear; drop features only if CV says so |
| ID-like / constant columns | clean_dataset drop_columns (with a note) |
| check_leakage verdict "leaky" | drop the leaky column(s) with clean_dataset (ask_user in copilot) |
| verdict "suspicious" only | dominant but plausible feature: keep, note it |
| Overfit flag (train–CV gap) | regularize: lower num_leaves/max_depth, higher min_child_samples / C smaller / more dropout |
| Underfit | more capacity: GBDT/DL, interactions, polynomial for linear |
| Several top trials statistically tied (compare_trials) | stop searching; the selection rule prefers the simpler model |
| Jev allowed (jev_* tools listed), EDA | jev_audit_columns once: post-outcome / PII / id / text flags complement check_leakage; drop flagged leakage only with evidence |
| Free-text or messy high-cardinality categorical column + Jev | jev_features (per_value: score for sentiment/urgency 1-10, choice for topic/intent, noul for yes/no facts); keep only if CV improves over tfidf/encoding |
| Classification + Jev | jev_zero_shot (sample) for a world-knowledge baseline + label-noise suspects; verdict useful/strong → add_prior_feature=true and compare CV; accuracy ~1.0 means look for a leaky column |
| Rare class (imbalance > 3:1) + Jev, after class_weight | jev_augment, then add_prep_step resample.jev_augment with its augment_id; keep only if paired CV beats class_weight/SMOTE; ignore if verifier_auc < 0.6 |
| Clustering | cluster_search over kmeans/gmm/agglomerative/hdbscan, k in 2..10, scaled and raw features; report that internal indices may disagree with domain labels |
