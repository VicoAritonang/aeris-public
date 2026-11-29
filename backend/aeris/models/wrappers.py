"""Estimator wrappers: GBDT inner-validation early stopping, balanced sample weights (docs/05)."""

from __future__ import annotations

import inspect
from typing import Any

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight


def _supports_sample_weight(est: Any) -> bool:
    try:
        return "sample_weight" in inspect.signature(est.fit).parameters
    except (TypeError, ValueError):
        return False


class _Base(BaseEstimator):
    _estimator_type: str

    def predict(self, X):
        return self.model_.predict(X)


class GBDTEarlyStopping(_Base):
    """Fit a GBDT with early stopping on an inner 10% split of the TRAINING data (never the CV validation fold).

    `kind` in {"lightgbm","xgboost","catboost"}. For small data (n<min_rows) early stopping is skipped.
    """

    def __init__(self, estimator=None, kind: str = "lightgbm", is_classifier: bool = True, patience: int = 100,
                 inner_fraction: float = 0.1, min_rows: int = 500, balanced: bool = False, random_state: int = 42):
        self.estimator = estimator
        self.kind = kind
        self.is_classifier = is_classifier
        self.patience = patience
        self.inner_fraction = inner_fraction
        self.min_rows = min_rows
        self.balanced = balanced
        self.random_state = random_state

    def fit(self, X, y, sample_weight=None):
        X = np.asarray(X, dtype=np.float32) if not hasattr(X, "iloc") else X
        y = np.asarray(y)
        if self.is_classifier:
            self.classes_ = np.unique(y)
        sw = sample_weight
        if self.balanced and self.is_classifier:
            sw = compute_sample_weight("balanced", y)
        est = clone(self.estimator)
        n = len(y)
        self.best_iteration_ = None
        if n >= self.min_rows:
            strat = y if self.is_classifier and np.unique(y, return_counts=True)[1].min() >= 2 else None
            idx = np.arange(n)
            tr, va = train_test_split(idx, test_size=self.inner_fraction, random_state=self.random_state, stratify=strat)
            Xtr, Xva = (X[tr], X[va]) if not hasattr(X, "iloc") else (X.iloc[tr], X.iloc[va])
            swtr = sw[tr] if sw is not None else None
            if self.kind == "lightgbm":
                import lightgbm as lgb

                est.fit(Xtr, y[tr], sample_weight=swtr, eval_set=[(Xva, y[va])],
                        callbacks=[lgb.early_stopping(self.patience, verbose=False)])
                self.best_iteration_ = int(est.best_iteration_ or est.n_estimators)
            elif self.kind == "xgboost":
                est.set_params(early_stopping_rounds=self.patience)
                est.fit(Xtr, y[tr], sample_weight=swtr, eval_set=[(Xva, y[va])], verbose=False)
                self.best_iteration_ = int(getattr(est, "best_iteration", est.n_estimators) or est.n_estimators) + 1
            elif self.kind == "catboost":
                est.fit(Xtr, y[tr], sample_weight=swtr, eval_set=(Xva, y[va]), early_stopping_rounds=self.patience,
                        verbose=False)
                self.best_iteration_ = int(est.get_best_iteration() or 0) + 1
            # refit on all training rows with the found number of iterations
            final = clone(self.estimator)
            key = {"lightgbm": "n_estimators", "xgboost": "n_estimators", "catboost": "iterations"}[self.kind]
            final.set_params(**{key: max(10, self.best_iteration_ or 0)})
            self._fit_plain(final, X, y, sw)
            self.model_ = final
        else:
            est2 = clone(self.estimator)
            key = {"lightgbm": "n_estimators", "xgboost": "n_estimators", "catboost": "iterations"}[self.kind]
            cur = est2.get_params()[key]
            est2.set_params(**{key: min(cur, 300)})
            self._fit_plain(est2, X, y, sw)
            self.model_ = est2
        if self.kind == "xgboost" and self.model_.get_params().get("device") not in (None, "cpu"):
            self.model_.set_params(device="cpu")  # GPU-trained boosters predict on CPU: portable bundles (ADR-0011)
        self.n_features_in_ = X.shape[1]
        return self

    def _fit_plain(self, est, X, y, sw):
        if self.kind == "catboost":
            est.fit(X, y, sample_weight=sw, verbose=False)
        elif self.kind == "xgboost":
            est.set_params(early_stopping_rounds=None)
            est.fit(X, y, sample_weight=sw, verbose=False)
        else:
            est.fit(X, y, sample_weight=sw)

    def predict(self, X):
        p = self.model_.predict(X)
        return np.asarray(p).ravel()

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_


class GBDTClassifier(ClassifierMixin, GBDTEarlyStopping):
    pass


class GBDTRegressor(RegressorMixin, GBDTEarlyStopping):
    pass


class BalancedWeights(ClassifierMixin, BaseEstimator):
    """Pass balanced sample weights to an estimator that supports sample_weight."""

    def __init__(self, estimator=None):
        self.estimator = estimator

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        self.model_ = clone(self.estimator)
        if _supports_sample_weight(self.model_):
            self.model_.fit(X, y, sample_weight=compute_sample_weight("balanced", y))
        else:
            self.model_.fit(X, y)
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict(self, X):
        return self.model_.predict(X)

    def predict_proba(self, X):
        return self.model_.predict_proba(X)

    @property
    def feature_importances_(self):
        return self.model_.feature_importances_

    @property
    def coef_(self):
        return self.model_.coef_


def unwrap(est: Any) -> Any:
    """Return the innermost fitted estimator (for ONNX/SHAP)."""
    seen = 0
    while seen < 5:
        seen += 1
        if hasattr(est, "model_"):
            est = est.model_
        elif hasattr(est, "regressor_"):
            break
        else:
            break
    return est
