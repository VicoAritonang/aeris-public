"""Built-in classical / GBDT model families (docs/05 §1-2)."""

from __future__ import annotations

from typing import Any

from aeris.models.registry import ModelFamilySpec, ParamSpace, ParamSpec, register
from aeris.models.wrappers import GBDTClassifier, GBDTRegressor
from aeris.prep.compiler import FamilyTraits

CLF = {"binary", "multiclass"}
REG = {"regression"}
SUP = CLF | REG

LIN = FamilyTraits("linear_nn_distance", handles_missing=False, needs_scaling=True)
TREE = FamilyTraits("trees", handles_missing=False, needs_scaling=False)
TREE_NAN = FamilyTraits("trees", handles_missing=True, needs_scaling=False)
NOSCALE_LIN = FamilyTraits("linear_nn_distance", handles_missing=False, needs_scaling=False)


def p(name, type_, default=None, low=None, high=None, choices=None, d=""):
    return ParamSpec(name=name, type=type_, default=default, low=low, high=high, choices=choices, description=d)


def s(name, type_, low=None, high=None, log=False, choices=None):
    return ParamSpace(name=name, type=type_, low=low, high=high, log=log, choices=choices)


def _clf(task: str) -> bool:
    return task in CLF


# ---------------------------------------------------------------- baseline / linear
def b_dummy(task, prm, seed, n_classes):
    from sklearn.dummy import DummyClassifier, DummyRegressor

    return DummyClassifier(strategy="prior") if _clf(task) else DummyRegressor(strategy="mean")


register(ModelFamilySpec("dummy", "Dummy (prior / mean)", SUP, "baseline", NOSCALE_LIN, "ordinal_ok", [], [], b_dummy,
                         est_cost=0.01, notes="reference baseline; any useful model must beat it"))


def b_logreg(task, prm, seed, n_classes):
    from sklearn.linear_model import LogisticRegression

    pen = prm["penalty"]
    solver = "saga" if pen in ("l1", "elasticnet") else "lbfgs"
    kw: dict[str, Any] = {"C": prm["C"], "max_iter": prm["max_iter"], "solver": solver, "random_state": seed}
    if pen == "l1":
        kw["l1_ratio"] = 1.0
    elif pen == "elasticnet":
        kw["l1_ratio"] = prm["l1_ratio"]
    return LogisticRegression(**kw)


register(ModelFamilySpec(
    "logistic_regression", "Logistic regression", CLF, "classical", LIN, "no",
    [p("C", "float", 1.0, 1e-5, 1e4), p("penalty", "str", "l2", choices=["l2", "l1", "elasticnet"]),
     p("l1_ratio", "float", 0.5, 0, 1), p("max_iter", "int", 2000, 100, 20000)],
    [s("C", "float", 1e-4, 1e2, log=True), s("penalty", "categorical", choices=["l2", "l1", "elasticnet"]),
     s("l1_ratio", "float", 0, 1)], b_logreg, est_cost=0.1))


def b_linreg(task, prm, seed, n_classes):
    from sklearn.linear_model import LinearRegression

    return LinearRegression()


register(ModelFamilySpec("linear_regression", "Linear regression (OLS)", REG, "classical", LIN, "no", [], [], b_linreg,
                         est_cost=0.05))


def b_ridge(task, prm, seed, n_classes):
    from sklearn.linear_model import Ridge, RidgeClassifier

    return RidgeClassifier(alpha=prm["alpha"]) if _clf(task) else Ridge(alpha=prm["alpha"], random_state=seed)


register(ModelFamilySpec("ridge", "Ridge", SUP, "classical", LIN, "no", [p("alpha", "float", 1.0, 1e-6, 1e5)],
                         [s("alpha", "float", 1e-4, 1e3, log=True)], b_ridge, est_cost=0.05,
                         notes="RidgeClassifier has no predict_proba (uses decision_function)"))


def b_lasso(task, prm, seed, n_classes):
    from sklearn.linear_model import Lasso

    return Lasso(alpha=prm["alpha"], max_iter=prm["max_iter"], random_state=seed)


register(ModelFamilySpec("lasso", "Lasso", REG, "classical", LIN, "no",
                         [p("alpha", "float", 0.01, 1e-6, 1e3), p("max_iter", "int", 5000, 100, 100000)],
                         [s("alpha", "float", 1e-5, 10, log=True)], b_lasso, est_cost=0.05))


def b_enet(task, prm, seed, n_classes):
    from sklearn.linear_model import ElasticNet

    return ElasticNet(alpha=prm["alpha"], l1_ratio=prm["l1_ratio"], max_iter=prm["max_iter"], random_state=seed)


register(ModelFamilySpec("elastic_net", "Elastic net", REG, "classical", LIN, "no",
                         [p("alpha", "float", 0.01, 1e-6, 1e3), p("l1_ratio", "float", 0.5, 0, 1),
                          p("max_iter", "int", 5000, 100, 100000)],
                         [s("alpha", "float", 1e-5, 10, log=True), s("l1_ratio", "float", 0.05, 0.95)], b_enet,
                         est_cost=0.05))


def b_sgd(task, prm, seed, n_classes):
    from sklearn.linear_model import SGDClassifier, SGDRegressor

    if _clf(task):
        return SGDClassifier(loss="log_loss", alpha=prm["alpha"], max_iter=2000, random_state=seed)
    return SGDRegressor(alpha=prm["alpha"], max_iter=2000, random_state=seed)


register(ModelFamilySpec("sgd", "SGD linear", SUP, "classical", LIN, "no", [p("alpha", "float", 1e-4, 1e-7, 1)],
                         [s("alpha", "float", 1e-6, 1e-1, log=True)], b_sgd, est_cost=0.05,
                         notes="scales to very large data"))


def b_linsvm(task, prm, seed, n_classes):
    from sklearn.svm import LinearSVC, LinearSVR

    return LinearSVC(C=prm["C"], random_state=seed, max_iter=5000) if _clf(task) else LinearSVR(
        C=prm["C"], random_state=seed, max_iter=5000)


register(ModelFamilySpec("linear_svm", "Linear SVM", SUP, "classical", LIN, "no", [p("C", "float", 1.0, 1e-5, 1e4)],
                         [s("C", "float", 1e-3, 1e2, log=True)], b_linsvm, est_cost=0.1))


def b_nb(task, prm, seed, n_classes):
    from sklearn.naive_bayes import GaussianNB

    return GaussianNB(var_smoothing=prm["var_smoothing"])


register(ModelFamilySpec("naive_bayes", "Gaussian naive Bayes", CLF, "baseline", NOSCALE_LIN, "no",
                         [p("var_smoothing", "float", 1e-9, 1e-12, 1)],
                         [s("var_smoothing", "float", 1e-12, 1e-2, log=True)], b_nb, est_cost=0.02))


def b_lda(task, prm, seed, n_classes):
    from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

    if prm["shrinkage"] is None or prm["shrinkage"] == "none":
        return LinearDiscriminantAnalysis()
    return LinearDiscriminantAnalysis(solver="lsqr", shrinkage=prm["shrinkage"])


register(ModelFamilySpec("lda", "Linear discriminant analysis", CLF, "classical", LIN, "no",
                         [p("shrinkage", "float_or_str", "none", d="'none', 'auto' or float in [0,1]")],
                         [s("shrinkage", "categorical", choices=["none", "auto"])], b_lda, est_cost=0.03))


def b_qda(task, prm, seed, n_classes):
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    return QuadraticDiscriminantAnalysis(reg_param=prm["reg_param"])


register(ModelFamilySpec("qda", "Quadratic discriminant analysis", CLF, "classical", LIN, "no",
                         [p("reg_param", "float", 0.0, 0, 1)], [s("reg_param", "float", 0, 0.5)], b_qda,
                         est_cost=0.03, onnx_export="no"))


# ---------------------------------------------------------------- kernel / instance
def b_svm(task, prm, seed, n_classes):
    from sklearn.svm import SVC, SVR

    g = prm["gamma"]
    try:
        g = float(g)
    except (TypeError, ValueError):
        pass
    if _clf(task):
        return SVC(C=prm["C"], gamma=g, probability=True, random_state=seed)
    return SVR(C=prm["C"], gamma=g, epsilon=prm["epsilon"])


register(ModelFamilySpec("svm_rbf", "SVM (RBF kernel)", SUP, "classical", LIN, "no",
                         [p("C", "float", 1.0, 1e-4, 1e5), p("gamma", "float_or_str", "scale", d="'scale', 'auto' or float"),
                          p("epsilon", "float", 0.1, 0, 10)],
                         [s("C", "float", 1e-2, 1e3, log=True), s("gamma", "float", 1e-4, 1e1, log=True)], b_svm,
                         max_rows_hint=30_000, est_cost=0.5))


def b_knn(task, prm, seed, n_classes):
    from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

    cls = KNeighborsClassifier if _clf(task) else KNeighborsRegressor
    return cls(n_neighbors=prm["n_neighbors"], weights=prm["weights"], p=prm["p"])


register(ModelFamilySpec("knn", "k-nearest neighbors", SUP, "classical", LIN, "no",
                         [p("n_neighbors", "int", 5, 1, 200), p("weights", "str", "distance", choices=["uniform", "distance"]),
                          p("p", "int", 2, 1, 2)],
                         [s("n_neighbors", "int", 1, 50), s("weights", "categorical", choices=["uniform", "distance"]),
                          s("p", "int", 1, 2)], b_knn, max_rows_hint=200_000, est_cost=0.1))


def b_gp(task, prm, seed, n_classes):
    from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor

    return GaussianProcessClassifier(random_state=seed) if _clf(task) else GaussianProcessRegressor(
        normalize_y=True, random_state=seed)


register(ModelFamilySpec("gaussian_process", "Gaussian process", SUP, "classical", LIN, "no", [], [], b_gp,
                         max_rows_hint=3000, est_cost=3, onnx_export="no"))


# ---------------------------------------------------------------- trees
def b_dt(task, prm, seed, n_classes):
    from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

    cls = DecisionTreeClassifier if _clf(task) else DecisionTreeRegressor
    return cls(max_depth=prm["max_depth"], min_samples_leaf=prm["min_samples_leaf"], random_state=seed)


register(ModelFamilySpec("decision_tree", "Decision tree", SUP, "classical", TREE_NAN, "ordinal_ok",
                         [p("max_depth", "int_or_none", None, 1, 64), p("min_samples_leaf", "int", 1, 1, 500)],
                         [s("max_depth", "int", 2, 20), s("min_samples_leaf", "int", 1, 50)], b_dt, est_cost=0.05))


def _forest(task, prm, seed, extra: bool):
    from sklearn.ensemble import (
        ExtraTreesClassifier,
        ExtraTreesRegressor,
        RandomForestClassifier,
        RandomForestRegressor,
    )

    if extra:
        cls = ExtraTreesClassifier if _clf(task) else ExtraTreesRegressor
    else:
        cls = RandomForestClassifier if _clf(task) else RandomForestRegressor
    mf = prm["max_features"]
    try:
        mf = float(mf)
        if mf >= 1.0:
            mf = 1.0
    except (TypeError, ValueError):
        pass
    return cls(n_estimators=prm["n_estimators"], max_depth=prm["max_depth"], min_samples_leaf=prm["min_samples_leaf"],
               max_features=mf, n_jobs=1, random_state=seed)


FOREST_PARAMS = [p("n_estimators", "int", 300, 10, 3000), p("max_depth", "int_or_none", None, 1, 64),
                 p("min_samples_leaf", "int", 1, 1, 500),
                 p("max_features", "float_or_str", "sqrt", d="'sqrt', 'log2' or fraction in (0,1]")]
FOREST_SPACE = [s("n_estimators", "int", 100, 1000), s("max_depth", "int", 3, 30), s("min_samples_leaf", "int", 1, 20),
                s("max_features", "categorical", choices=["sqrt", "log2", 0.3, 0.6, 1.0])]
register(ModelFamilySpec("random_forest", "Random forest", SUP, "classical", TREE_NAN, "ordinal_ok", FOREST_PARAMS,
                         FOREST_SPACE, lambda t, prm, sd, n: _forest(t, prm, sd, False), est_cost=0.5))
register(ModelFamilySpec("extra_trees", "Extra trees", SUP, "classical", TREE_NAN, "ordinal_ok", FOREST_PARAMS,
                         FOREST_SPACE, lambda t, prm, sd, n: _forest(t, prm, sd, True), est_cost=0.4))


def b_hgb(task, prm, seed, n_classes):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    cls = HistGradientBoostingClassifier if _clf(task) else HistGradientBoostingRegressor
    return cls(max_iter=prm["max_iter"], learning_rate=prm["learning_rate"], max_leaf_nodes=prm["max_leaf_nodes"],
               min_samples_leaf=prm["min_samples_leaf"], l2_regularization=prm["l2_regularization"],
               early_stopping="auto", random_state=seed)


register(ModelFamilySpec("hist_gradient_boosting", "Histogram gradient boosting (sklearn)", SUP, "gbdt", TREE_NAN,
                         "ordinal_ok",
                         [p("max_iter", "int", 300, 10, 5000), p("learning_rate", "float", 0.1, 1e-3, 1),
                          p("max_leaf_nodes", "int", 31, 2, 512), p("min_samples_leaf", "int", 20, 1, 500),
                          p("l2_regularization", "float", 0.0, 0, 100)],
                         [s("learning_rate", "float", 0.01, 0.3, log=True), s("max_leaf_nodes", "int", 8, 128, log=True),
                          s("min_samples_leaf", "int", 2, 100, log=True), s("l2_regularization", "float", 1e-8, 10, log=True)],
                         b_hgb, est_cost=0.4))


def b_lgbm(task, prm, seed, n_classes):
    import lightgbm as lgb

    kw = dict(n_estimators=prm["n_estimators"], learning_rate=prm["learning_rate"], num_leaves=prm["num_leaves"],
              min_child_samples=prm["min_child_samples"], colsample_bytree=prm["feature_fraction"],
              subsample=prm["bagging_fraction"], subsample_freq=prm["bagging_freq"], reg_alpha=prm["lambda_l1"],
              reg_lambda=prm["lambda_l2"], max_depth=prm["max_depth"], random_state=seed, verbose=-1, n_jobs=1)
    if _clf(task):
        return GBDTClassifier(lgb.LGBMClassifier(**kw), kind="lightgbm", is_classifier=True, random_state=seed)
    return GBDTRegressor(lgb.LGBMRegressor(**kw), kind="lightgbm", is_classifier=False, random_state=seed)


register(ModelFamilySpec(
    "lightgbm", "LightGBM", SUP, "gbdt", TREE_NAN, "ordinal_ok",
    [p("n_estimators", "int", 2000, 10, 20000), p("learning_rate", "float", 0.05, 1e-4, 1),
     p("num_leaves", "int", 31, 2, 4096), p("min_child_samples", "int", 20, 1, 10000),
     p("feature_fraction", "float", 1.0, 0.1, 1), p("bagging_fraction", "float", 1.0, 0.1, 1),
     p("bagging_freq", "int", 0, 0, 20), p("lambda_l1", "float", 0.0, 0, 100), p("lambda_l2", "float", 0.0, 0, 100),
     p("max_depth", "int", -1, -1, 64)],
    [s("learning_rate", "float", 5e-3, 0.2, log=True), s("num_leaves", "int", 8, 256, log=True),
     s("min_child_samples", "int", 2, 100, log=True), s("feature_fraction", "float", 0.4, 1.0),
     s("bagging_fraction", "float", 0.5, 1.0), s("bagging_freq", "int", 0, 5),
     s("lambda_l1", "float", 1e-8, 10, log=True), s("lambda_l2", "float", 1e-8, 10, log=True)],
    b_lgbm, supports_gpu=True, est_cost=0.4, notes="n_estimators is an upper bound; early stopping on inner 10% split (n>=500)",
    extra={"small_data_defaults": {"min_child_samples": 5}}))


def b_xgb(task, prm, seed, n_classes):
    import xgboost as xgb

    kw = dict(n_estimators=prm["n_estimators"], learning_rate=prm["learning_rate"], max_depth=prm["max_depth"],
              min_child_weight=prm["min_child_weight"], subsample=prm["subsample"],
              colsample_bytree=prm["colsample_bytree"], reg_alpha=prm["reg_alpha"], reg_lambda=prm["reg_lambda"],
              gamma=prm["gamma"], tree_method="hist", random_state=seed, n_jobs=1, verbosity=0)
    if _clf(task):
        return GBDTClassifier(xgb.XGBClassifier(**kw), kind="xgboost", is_classifier=True, random_state=seed)
    return GBDTRegressor(xgb.XGBRegressor(**kw), kind="xgboost", is_classifier=False, random_state=seed)


register(ModelFamilySpec(
    "xgboost", "XGBoost", SUP, "gbdt", TREE_NAN, "ordinal_ok",
    [p("n_estimators", "int", 2000, 10, 20000), p("learning_rate", "float", 0.05, 1e-4, 1),
     p("max_depth", "int", 6, 1, 20), p("min_child_weight", "float", 1.0, 0, 1000), p("subsample", "float", 1.0, 0.1, 1),
     p("colsample_bytree", "float", 1.0, 0.1, 1), p("reg_alpha", "float", 0.0, 0, 100),
     p("reg_lambda", "float", 1.0, 0, 100), p("gamma", "float", 0.0, 0, 100)],
    [s("learning_rate", "float", 5e-3, 0.2, log=True), s("max_depth", "int", 2, 12),
     s("min_child_weight", "float", 1e-2, 20, log=True), s("subsample", "float", 0.5, 1.0),
     s("colsample_bytree", "float", 0.4, 1.0), s("reg_alpha", "float", 1e-8, 10, log=True),
     s("reg_lambda", "float", 1e-8, 10, log=True), s("gamma", "float", 0, 5)],
    b_xgb, supports_gpu=True, est_cost=0.5))


def b_cat(task, prm, seed, n_classes):
    import catboost as cb

    kw = dict(iterations=prm["iterations"], learning_rate=prm["learning_rate"], depth=prm["depth"],
              l2_leaf_reg=prm["l2_leaf_reg"], random_strength=prm["random_strength"], random_seed=seed,
              verbose=False, thread_count=1, allow_writing_files=False)
    if prm.get("bagging_temperature") is not None:
        kw["bagging_temperature"] = prm["bagging_temperature"]
    if _clf(task):
        return GBDTClassifier(cb.CatBoostClassifier(**kw), kind="catboost", is_classifier=True, random_state=seed)
    return GBDTRegressor(cb.CatBoostRegressor(**kw), kind="catboost", is_classifier=False, random_state=seed)


register(ModelFamilySpec(
    "catboost", "CatBoost", SUP, "gbdt", TREE_NAN, "native",
    [p("iterations", "int", 2000, 10, 20000), p("learning_rate", "float", 0.05, 1e-4, 1), p("depth", "int", 6, 1, 12),
     p("l2_leaf_reg", "float", 3.0, 0, 100), p("random_strength", "float", 1.0, 0, 100),
     p("bagging_temperature", "float", 1.0, 0, 10)],
    [s("learning_rate", "float", 1e-2, 0.2, log=True), s("depth", "int", 4, 10), s("l2_leaf_reg", "float", 1, 10, log=True),
     s("bagging_temperature", "float", 0, 1), s("random_strength", "float", 1e-3, 10, log=True)],
    b_cat, supports_gpu=True, est_cost=1.0, notes="strongest with categoricals"))
